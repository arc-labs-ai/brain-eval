use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::{CreatedSpace, Event, Failure, JournalRecord, Phase, SpaceKey, Unit, UnitState};

// The rolling window includes the current Unix second and the previous 59.
const RATE_SECONDS: usize = 60;
const MAX_UNITS: usize = 2_000_000;
const MAX_SPACES: usize = 100_000;
const MAX_CATEGORIES: usize = 1024;

mod apply;
mod measures;

use measures::{Accuracy, Grades, Rates, Rolling, SpaceProgress, SpaceState};

/// Durable progress projection at the journal sequence recorded in the snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    sequence: u64,
    as_of_unix_ms: u64,
    phase: Phase,
    spaces: Vec<SpaceProgress>,
    accuracy: Option<Accuracy>,
    categories: BTreeMap<String, Accuracy>,
    rates_60s: Rates,
    mean_settle_lag_ms: Option<f64>,
    failures: BTreeMap<Failure, usize>,
    provider_retries: usize,
    brain_metrics: Option<(u64, u64)>,
    eta_seconds: Option<u64>,
}

impl Snapshot {
    /// Current recorded run phase.
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// Recorded headline accuracy if any question was graded.
    pub fn accuracy(&self) -> Option<f64> {
        self.accuracy.map(|accuracy| accuracy.point)
    }

    /// Render per-space progress and a single run summary.
    pub fn render(&self) -> String {
        use std::fmt::Write as _;

        let mut text = String::new();
        for row in &self.spaces {
            let window = row.write_window.map_or_else(String::new, |capacity| {
                format!(
                    "  window {}/{}  unobserved {}",
                    row.writes_in_window, capacity, row.writes_unobserved
                )
            });
            let _ = writeln!(
                text,
                "{}  writes {}/{}{window}  settled {} (space {})  reads {}/{}  judged {}  complete {}",
                row.space,
                row.writes,
                row.planned_writes,
                row.settled,
                if row.space_settled {
                    "ready"
                } else {
                    "pending"
                },
                row.reads,
                row.planned_questions,
                row.judged,
                row.finished
            );
        }
        let accuracy = self
            .accuracy
            .map_or_else(|| "pending".into(), |value| value.to_string());
        let lag = self
            .mean_settle_lag_ms
            .map_or_else(|| "—".into(), |value| format!("{value:.0} ms"));
        let eta = self
            .eta_seconds
            .map_or_else(|| "—".into(), |value| format!("{value}s"));
        let categories = self
            .categories
            .iter()
            .map(|(name, value)| format!("{} {value}", name.escape_debug()))
            .collect::<Vec<_>>()
            .join(", ");
        let failures = self
            .failures
            .iter()
            .map(|(cause, n)| format!("{cause}={n}"))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = write!(text, "{}  #{}  as of {} Unix ms  accuracy {accuracy}  categories [{}]  60s rates {:.2} writes/s {:.2} reads/s {:.2} judged/s  mean settle lag {lag}  failures [{}]  provider retries {}  ETA {eta}",
            self.phase, self.sequence, self.as_of_unix_ms, categories, self.rates_60s.writes_per_sec,
            self.rates_60s.reads_per_sec, self.rates_60s.judged_per_sec, failures,
            self.provider_retries);
        text
    }
}

/// Replay projection and work-unit ledger owned by one journal consumer.
#[derive(Default, Clone)]
pub struct RunState {
    sequence: u64,
    started_ms: Option<u64>,
    last_ms: u64,
    phase: Phase,
    spaces: BTreeMap<SpaceKey, SpaceState>,
    units: usize,
    grades: Grades,
    categories: BTreeMap<String, Grades>,
    failures: BTreeMap<Failure, usize>,
    provider_retries: usize,
    brain_metrics: Option<(u64, u64)>,
    settle_count: u64,
    settle_sum_ms: u64,
    activity: Rolling,
    spaces_left: Vec<CreatedSpace>,
}

impl RunState {
    /// Read the last observed phase without assembling a snapshot.
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// Look up the last durable state of one work unit.
    pub fn unit(&self, space: &SpaceKey, unit: Unit) -> Option<UnitState> {
        self.spaces.get(space)?.units.get(&unit).copied()
    }

    /// Whether a prior attempt selected this space.
    pub fn has_space(&self, key: &SpaceKey) -> bool {
        self.spaces.contains_key(key)
    }

    /// Whether a prior attempt opened the write window.
    pub fn write_window_opened(&self, key: &SpaceKey) -> bool {
        self.spaces
            .get(key)
            .is_some_and(|space| space.counts.write_window.is_some())
    }

    /// The spaces the run created and has not recorded deleting, in
    /// creation order.
    pub fn spaces_left(&self) -> &[CreatedSpace] {
        &self.spaces_left
    }

    /// Return the last complete event sequence number and timestamp.
    pub fn position(&self) -> (u64, u64) {
        (self.sequence, self.last_ms)
    }

    /// Reset incomplete stage attempts while retaining committed evidence.
    pub fn prepare_resume(&mut self) {
        self.phase = Phase::Preparing;
        for space in self.spaces.values_mut() {
            for (question, (category, verdict)) in std::mem::take(&mut space.failed_questions) {
                for unit in [
                    Unit::FinishQuestion(question),
                    Unit::Judge(question),
                    Unit::Read(question),
                ] {
                    if matches!(space.units.get(&unit), Some(UnitState::Failed(_))) {
                        space.units.remove(&unit);
                    }
                }
                space.counts.finished -= 1;
                if verdict.is_graded() {
                    self.grades.retract(verdict);
                    if let Some(grades) = self.categories.get_mut(&category) {
                        grades.retract(verdict);
                        if grades.accuracy().is_none() {
                            self.categories.remove(&category);
                        }
                    }
                }
            }
            space.units.retain(|unit, state| {
                if matches!(
                    (unit, *state),
                    (Unit::Write { .. }, UnitState::Failed(Failure::Write))
                ) {
                    space.counts.write_failures = space.counts.write_failures.saturating_sub(1);
                    return false;
                }
                !matches!(
                    (unit, *state),
                    (_, UnitState::Running)
                        | (Unit::Provision | Unit::Settle, UnitState::Failed(_))
                        | (Unit::Read(_), UnitState::Failed(Failure::Recall))
                )
            });
        }
        self.units = self.spaces.values().map(|space| space.units.len()).sum();
    }

    /// Capture the counts and time-windowed measurements as of this instant.
    pub fn snapshot(&self, now_ms: u64) -> Snapshot {
        let now = now_ms.max(self.last_ms);
        let totals = self.activity.totals(now);
        let duration = now
            .saturating_sub(self.started_ms.unwrap_or(now))
            .div_ceil(1000)
            .clamp(1, RATE_SECONDS as u64) as f64;
        let (questions, pending_questions, pending_writes) = self.spaces.values().fold(
            (0_usize, 0_usize, 0_usize),
            |(questions, pending, writes), space| {
                let counts = &space.counts;
                (
                    questions + counts.planned_questions,
                    pending + counts.planned_questions.saturating_sub(counts.finished),
                    writes + counts.planned_writes.saturating_sub(counts.writes),
                )
            },
        );
        let (outstanding, recent) = if questions == 0 {
            (pending_writes, totals.writes)
        } else {
            (pending_questions, totals.finished)
        };
        let eta_seconds = (!self.phase.is_terminal() && outstanding > 0 && recent > 0)
            .then(|| (outstanding as f64 * duration / recent as f64).ceil() as u64);
        Snapshot {
            sequence: self.sequence,
            as_of_unix_ms: now,
            phase: self.phase,
            spaces: self
                .spaces
                .values()
                .map(|space| space.counts.clone())
                .collect(),
            accuracy: self.grades.accuracy(),
            categories: self
                .categories
                .iter()
                .filter_map(|(key, value)| Some((key.clone(), value.accuracy()?)))
                .collect(),
            rates_60s: Rates {
                writes_per_sec: totals.writes as f64 / duration,
                reads_per_sec: totals.reads as f64 / duration,
                judged_per_sec: totals.judged as f64 / duration,
            },
            mean_settle_lag_ms: (self.settle_count > 0)
                .then_some(self.settle_sum_ms as f64 / self.settle_count as f64),
            failures: self.failures.clone(),
            provider_retries: self.provider_retries,
            brain_metrics: self.brain_metrics,
            eta_seconds,
        }
    }
}

#[cfg(test)]
mod tests;
