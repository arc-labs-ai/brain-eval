use std::collections::BTreeMap;
use std::io;

use serde::{Deserialize, Serialize};

use super::{Event, Failure, JournalRecord, Phase, SpaceKey, Unit, UnitState};
use crate::bench::core::outcome::Verdict;
use crate::bench::score::meta_judge::wilson_interval;

// The rolling window includes the current Unix second and the previous 59.
const RATE_SECONDS: usize = 60;
const MAX_UNITS: usize = 2_000_000;
const MAX_SPACES: usize = 100_000;
const MAX_CATEGORIES: usize = 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Activity {
    writes: u64,
    reads: u64,
    judged: u64,
    finished: u64,
}

#[derive(Clone, Default)]
struct Bucket {
    second: u64,
    activity: Activity,
}

#[derive(Clone)]
struct Rolling([Bucket; RATE_SECONDS]);

impl Default for Rolling {
    fn default() -> Self {
        Self(std::array::from_fn(|_| Bucket::default()))
    }
}

impl Rolling {
    fn at(&mut self, ms: u64) -> &mut Activity {
        let second = ms / 1000;
        let bucket = &mut self.0[(second % RATE_SECONDS as u64) as usize];
        if bucket.second != second {
            *bucket = Bucket {
                second,
                activity: Activity::default(),
            };
        }
        &mut bucket.activity
    }

    fn totals(&self, now: u64) -> Activity {
        let now = now / 1000;
        let mut total = Activity::default();
        for bucket in &self.0 {
            if bucket.second <= now && now - bucket.second < RATE_SECONDS as u64 {
                total.writes += bucket.activity.writes;
                total.reads += bucket.activity.reads;
                total.judged += bucket.activity.judged;
                total.finished += bucket.activity.finished;
            }
        }
        total
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Grades {
    correct: usize,
    partial: usize,
    incorrect: usize,
}

impl Grades {
    fn push(&mut self, verdict: Verdict) {
        match verdict {
            Verdict::Correct => self.correct += 1,
            Verdict::Partial => self.partial += 1,
            Verdict::Incorrect => self.incorrect += 1,
            Verdict::NotJudged => {}
        }
    }

    fn retract(&mut self, verdict: Verdict) {
        match verdict {
            Verdict::Correct => self.correct -= 1,
            Verdict::Partial => self.partial -= 1,
            Verdict::Incorrect => self.incorrect -= 1,
            Verdict::NotJudged => {}
        }
    }

    fn accuracy(self) -> Option<Accuracy> {
        let n = self.correct + self.partial + self.incorrect;
        if n == 0 {
            return None;
        }
        let point = (self.correct as f64 + 0.5 * self.partial as f64) / n as f64;
        // Wilson intervals cover binary verdicts. Partial credit uses a
        // two-sided Hoeffding bound over the bounded 0, 1/2 and 1 scores.
        let (lower, upper) = if self.partial == 0 {
            let ci = wilson_interval(self.correct, n).expect("nonempty valid grade counts");
            (ci.lower, ci.upper)
        } else {
            let half = (40_f64.ln() / (2.0 * n as f64)).sqrt();
            ((point - half).max(0.0), (point + half).min(1.0))
        };
        Some(Accuracy {
            point,
            lower,
            upper,
            graded: n,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct Accuracy {
    point: f64,
    lower: f64,
    upper: f64,
    graded: usize,
}

impl std::fmt::Display for Accuracy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:.1}% (+{:.1}/−{:.1} pp, 95% CI, n={})",
            self.point * 100.0,
            (self.upper - self.point) * 100.0,
            (self.point - self.lower) * 100.0,
            self.graded
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct SpaceProgress {
    space: SpaceKey,
    planned_writes: usize,
    planned_questions: usize,
    writes: usize,
    // Settled includes deduplicated ACKs, which introduce no new work.
    settled: usize,
    write_failures: usize,
    space_settled: bool,
    #[serde(default)]
    write_window: Option<usize>,
    #[serde(default)]
    writes_in_window: usize,
    #[serde(default)]
    writes_timed_out: usize,
    reads: usize,
    judged: usize,
    finished: usize,
}

#[derive(Clone)]
struct SpaceState {
    counts: SpaceProgress,
    units: BTreeMap<Unit, UnitState>,
    failed_questions: BTreeMap<usize, (String, Verdict)>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Rates {
    writes_per_sec: f64,
    reads_per_sec: f64,
    judged_per_sec: f64,
}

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
                    "  window {}/{}  timed out {}",
                    row.writes_in_window, capacity, row.writes_timed_out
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
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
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

    fn space(&mut self, key: &SpaceKey) -> io::Result<&mut SpaceState> {
        self.spaces
            .get_mut(key)
            .ok_or_else(|| invalid("event refers to an unselected space"))
    }

    fn transition(&mut self, space: &SpaceKey, unit: Unit, state: UnitState) -> io::Result<()> {
        match self.unit(space, unit) {
            Some(UnitState::Done | UnitState::Failed(_)) => {
                return Err(invalid("unit already terminal"))
            }
            Some(UnitState::Running) if state == UnitState::Running => {
                return Err(invalid("unit already running"))
            }
            Some(UnitState::Acknowledged(_) | UnitState::TimedOut)
                if matches!(state, UnitState::Acknowledged(_) | UnitState::Running) =>
            {
                return Err(invalid("write already acknowledged"));
            }
            None if self.units == MAX_UNITS => return Err(invalid("run unit limit exceeded")),
            None => {
                self.units += 1;
            }
            _ => {}
        }
        self.space(space)?.units.insert(unit, state);
        Ok(())
    }

    fn finish_acknowledged(
        &mut self,
        space: &SpaceKey,
        unit: Unit,
        terminal: UnitState,
    ) -> io::Result<()> {
        let active = match self.unit(space, unit) {
            Some(UnitState::Acknowledged(_)) => true,
            Some(UnitState::TimedOut) => false,
            _ => return Err(invalid("write terminal without acknowledgement")),
        };
        self.transition(space, unit, terminal)?;
        let counts = &mut self.space(space)?.counts;
        if counts.write_window.is_some() {
            counts.writes_in_window -= usize::from(active);
        }
        Ok(())
    }

    /// Apply the next complete journal record.
    pub fn apply(&mut self, record: &JournalRecord) -> io::Result<()> {
        let resuming = matches!(record.event(), Event::RunResumed);
        if (self.phase.is_terminal() && (!resuming || self.phase == Phase::Completed))
            || record.sequence() != self.sequence + 1
            || record.at_ms() < self.last_ms
        {
            return Err(invalid("invalid journal order"));
        }
        let at = record.at_ms();
        match record.event() {
            Event::RunResumed => {
                self.prepare_resume();
            }
            Event::PhaseChanged { phase } => self.phase = *phase,
            Event::SpaceSelected {
                space,
                questions,
                writes,
            } => {
                if self.spaces.len() == MAX_SPACES || self.spaces.contains_key(space) {
                    return Err(invalid("too many spaces or duplicate space selection"));
                }
                let counts = SpaceProgress {
                    space: space.clone(),
                    planned_writes: *writes,
                    planned_questions: *questions,
                    writes: 0,
                    settled: 0,
                    write_failures: 0,
                    space_settled: false,
                    write_window: None,
                    writes_in_window: 0,
                    writes_timed_out: 0,
                    reads: 0,
                    judged: 0,
                    finished: 0,
                };
                self.spaces.insert(
                    space.clone(),
                    SpaceState {
                        counts,
                        units: BTreeMap::new(),
                        failed_questions: BTreeMap::new(),
                    },
                );
            }
            Event::UnitStarted { space, unit } => {
                if matches!(unit, Unit::Read(_))
                    && self.unit(space, Unit::Settle) != Some(UnitState::Done)
                {
                    return Err(invalid("read started before space settlement"));
                }
                if let Unit::Judge(question) = unit {
                    if self.unit(space, Unit::Answer(*question)) != Some(UnitState::Done) {
                        return Err(invalid("judge started before its answer"));
                    }
                }
                self.transition(space, *unit, UnitState::Running)?
            }
            Event::UnitDone { space, unit } => {
                self.transition(space, *unit, UnitState::Done)?;
            }
            Event::UnitFailed { space, unit, cause } => {
                self.transition(space, *unit, UnitState::Failed(*cause))?;
                if matches!(unit, Unit::Write { .. }) {
                    self.space(space)?.counts.write_failures += 1;
                }
                *self.failures.entry(*cause).or_default() += 1;
            }
            Event::WriteWindowOpened { space, capacity } => {
                let counts = &mut self.space(space)?.counts;
                if *capacity == 0 || counts.write_window.is_some() || counts.writes != 0 {
                    return Err(invalid("invalid write window"));
                }
                counts.write_window = Some(*capacity);
            }
            Event::WriteAcked {
                space,
                session,
                turn,
                lsn,
            } => {
                let state = if *lsn == 0 {
                    UnitState::Done
                } else {
                    UnitState::Acknowledged(*lsn)
                };
                self.transition(
                    space,
                    Unit::Write {
                        session: *session,
                        turn: *turn,
                    },
                    state,
                )?;
                let counts = &mut self.space(space)?.counts;
                counts.writes += 1;
                if *lsn == 0 {
                    counts.settled += 1;
                } else if counts.write_window.is_some() {
                    counts.writes_in_window += 1;
                }
                self.activity.at(at).writes += 1;
            }
            Event::WriteTimedOut {
                space,
                session,
                turn,
                ..
            } => {
                let unit = Unit::Write {
                    session: *session,
                    turn: *turn,
                };
                if !matches!(self.unit(space, unit), Some(UnitState::Acknowledged(_))) {
                    return Err(invalid("timeout without active write acknowledgement"));
                }
                self.transition(space, unit, UnitState::TimedOut)?;
                let counts = &mut self.space(space)?.counts;
                counts.writes_in_window -= 1;
                counts.writes_timed_out += 1;
            }
            Event::MemorySettled {
                space,
                session,
                turn,
                lag_ms,
            } => {
                let unit = Unit::Write {
                    session: *session,
                    turn: *turn,
                };
                self.finish_acknowledged(space, unit, UnitState::Done)?;
                self.space(space)?.counts.settled += 1;
                self.settle_sum_ms = self.settle_sum_ms.saturating_add(*lag_ms);
                self.settle_count += 1;
            }
            Event::ExtractionFailed {
                space,
                session,
                turn,
                cause,
            } => {
                let unit = Unit::Write {
                    session: *session,
                    turn: *turn,
                };
                self.finish_acknowledged(space, unit, UnitState::Failed(*cause))?;
                self.space(space)?.counts.write_failures += 1;
                *self.failures.entry(*cause).or_default() += 1;
            }
            Event::SpaceSettled { space } => {
                let state = self.space(space)?;
                if state.counts.write_window.is_some()
                    && state.units.values().any(|unit| {
                        matches!(unit, UnitState::Acknowledged(_) | UnitState::TimedOut)
                    })
                {
                    return Err(invalid("space settlement before all write terminals"));
                }
                self.transition(space, Unit::Settle, UnitState::Done)?;
                self.space(space)?.counts.space_settled = true;
            }
            Event::DiagnosticSpaceDrained { space } => {
                self.transition(space, Unit::Settle, UnitState::Done)?;
            }
            Event::RecallDone {
                space, question, ..
            } => {
                if self.unit(space, Unit::Settle) != Some(UnitState::Done) {
                    return Err(invalid("read completed before space settlement"));
                }
                self.transition(space, Unit::Read(*question), UnitState::Done)?;
                self.space(space)?.counts.reads += 1;
                self.activity.at(at).reads += 1;
            }
            Event::QuestionJudged {
                space,
                question,
                category,
                verdict,
            }
            | Event::QuestionFailed {
                space,
                question,
                category,
                verdict,
                ..
            } => {
                if verdict.is_graded()
                    && self.categories.len() == MAX_CATEGORIES
                    && !self.categories.contains_key(category)
                {
                    return Err(invalid("too many question categories"));
                }
                let failure = match record.event() {
                    Event::QuestionFailed { cause, .. } => Some(*cause),
                    _ => None,
                };
                // The report counts scored failures as zero credit.
                let state = failure.map_or(UnitState::Done, UnitState::Failed);
                self.transition(space, Unit::FinishQuestion(*question), state)?;
                if verdict.is_graded() || failure.is_some() {
                    self.transition(space, Unit::Judge(*question), state)?;
                }
                let current = self.space(space)?;
                if failure.is_some() {
                    current
                        .failed_questions
                        .insert(*question, (category.clone(), *verdict));
                }
                current.counts.finished += 1;
                self.activity.at(at).finished += 1;
                if verdict.is_graded() {
                    if failure.is_none() {
                        self.space(space)?.counts.judged += 1;
                        self.activity.at(at).judged += 1;
                    }
                    self.grades.push(*verdict);
                    self.categories
                        .entry(category.clone())
                        .or_default()
                        .push(*verdict);
                }
            }
            Event::ProviderThrottled | Event::ProviderRetried => self.provider_retries += 1,
            Event::BrainMetrics {
                extraction_queue,
                llm_in_flight,
            } => {
                self.brain_metrics = Some((*extraction_queue, *llm_in_flight));
            }
            Event::RunFailed { unit, cause } => {
                if let Some((space, unit)) = unit {
                    self.transition(space, *unit, UnitState::Failed(*cause))?;
                }
                *self.failures.entry(*cause).or_default() += 1;
                self.phase = Phase::Failed;
            }
        }
        self.started_ms.get_or_insert(at);
        self.sequence = record.sequence();
        self.last_ms = at;
        Ok(())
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
                .then(|| self.settle_sum_ms as f64 / self.settle_count as f64),
            failures: self.failures.clone(),
            provider_retries: self.provider_retries,
            brain_metrics: self.brain_metrics,
            eta_seconds,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_events_require_successful_space_settlement() {
        let mut state = RunState::default();
        let space = SpaceKey::new(std::num::NonZeroUsize::MIN, "conversation".into());
        state
            .apply(&JournalRecord::new(
                1,
                1,
                Event::SpaceSelected {
                    space: space.clone(),
                    questions: 1,
                    writes: 0,
                },
            ))
            .unwrap();
        let read = Event::UnitStarted {
            space: space.clone(),
            unit: Unit::Read(0),
        };
        let recalled = Event::RecallDone {
            space: space.clone(),
            question: 0,
            latency_ms: 1,
        };
        assert!(state
            .apply(&JournalRecord::new(2, 2, read.clone()))
            .is_err());
        assert!(state
            .apply(&JournalRecord::new(2, 2, recalled.clone()))
            .is_err());
        state
            .apply(&JournalRecord::new(
                2,
                2,
                Event::SpaceSettled {
                    space: space.clone(),
                },
            ))
            .unwrap();
        state.apply(&JournalRecord::new(3, 3, read)).unwrap();
        state.apply(&JournalRecord::new(4, 4, recalled)).unwrap();
        assert_eq!(state.unit(&space, Unit::Read(0)), Some(UnitState::Done));
    }

    #[test]
    fn judging_waits_for_the_question_answer() {
        let mut state = RunState::default();
        let space = SpaceKey::new(std::num::NonZeroUsize::MIN, "conversation".into());
        let setup = [
            Event::SpaceSelected {
                space: space.clone(),
                questions: 1,
                writes: 0,
            },
            Event::SpaceSettled {
                space: space.clone(),
            },
        ];
        for (index, event) in setup.into_iter().enumerate() {
            let at = index as u64 + 1;
            state.apply(&JournalRecord::new(at, at, event)).unwrap();
        }
        let judge = Event::UnitStarted {
            space: space.clone(),
            unit: Unit::Judge(0),
        };
        assert!(state
            .apply(&JournalRecord::new(3, 3, judge.clone()))
            .is_err());
        state
            .apply(&JournalRecord::new(
                3,
                3,
                Event::UnitDone {
                    space: space.clone(),
                    unit: Unit::Answer(0),
                },
            ))
            .unwrap();
        state.apply(&JournalRecord::new(4, 4, judge)).unwrap();
        assert_eq!(state.unit(&space, Unit::Judge(0)), Some(UnitState::Running));
    }

    #[test]
    fn resume_clears_a_failed_read_before_a_question_outcome_has_arrived() {
        let mut state = RunState::default();
        let space = SpaceKey::new(std::num::NonZeroUsize::MIN, "conversation".into());
        let events = [
            Event::SpaceSelected {
                space: space.clone(),
                questions: 1,
                writes: 0,
            },
            Event::SpaceSettled {
                space: space.clone(),
            },
            Event::UnitFailed {
                space: space.clone(),
                unit: Unit::Read(0),
                cause: Failure::Recall,
            },
            Event::RunResumed,
            Event::UnitStarted {
                space: space.clone(),
                unit: Unit::Read(0),
            },
            Event::RecallDone {
                space: space.clone(),
                question: 0,
                latency_ms: 1,
            },
        ];
        for (index, event) in events.into_iter().enumerate() {
            state
                .apply(&JournalRecord::new(
                    index as u64 + 1,
                    index as u64 + 1,
                    event,
                ))
                .unwrap();
        }
        assert_eq!(state.unit(&space, Unit::Read(0)), Some(UnitState::Done));
    }

    #[test]
    fn ingest_window_tracks_expiry_and_late_terminal_without_double_releasing() {
        let mut state = RunState::default();
        let space = SpaceKey::new(1.try_into().unwrap(), "conversation".into());
        let key = || space.clone();
        for (i, event) in [
            Event::SpaceSelected {
                space: key(),
                questions: 0,
                writes: 2,
            },
            Event::WriteWindowOpened {
                space: key(),
                capacity: 1,
            },
            Event::WriteAcked {
                space: key(),
                session: 0,
                turn: 0,
                lsn: 10,
            },
            Event::WriteTimedOut {
                space: key(),
                session: 0,
                turn: 0,
                memory_id: "0000000000000000000000000000000a".into(),
            },
            Event::WriteAcked {
                space: key(),
                session: 1,
                turn: 0,
                lsn: 11,
            },
            Event::MemorySettled {
                space: key(),
                session: 0,
                turn: 0,
                lag_ms: 700,
            },
        ]
        .into_iter()
        .enumerate()
        {
            state
                .apply(&JournalRecord::new(i as u64 + 1, 100, event))
                .unwrap();
            if i == 3 {
                assert_eq!(
                    state.unit(
                        &space,
                        Unit::Write {
                            session: 0,
                            turn: 0
                        }
                    ),
                    Some(UnitState::TimedOut)
                );
                assert_eq!(state.snapshot(100).spaces[0].settled, 0);
            }
        }
        let snapshot = state.snapshot(100);
        assert!(snapshot.render().contains("window 1/1  timed out 1"));
        assert_eq!(snapshot.spaces[0].settled, 1);
        assert_eq!(snapshot.mean_settle_lag_ms, Some(700.0));
        assert!(!snapshot.spaces[0].space_settled);
        assert!(state
            .apply(&JournalRecord::new(7, 100, Event::SpaceSettled { space },))
            .is_err());
    }

    #[test]
    fn rolling_rates_expire_old_buckets_and_average_over_elapsed_seconds() {
        let mut state = RunState::default();
        let mut push = |seq, ms, event| state.apply(&JournalRecord::new(seq, ms, event)).unwrap();
        let space = SpaceKey::new(1.try_into().unwrap(), "conv-42".into());
        push(
            1,
            1_000,
            Event::SpaceSelected {
                space: space.clone(),
                questions: 3,
                writes: 2,
            },
        );
        push(
            2,
            1_100,
            Event::WriteAcked {
                space: space.clone(),
                session: 0,
                turn: 0,
                lsn: 0,
            },
        );
        push(
            3,
            3_000,
            Event::WriteAcked {
                space: space.clone(),
                session: 0,
                turn: 1,
                lsn: 0,
            },
        );
        push(
            4,
            3_000,
            Event::SpaceSettled {
                space: space.clone(),
            },
        );
        push(
            5,
            3_000,
            Event::RecallDone {
                space: space.clone(),
                question: 0,
                latency_ms: 5,
            },
        );
        push(
            6,
            3_000,
            Event::QuestionJudged {
                space,
                question: 0,
                category: "single_hop".into(),
                verdict: Verdict::Correct,
            },
        );
        let snapshot = state.snapshot(3_000);
        assert_eq!(
            snapshot.rates_60s,
            Rates {
                writes_per_sec: 1.0,
                reads_per_sec: 0.5,
                judged_per_sec: 0.5
            }
        );
        assert_eq!(snapshot.eta_seconds, Some(4));
        let snapshot = state.snapshot(61_000);
        assert_eq!(snapshot.rates_60s.writes_per_sec, 1.0 / 60.0);
        assert_eq!(
            state.snapshot(63_000).rates_60s,
            Rates {
                writes_per_sec: 0.0,
                reads_per_sec: 0.0,
                judged_per_sec: 0.0
            }
        );
    }

    #[test]
    fn confidence_bounds_handle_ungraded_binary_and_partial_scores() {
        assert!(Grades::default().accuracy().is_none());
        let binary = Grades {
            correct: 8,
            partial: 0,
            incorrect: 2,
        }
        .accuracy()
        .unwrap();
        assert!((binary.point - 0.8).abs() < 1e-12);
        assert!((binary.lower - 0.490_162_472_3).abs() < 1e-8);
        assert!((binary.upper - 0.943_317_848_5).abs() < 1e-8);
        let extremes = Grades {
            correct: 10,
            partial: 0,
            incorrect: 0,
        }
        .accuracy()
        .unwrap();
        assert!(extremes.lower < 0.73);
        assert!((extremes.upper - 1.0).abs() < 1e-12);
        let partial = Grades {
            correct: 30,
            partial: 40,
            incorrect: 30,
        }
        .accuracy()
        .unwrap();
        assert!((partial.point - 0.5).abs() < 1e-12);
        assert!((partial.lower - 0.364_189_848).abs() < 1e-7);
        assert!((partial.upper - 0.635_810_152).abs() < 1e-7);
    }
}
