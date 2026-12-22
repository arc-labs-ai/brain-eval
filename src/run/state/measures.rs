//! Rolling activity windows, grade tallies and per-space progress counters.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::RATE_SECONDS;
use crate::bench::core::outcome::Verdict;
use crate::bench::score::meta_judge::wilson_interval;
use crate::run::{SpaceKey, Unit, UnitState};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Activity {
    pub writes: u64,
    pub reads: u64,
    pub judged: u64,
    pub finished: u64,
}

#[derive(Clone, Default)]
struct Bucket {
    second: u64,
    activity: Activity,
}

#[derive(Clone)]
pub struct Rolling([Bucket; RATE_SECONDS]);

impl Default for Rolling {
    fn default() -> Self {
        Self(std::array::from_fn(|_| Bucket::default()))
    }
}

impl Rolling {
    pub fn at(&mut self, ms: u64) -> &mut Activity {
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

    pub fn totals(&self, now: u64) -> Activity {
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
pub struct Grades {
    pub correct: usize,
    pub partial: usize,
    pub incorrect: usize,
}

impl Grades {
    pub fn push(&mut self, verdict: Verdict) {
        match verdict {
            Verdict::Correct => self.correct += 1,
            Verdict::Partial => self.partial += 1,
            Verdict::Incorrect => self.incorrect += 1,
            Verdict::NotJudged => {}
        }
    }

    pub fn retract(&mut self, verdict: Verdict) {
        match verdict {
            Verdict::Correct => self.correct -= 1,
            Verdict::Partial => self.partial -= 1,
            Verdict::Incorrect => self.incorrect -= 1,
            Verdict::NotJudged => {}
        }
    }

    pub fn accuracy(self) -> Option<Accuracy> {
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
pub struct Accuracy {
    pub point: f64,
    pub lower: f64,
    pub upper: f64,
    pub graded: usize,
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
pub struct SpaceProgress {
    pub space: SpaceKey,
    pub planned_writes: usize,
    pub planned_questions: usize,
    pub writes: usize,
    // Settled includes deduplicated ACKs, which introduce no new work.
    pub settled: usize,
    pub write_failures: usize,
    pub space_settled: bool,
    pub write_window: Option<usize>,
    pub writes_in_window: usize,
    /// Writes the space status settled whose lifecycle terminal never arrived.
    pub writes_unobserved: usize,
    pub reads: usize,
    pub judged: usize,
    pub finished: usize,
}

#[derive(Clone)]
pub struct SpaceState {
    pub counts: SpaceProgress,
    pub units: BTreeMap<Unit, UnitState>,
    pub failed_questions: BTreeMap<usize, (String, Verdict)>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rates {
    pub writes_per_sec: f64,
    pub reads_per_sec: f64,
    pub judged_per_sec: f64,
}
