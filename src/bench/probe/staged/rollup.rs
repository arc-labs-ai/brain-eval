//! Running read totals and the failure-stage buckets.

use crate::bench::core::outcome::Verdict;

use super::read::ReadRecord;

/// Running totals across all reads.
#[derive(Default)]
pub struct ReadRollup {
    pub total: usize,
    pub correct: usize,
    pub partial: usize,
    score_sum: f64,
    pub fail_retrieval: usize,
    pub fail_abstention: usize,
    pub fail_answer_drop: usize,
    pub fail_wrong: usize,
}

impl ReadRollup {
    pub fn record(&mut self, r: &ReadRecord) {
        self.total += 1;
        self.score_sum += r.verdict.score();
        match r.verdict {
            Verdict::Correct => self.correct += 1,
            Verdict::Partial => self.partial += 1,
            // Incorrect scores zero; NotJudged was never graded. Neither adds
            // to a bucket — and the staged probe always judges, so NotJudged
            // reaching here would mean the probe was run in a mode it does
            // not support.
            Verdict::Incorrect | Verdict::NotJudged => {}
        }
        match r.fail_stage {
            Some(s) if s.contains("abstention") => self.fail_abstention += 1,
            Some(s) if s.contains("answer dropped") => self.fail_answer_drop += 1,
            Some(s) if s.contains("retrieval") => self.fail_retrieval += 1,
            Some(_) => self.fail_wrong += 1,
            None => {}
        }
    }

    pub fn score(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.score_sum / self.total as f64
        }
    }
}
