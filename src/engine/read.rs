//! Phase 2: one question's retrieval, synthesis and judging, and what grading
//! it billed.

use crate::bench::core::instance::EvalInstance;
use crate::bench::core::outcome::QuestionResult;
use crate::client::harness::Premise;
use crate::report::run_report::{FailStage, PlanTrace, QuestionRecord, RetrievedMemory};
use brain_db_sdk::wire::types::{CheckedAnswerWire, Paths, RecallTrace, Sets};

mod memory_list;
mod question;

pub use memory_list::verify_memory_list;
pub use question::run_question;

/// The full output of [`run_question`]: the summary result plus
/// the run-report extras (full retrieved memories + attributed fail stage).
#[derive(serde::Serialize, serde::Deserialize)]
pub struct QuestionRun {
    result: QuestionResult,
    retrieved: Vec<RetrievedMemory>,
    /// The recall's sets, from its final frame.
    sets: Sets,
    /// The recall's paths, from its final frame.
    #[serde(default, skip_serializing_if = "Paths::is_empty")]
    paths: Paths,
    /// The recall's checked disposition, when published on its final frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    checked_answer: Option<Box<CheckedAnswerWire>>,
    fail_stage: Option<FailStage>,
    plan_trace: Option<PlanTrace>,
    recall_trace: Option<Box<RecallTrace>>,
    /// The recall's premise check, when it ran.
    premise: Option<Premise>,
    /// Harness-side LLM tokens grading this question cost — the verdict call
    /// and the support call added.
    ///
    /// Not on [`QuestionResult`], so it does not reach the report's
    /// `per_question` array: the figure is summed into
    /// `BenchmarkMeta::judge_token_total` and that is the only place it
    /// currently surfaces. Publishing it per question needs a field on
    /// `QuestionResult`, whose construction sites span ten files.
    judge_tokens: Option<u64>,
    heuristic_fallback: bool,
    reader_context_tokens: u64,
}

impl QuestionRun {
    /// Move the summary into the control arm ledger.
    pub fn into_result(self) -> QuestionResult {
        self.result
    }

    /// Measured grading spend, or None when either call was unmeasured.
    pub fn judge_tokens(&self) -> Option<u64> {
        self.judge_tokens
    }

    /// Move read evidence into its report record and retain the result summary.
    pub fn into_record_and_result(self) -> (QuestionRecord, QuestionResult) {
        let Self {
            result,
            retrieved,
            sets,
            paths,
            checked_answer,
            fail_stage,
            plan_trace,
            recall_trace,
            premise,
            judge_tokens: _,
            heuristic_fallback: _,
            reader_context_tokens,
        } = self;
        let record = QuestionRecord {
            result: result.clone(),
            reader_context_tokens,
            retrieved,
            sets,
            paths,
            checked_answer,
            fail_stage,
            plan_trace,
            recall_trace,
            premise,
            write_settlement: None,
        };
        (record, result)
    }
}

/// Add two grading-cost figures under the convention on
/// [`JudgeResult::grading_tokens`]: `None` absorbs, because a sum that includes
/// one unknowable call is a floor and not the bill.
fn add_grading_tokens(verdict: Option<u64>, support: Option<u64>) -> Option<u64> {
    Some(verdict?.saturating_add(support?))
}

/// Grading spend for one report, accumulated from the per-question figures.
///
/// The authority for `BenchmarkMeta::judge_token_total`. It is built from the
/// questions rather than read off `LlmJudge::judge_token_total` because one
/// grader is shared across every pass of a repeated run, making the grader's
/// own accumulator a lifetime total while this is per report — see that
/// method's reconciliation note. Within one pass the two agree.
#[derive(Clone, Copy, Default)]
pub struct GradingSpend {
    tokens: u64,
    /// Set once any question's cost could not be established. While it is set
    /// the sum is a floor, so [`Self::total`] withholds a number rather than
    /// publishing the floor as one — the rule `UsageTally::total` applies one
    /// level down.
    unmeasured: bool,
    heuristic_fallbacks: usize,
}

impl GradingSpend {
    /// Fold one question's grading cost in.
    pub fn question(&mut self, question: &QuestionRun) {
        self.heuristic_fallbacks += usize::from(question.heuristic_fallback);
        self.push(question.judge_tokens());
    }

    pub fn push(&mut self, question: Option<u64>) {
        match question {
            Some(n) => self.tokens = self.tokens.saturating_add(n),
            None => self.unmeasured = true,
        }
    }

    /// Fold in the spend accumulated by one conversation's task.
    pub fn merge(&mut self, other: Self) {
        self.tokens = self.tokens.saturating_add(other.tokens);
        self.unmeasured |= other.unmeasured;
        self.heuristic_fallbacks += other.heuristic_fallbacks;
    }

    pub fn heuristic_fallbacks(self) -> usize {
        self.heuristic_fallbacks
    }

    /// Tokens this report's grading billed, or `None` when the figure would be
    /// a floor. `Some(0)` is a real answer: a heuristic or retrieval-only run
    /// grades without a model and genuinely spends nothing.
    pub fn total(self) -> Option<u64> {
        (!self.unmeasured).then_some(self.tokens)
    }
}

/// Select the benchmark-provided evidence text when the normalized gold
/// answer identifies it; the answer itself is the fallback for datasets whose
/// evidence is paraphrased rather than quoted.
fn oracle_cue(instance: &EvalInstance) -> &str {
    let answer = instance.answer.to_ascii_lowercase();
    instance
        .sessions
        .iter()
        .flat_map(|s| s.turns.iter())
        .find(|turn| turn.role == "user" && turn.content.to_ascii_lowercase().contains(&answer))
        .map_or(instance.answer.as_str(), |turn| turn.content.as_str())
}

/// Pair each question with the next instance, wrapping at the run boundary.
/// This makes the mutation arm reproducible and ensures a non-self memory
/// source whenever the run has more than one instance.
#[must_use]
pub fn shuffled_index(index: usize, instance_count: usize) -> Option<usize> {
    if instance_count < 2 {
        None
    } else {
        Some((index + 1) % instance_count)
    }
}

/// Grading cost: per question, and what a report's total is allowed to say
/// about a run whose cost is partly unknowable.
#[cfg(test)]
mod grading_spend_tests;

#[cfg(test)]
mod question_run_tests;
