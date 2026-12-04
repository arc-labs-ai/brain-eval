//! Answer-supporting context recall — the headline retrieval metric.
//!
//! Substring recall@k (see [`crate::bench::score::retrieval`]) asks "does the
//! gold answer string appear in a retrieved memory?" — which rewards
//! lexical overlap and punishes correct-but-paraphrased retrieval. That
//! gap is the whole point of the Kamalloo 2023 / NoLiMa critiques: a
//! retriever can score 0 on substring recall while having returned
//! exactly the memory that supports the answer.
//!
//! This metric instead asks an LLM judge a retrieval-only question: *can
//! the gold answer be derived ENTIRELY from these retrieved memories?*
//! It measures whether Brain surfaced the supporting context, decoupled
//! from whether the synthesizer then phrased the answer well. That makes
//! it the honest "did we retrieve the right memory" number.
//!
//! Per-question support is recorded as
//! [`crate::bench::core::outcome::QuestionResult::context_supported`] — `None`
//! when no LLM judge was configured (the support judge needs the LLM, so
//! a heuristic run leaves it unjudged rather than guessing).
//!
//! # Not measured is not zero, and not the accuracy population
//!
//! Two invariants this file exists to hold, because this is the declared
//! signal metric for LoCoMo and LongMemEval and both failure modes read as
//! a real measurement:
//!
//! 1. **An unmeasured run has no rate at all.**
//!    [`compute_context_recall`] returns `None` rather than `Some(0.0)`
//!    when nothing was judged, and never returns `Some` with
//!    `n_judged == 0`. A `0.0` in a report therefore always means "judged,
//!    and the context did not support the answer" — never "no judge ran".
//!    The text reporter renders the `None` as
//!    `Context recall (headline) : n/a  (no LLM judge; run with --features live-llm)`.
//! 2. **Its denominator is not the accuracy denominator.** Accuracy is
//!    scored over questions with a graded verdict; this is scored over
//!    questions with a *support* verdict, which is a strictly narrower
//!    population in every run the runner produces. The two diverge
//!    whenever retrieval failed for a question (the answer is still graded,
//!    the support judge is skipped — nothing meaningful to grade) or the
//!    support call itself failed or came back unparseable (`None`, same as
//!    no judge). So `n_judged <= graded_questions`, and the gap is real
//!    rather than theoretical. [`ContextRecallStats::n_questions`] carries
//!    the population the metric was offered, so a reader (or a reporter)
//!    can see the gap instead of assuming the figure beside accuracy was
//!    computed over the same questions.

use serde::{Deserialize, Serialize};

use crate::bench::core::outcome::QuestionResult;

/// Answer-supporting context recall over a run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextRecallStats {
    /// Fraction of *judged* questions whose retrieved memories fully
    /// support the gold answer. `n_supported / n_judged`.
    pub supported_rate: f64,
    /// Questions the support judge actually graded (those with a judge
    /// configured and a retrieved set to grade). The denominator of
    /// [`Self::supported_rate`], and never zero — see the module docs.
    pub n_judged: usize,
    /// Of those, how many had answer-supporting context.
    pub n_supported: usize,
    /// Questions this metric was computed over, judged or not — the whole
    /// population, which is NOT the same as [`Self::n_judged`]. Present so
    /// the coverage gap is readable off the report instead of inferred:
    /// `n_judged < n_questions` means some questions carry no support
    /// verdict (retrieval failure, or a failed support call), and the rate
    /// speaks only for the ones that do. `#[serde(default)]` so artifacts
    /// written before this field existed still deserialise — they report 0,
    /// which `n_judged > n_questions` makes obvious as "unrecorded".
    #[serde(default)]
    pub n_questions: usize,
}

impl ContextRecallStats {
    /// Questions with no support verdict: the population this rate does
    /// *not* speak for. Saturating, so an old artifact with an unrecorded
    /// [`Self::n_questions`] reads 0 rather than underflowing.
    #[must_use]
    pub const fn n_unjudged(&self) -> usize {
        self.n_questions.saturating_sub(self.n_judged)
    }

    /// Whether every question in the population carries a support verdict.
    /// False means the rate is scored over a subset and must not be read as
    /// a figure over the same questions as accuracy.
    #[must_use]
    pub const fn covers_every_question(&self) -> bool {
        self.n_questions == self.n_judged
    }
}

/// Aggregate answer-supporting context recall. Returns `None` when no
/// question carries a support verdict (heuristic-only run, or no judge),
/// so the report can fall back to showing substring recall as the only
/// retrieval signal rather than printing a misleading `0.0`.
#[must_use]
pub fn compute_context_recall(results: &[QuestionResult]) -> Option<ContextRecallStats> {
    let mut n_judged = 0usize;
    let mut n_supported = 0usize;
    for r in results {
        if let Some(supported) = r.context_supported {
            n_judged += 1;
            if supported {
                n_supported += 1;
            }
        }
    }
    // NOT MEASURED IS NOT ZERO. The only honest output for a population
    // nobody judged is the absence of a figure: a `Some(0.0)` here would
    // print as a hard retrieval failure in every report that reads this.
    if n_judged == 0 {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let supported_rate = n_supported as f64 / n_judged as f64;
    Some(ContextRecallStats {
        supported_rate,
        n_judged,
        n_supported,
        n_questions: results.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::core::instance::QuestionType;
    use crate::bench::core::outcome::{AnswerKind, Verdict};

    fn qr(context_supported: Option<bool>) -> QuestionResult {
        QuestionResult {
            question_id: "q".into(),
            question_type: QuestionType::SingleHop,
            question: String::new(),
            ground_truth: String::new(),
            system_answer: String::new(),
            answer_kind: AnswerKind::Single,
            verdict: Verdict::Correct,
            score: 1.0,
            write_latency_ms: 0,
            read_latency_ms: 0,
            tokens_write: 0,
            tokens_read: 0,
            synth_tokens: None,
            memories_retrieved: 0,
            retrieved_memory_contents: Vec::new(),
            judge_reasoning: String::new(),
            context_supported,
            context_support_reasoning: String::new(),
            ingestion_failed: false,
            retrieval_failed: false,
            write_attempted: 0,
            write_stored: 0,
            write_deduplicated: 0,
            dataset_category: None,
        }
    }

    #[test]
    fn none_when_no_question_is_judged() {
        let results = vec![qr(None), qr(None)];
        assert!(compute_context_recall(&results).is_none());
    }

    #[test]
    fn none_on_an_empty_run() {
        assert!(compute_context_recall(&[]).is_none());
    }

    /// A heuristic run leaves every support verdict `None`, so the metric
    /// is absent and the reporter prints `n/a`. The thing that must never
    /// happen is a `Some(0.0)` — that reads as "we retrieved nothing
    /// useful" when in truth nobody looked.
    #[test]
    fn an_unjudged_run_never_reports_a_zero_rate() {
        let results = vec![qr(None), qr(None), qr(None)];
        let computed = compute_context_recall(&results);
        assert!(computed.is_none(), "unjudged must be absent, not 0.0");
        // And when it IS present, the denominator is never empty, so a
        // reported 0.0 can only mean "judged and unsupported".
        let judged = compute_context_recall(&[qr(Some(false))]).expect("one judged");
        assert!(judged.n_judged > 0);
        assert!(judged.supported_rate.abs() < f64::EPSILON);
    }

    #[test]
    fn rate_counts_only_judged_questions() {
        // 2 supported, 1 not, 1 unjudged => 2/3, not 2/4.
        let results = vec![qr(Some(true)), qr(Some(true)), qr(Some(false)), qr(None)];
        let s = compute_context_recall(&results).expect("some judged");
        assert_eq!(s.n_judged, 3);
        assert_eq!(s.n_supported, 2);
        assert!((s.supported_rate - 2.0 / 3.0).abs() < 1e-9);
    }

    /// The population the rate does not speak for is recorded, so this
    /// figure cannot be read as covering the same questions as the
    /// accuracy printed beside it.
    #[test]
    fn the_unjudged_population_is_recorded_not_hidden() {
        let results = vec![qr(Some(true)), qr(Some(false)), qr(None), qr(None)];
        let s = compute_context_recall(&results).expect("some judged");
        assert_eq!(s.n_questions, 4, "whole population");
        assert_eq!(s.n_judged, 2, "support-judged population");
        assert_eq!(s.n_unjudged(), 2);
        assert!(!s.covers_every_question());
    }

    #[test]
    fn full_coverage_says_so() {
        let results = vec![qr(Some(true)), qr(Some(false))];
        let s = compute_context_recall(&results).expect("some judged");
        assert_eq!(s.n_questions, 2);
        assert_eq!(s.n_unjudged(), 0);
        assert!(s.covers_every_question());
    }

    /// An artifact written before `n_questions` existed deserialises with
    /// 0 there; the derived accessors must not underflow on it.
    #[test]
    fn an_older_artifact_without_the_population_does_not_underflow() {
        let s: ContextRecallStats =
            serde_json::from_str(r#"{"supported_rate":0.5,"n_judged":4,"n_supported":2}"#)
                .expect("legacy shape deserialises");
        assert_eq!(s.n_questions, 0);
        assert_eq!(s.n_unjudged(), 0);
        assert!(!s.covers_every_question());
    }
}
