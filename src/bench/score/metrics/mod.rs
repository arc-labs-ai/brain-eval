//! Aggregate metrics shape + the top-level `compute_full_metrics`
//! entry point that turns a `Vec<QuestionResult>` into an
//! `EvalMetrics`.
//!
//! This directory owns the **aggregate accuracy + token + write-quality**
//! computation, one mechanism per submodule, assembled here. Latency and
//! retrieval-quality stats live in their own sibling files
//! ([`crate::bench::score::latency`], [`crate::bench::score::retrieval`])
//! because they grow on different cadences.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::bench::core::instance::QuestionType;
use crate::bench::core::outcome::{JudgeResult, QuestionResult};
use crate::bench::score::context_recall::{compute_context_recall, ContextRecallStats};
use crate::bench::score::latency::{compute_latency_stats, LatencyStats};
use crate::bench::score::retrieval::{compute_retrieval_stats, EvidenceTurns, RetrievalStats};

mod accuracy;
mod answer_shape;
mod tokens;
mod write_quality;

pub use accuracy::{
    CapabilityCoverage, CapabilityMetrics, DimensionMetrics, CAPABILITY_MIN_CONFIDENCE_COUNT,
};
pub use answer_shape::AnswerShapeMetrics;
pub use tokens::{TokenMetric, TokenStats};
pub use write_quality::{ConversationWriteCounts, WriteQualityMetrics};

use accuracy::{aggregate_capabilities, aggregate_dimensions};
use answer_shape::compute_answer_shape;
use tokens::compute_token_stats;
use write_quality::compute_write_quality;

/// Retrieval metric whose value should be trusted for a benchmark's primary
/// retrieval reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalMetric {
    /// LLM-judged answer-supporting context.
    ContextRecall,
    /// Exact answer-string overlap in the ranked memories.
    SubstringRecall,
    /// Rank-sensitive retrieval quality at five results.
    NdcgAt5,
}

impl Default for SignalMetric {
    /// Context recall is the conservative default: it is judged against
    /// whether the retrieved memories actually support the gold answer,
    /// so it cannot credit a benchmark whose questions share no wording
    /// with their evidence. A benchmark that declares nothing is read
    /// under the metric least likely to overstate it.
    fn default() -> Self {
        Self::ContextRecall
    }
}

impl SignalMetric {
    /// Stable identifier used in machine-readable reports.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::ContextRecall => "context_recall",
            Self::SubstringRecall => "substring_recall",
            Self::NdcgAt5 => "ndcg_at_5",
        }
    }

    /// Human-readable report label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ContextRecall => "context recall",
            Self::SubstringRecall => "substring recall",
            Self::NdcgAt5 => "NDCG@5",
        }
    }
}

/// Full aggregate metrics for one benchmark run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalMetrics {
    /// Mean score across all questions (1.0 / 0.5 / 0.0).
    pub accuracy: Option<f64>,
    /// Per-dimension accuracy breakdown, keyed by [`QuestionType::tag`].
    pub per_dimension: HashMap<String, DimensionMetrics>,
    /// Accuracy and retrieval figures for every stable memory capability axis.
    #[serde(default)]
    pub per_capability: Vec<CapabilityMetrics>,
    /// Total questions evaluated.
    pub total_questions: usize,
    /// Questions with a graded verdict; the denominator for accuracy and the
    /// correct/partial/incorrect counts.
    pub graded_questions: usize,
    /// Questions scored 1.0.
    pub correct: usize,
    /// Questions scored 0.5.
    pub partial: usize,
    /// Questions scored 0.0.
    pub incorrect: usize,
    /// Write + read latency percentiles.
    pub latency: LatencyStats,
    /// Token usage summary.
    pub tokens: TokenStats,
    /// Answer-supporting context recall — the headline retrieval metric.
    /// Asks an LLM judge whether the retrieved memories fully support the
    /// gold answer, decoupled from how the synthesizer phrased it. `None`
    /// on a heuristic-only run (the support judge needs the LLM). This
    /// replaces substring recall@k as the retrieval headline.
    pub context_recall: Option<ContextRecallStats>,
    /// Recall@k, NDCG@k and MRR, scored by the rule named in
    /// `RetrievalStats::scoring`. LoCoMo uses evidence-turn scoring: a
    /// retrieved memory is relevant when it matches an annotated evidence
    /// turn. Other benchmarks use answer-substring scoring (a deprecated
    /// diagnostic — Kamalloo 2023 / NoLiMa): a memory is relevant when it
    /// contains the gold answer string, so correct-but-paraphrased retrieval
    /// scores 0; read it against the headline `context_recall`.
    /// `None` when no question returned any memories (all abstentions).
    pub retrieval: Option<RetrievalStats>,
    /// Accuracy and precision split by the router's answer shape
    /// (one memory / a set / honest abstention). This is how the read
    /// path actually behaves now that recall is a smart router, not a
    /// flat top-k list.
    pub answer_shape: AnswerShapeMetrics,
    /// Questions where session ingestion failed (infrastructure error,
    /// not model behaviour).
    pub ingestion_errors: usize,
    /// Questions where retrieval failed (infrastructure error).
    pub retrieval_errors: usize,
    /// Encode-side quality (accepted / merged / discarded counters).
    pub write_quality: WriteQualityMetrics,
}

// ---------------------------------------------------------------------------
// compute_full_metrics
// ---------------------------------------------------------------------------

/// Compute aggregate metrics from question results and per-conversation writes.
#[must_use]
pub fn compute_full_metrics(
    results: &[QuestionResult],
    conversation_writes: &[ConversationWriteCounts],
) -> EvalMetrics {
    compute_metrics_with_retrieval(results, conversation_writes, compute_retrieval_stats)
}

/// Compute benchmark metrics with LoCoMo evidence relevance.
#[must_use]
pub fn compute_evidence_metrics(
    results: &[QuestionResult],
    conversation_writes: &[ConversationWriteCounts],
    evidence: &EvidenceTurns,
) -> EvalMetrics {
    compute_metrics_with_retrieval(results, conversation_writes, |results| {
        evidence.score(results)
    })
}

fn compute_metrics_with_retrieval(
    results: &[QuestionResult],
    conversation_writes: &[ConversationWriteCounts],
    retrieval: impl Fn(&[QuestionResult]) -> Option<RetrievalStats>,
) -> EvalMetrics {
    let total_questions = results.len();
    // ACCURACY IS SCORED OVER GRADED QUESTIONS ONLY.
    //
    // A retrieval-only run synthesises no answer and calls no judge, so every
    // verdict comes back `NotJudged`. Counting those in the denominator would
    // report a flawless retrieval run as 0.0 accuracy — the exact misreading
    // the variant exists to prevent. They are excluded from both sides, so a
    // retrieval-only run reports accuracy over zero questions (unavailable, with
    // `correct`/`partial`/`incorrect` all zero) and the retrieval metrics
    // carry the signal.
    let graded: Vec<f64> = results
        .iter()
        .filter(|r| r.verdict.is_graded())
        .map(|r| r.score)
        .collect();
    let graded_questions = graded.len();

    #[allow(clippy::float_cmp)]
    let correct = graded.iter().filter(|&&s| s == 1.0).count();
    let partial = graded
        .iter()
        .filter(|&&s| (s - 0.5).abs() < f64::EPSILON)
        .count();
    let incorrect = graded_questions.saturating_sub(correct + partial);
    let accuracy = if graded_questions == 0 {
        None
    } else {
        #[allow(clippy::cast_precision_loss)]
        let denom = graded_questions as f64;
        Some(graded.iter().sum::<f64>() / denom)
    };

    let judge_results: Vec<JudgeResult> = results
        .iter()
        .map(|r| JudgeResult {
            question_id: r.question_id.clone(),
            verdict: r.verdict,
            // `None`, not `Some(0)`: this rebuilds a `JudgeResult` from a
            // `QuestionResult` that never carried the grading cost, so the
            // figure is unknown here rather than known to be zero. It feeds
            // `aggregate_dimensions`, which ignores cost.
            grading_tokens: None,
            score: r.score,
            reasoning: r.judge_reasoning.clone(),
        })
        .collect();
    let types: Vec<QuestionType> = results.iter().map(|r| r.question_type).collect();
    let per_dimension = aggregate_dimensions(&judge_results, &types);
    let per_capability = aggregate_capabilities(results, &retrieval);

    let ingestion_errors = results.iter().filter(|r| r.ingestion_failed).count();
    let retrieval_errors = results.iter().filter(|r| r.retrieval_failed).count();

    EvalMetrics {
        accuracy,
        per_dimension,
        per_capability,
        total_questions,
        graded_questions,
        correct,
        partial,
        incorrect,
        latency: compute_latency_stats(results, conversation_writes),
        tokens: compute_token_stats(results),
        context_recall: compute_context_recall(results),
        retrieval: retrieval(results),
        answer_shape: compute_answer_shape(results),
        ingestion_errors,
        retrieval_errors,
        write_quality: compute_write_quality(conversation_writes),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::core::instance::QuestionType;
    use crate::bench::core::outcome::{AnswerKind, Verdict};

    pub fn qr(answer_kind: AnswerKind, verdict: Verdict, system_answer: &str) -> QuestionResult {
        QuestionResult {
            question_id: "q".into(),
            question_type: QuestionType::SingleHop,
            question: String::new(),
            ground_truth: String::new(),
            system_answer: system_answer.into(),
            answer_kind,
            verdict,
            score: verdict.score(),
            write_latency_ms: 0,
            read_latency_ms: 0,
            tokens_write: 0,
            tokens_read: 0,
            synth_tokens: None,
            memories_retrieved: 0,
            retrieved_memory_contents: Vec::new(),
            judge_reasoning: String::new(),
            context_supported: None,
            context_support_reasoning: String::new(),
            ingestion_failed: false,
            retrieval_failed: false,
            write_attempted: 0,
            write_stored: 0,
            write_deduplicated: 0,
            dataset_category: None,
        }
    }

    // ── retrieval-only runs (accuracy plan §6) ────────────────────────────

    /// THE MISREADING THIS GUARDS AGAINST. A retrieval-only run synthesises no
    /// answer and calls no judge, so every verdict is `NotJudged`. If those
    /// counted in the denominator, a flawless retrieval run would report
    /// 0.0 accuracy and read as total failure.
    #[test]
    fn ungraded_questions_are_excluded_from_accuracy() {
        let results = vec![
            qr(AnswerKind::Single, Verdict::NotJudged, ""),
            qr(AnswerKind::Single, Verdict::NotJudged, ""),
            qr(AnswerKind::Many, Verdict::NotJudged, ""),
        ];
        let m = compute_full_metrics(&results, &[]);
        assert_eq!(m.total_questions, 3, "the run still saw three questions");
        assert_eq!(m.correct, 0);
        assert_eq!(m.partial, 0);
        assert_eq!(
            m.incorrect, 0,
            "ungraded must NOT be counted as incorrect — that is the bug"
        );
        assert!(
            m.accuracy.is_none(),
            "no graded questions => accuracy is unavailable"
        );
    }

    /// A mixed run scores only what was graded: one Correct out of one graded
    /// question is 1.0, regardless of how many went unjudged alongside it.
    #[test]
    fn accuracy_is_scored_over_graded_questions_only() {
        let results = vec![
            qr(AnswerKind::Single, Verdict::Correct, "Berlin"),
            qr(AnswerKind::Single, Verdict::NotJudged, ""),
            qr(AnswerKind::Single, Verdict::NotJudged, ""),
        ];
        let m = compute_full_metrics(&results, &[]);
        assert_eq!(m.correct, 1);
        assert_eq!(m.incorrect, 0);
        assert!(
            (m.accuracy.unwrap_or_default() - 1.0).abs() < f64::EPSILON,
            "1 correct of 1 graded = 1.0, not 1/3; got {}",
            m.accuracy.unwrap_or_default()
        );
    }

    #[test]
    fn not_judged_is_not_graded_but_incorrect_is() {
        assert!(!Verdict::NotJudged.is_graded());
        for v in [Verdict::Correct, Verdict::Partial, Verdict::Incorrect] {
            assert!(v.is_graded(), "{v:?} is a judgement");
        }
    }
}
