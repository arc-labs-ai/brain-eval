//! Accuracy aggregation — the per-dimension and per-capability breakdowns.
//!
//! Every figure here shares the headline's denominator: graded questions
//! only, so an ungraded question is absent from both sides rather than
//! counted as incorrect.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::bench::capability::Capability;
use crate::bench::core::instance::QuestionType;
use crate::bench::core::outcome::{JudgeResult, QuestionResult};
use crate::bench::score::context_recall::{compute_context_recall, ContextRecallStats};
use crate::bench::score::retrieval::RetrievalStats;

/// Whether a capability has any benchmark questions to measure it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityCoverage {
    /// At least one question in this run mapped to the axis, so its score is a measurement.
    Covered,
    /// No question exercised the axis, so it has no score; this is reported as a gap rather than as zero.
    NotCovered,
}

/// Aggregate accuracy and retrieval signals for one capability axis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapabilityMetrics {
    /// Stable capability id and report ordering key.
    pub capability: Capability,
    /// Explicitly distinguishes an absent axis from a measured zero.
    pub coverage: CapabilityCoverage,
    /// Questions mapped to this capability, including ungraded questions.
    pub count: usize,
    /// Questions contributing to accuracy.
    pub graded_count: usize,
    /// Mean score over graded questions, matching the headline denominator.
    pub accuracy: Option<f64>,
    /// Answer-supporting retrieval signal, when support verdicts exist.
    pub context_recall: Option<ContextRecallStats>,
    /// Lexical retrieval diagnostics, when ranked memories exist.
    pub retrieval: Option<RetrievalStats>,
    /// True when the axis has fewer than the minimum useful sample size.
    pub low_confidence: bool,
}

/// Fewer than this many questions is reported as low-confidence.
pub const CAPABILITY_MIN_CONFIDENCE_COUNT: usize = 5;

/// Accuracy for a single evaluation dimension.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DimensionMetrics {
    /// Mean score for this dimension.
    pub accuracy: Option<f64>,
    /// Total questions in this dimension, including ungraded questions.
    pub count: usize,
    /// Graded questions in this dimension; the denominator for accuracy and
    /// the correct/partial/incorrect counts.
    pub graded_count: usize,
    /// Questions scored 1.0.
    pub correct: usize,
    /// Questions scored 0.5.
    pub partial: usize,
    /// Questions scored 0.0.
    pub incorrect: usize,
}

pub fn aggregate_capabilities(
    results: &[QuestionResult],
    retrieval: impl Fn(&[QuestionResult]) -> Option<RetrievalStats>,
) -> Vec<CapabilityMetrics> {
    Capability::ALL
        .into_iter()
        .map(|capability| {
            let selected: Vec<QuestionResult> = results
                .iter()
                .filter(|result| Capability::from(result.question_type) == capability)
                .cloned()
                .collect();
            let graded_count = selected.iter().filter(|r| r.verdict.is_graded()).count();
            let accuracy = if graded_count == 0 {
                None
            } else {
                Some(
                    selected
                        .iter()
                        .filter(|r| r.verdict.is_graded())
                        .map(|r| r.score)
                        .sum::<f64>()
                        / graded_count as f64,
                )
            };
            CapabilityMetrics {
                capability,
                coverage: if selected.is_empty() {
                    CapabilityCoverage::NotCovered
                } else {
                    CapabilityCoverage::Covered
                },
                count: selected.len(),
                graded_count,
                accuracy,
                context_recall: compute_context_recall(&selected),
                retrieval: retrieval(&selected),
                low_confidence: !selected.is_empty()
                    && selected.len() < CAPABILITY_MIN_CONFIDENCE_COUNT,
            }
        })
        .collect()
}

pub fn aggregate_dimensions(
    results: &[JudgeResult],
    types: &[QuestionType],
) -> HashMap<String, DimensionMetrics> {
    let mut by_type: HashMap<QuestionType, Vec<f64>> = HashMap::new();
    for (result, qtype) in results.iter().zip(types.iter()) {
        if result.verdict.is_graded() {
            by_type.entry(*qtype).or_default().push(result.score);
        } else {
            by_type.entry(*qtype).or_default();
        }
    }
    by_type
        .into_iter()
        .map(|(qtype, scores)| {
            let count = results
                .iter()
                .zip(types.iter())
                .filter(|(_, result_type)| **result_type == qtype)
                .count();
            let graded_count = scores.len();
            #[allow(clippy::float_cmp)]
            let correct = scores.iter().filter(|&&s| s == 1.0).count();
            let partial = scores
                .iter()
                .filter(|&&s| (s - 0.5).abs() < f64::EPSILON)
                .count();
            let incorrect = graded_count.saturating_sub(correct + partial);
            let accuracy = if graded_count == 0 {
                None
            } else {
                Some(scores.iter().sum::<f64>() / graded_count as f64)
            };
            (
                qtype.tag().to_owned(),
                DimensionMetrics {
                    accuracy,
                    count,
                    graded_count,
                    correct,
                    partial,
                    incorrect,
                },
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::core::outcome::{AnswerKind, Verdict};
    use crate::bench::score::metrics::{compute_full_metrics, tests::qr};

    #[test]
    fn capability_aggregation_keeps_accuracy_and_retrieval_together() {
        let mut fact = qr(AnswerKind::Single, Verdict::Correct, "Berlin");
        fact.question_type = QuestionType::SingleHop;
        fact.ground_truth = "Berlin".into();
        fact.retrieved_memory_contents = vec!["Berlin".into()];
        let mut temporal = qr(AnswerKind::Single, Verdict::Incorrect, "Paris");
        temporal.question_type = QuestionType::Temporal;
        temporal.ground_truth = "Paris".into();
        temporal.retrieved_memory_contents = vec!["Paris".into()];

        let metrics = compute_full_metrics(&[fact, temporal], &[]);
        let fact_metrics = &metrics.per_capability[0];
        let temporal_metrics = &metrics.per_capability[2];
        assert_eq!(fact_metrics.capability.id(), "fact_recall");
        assert_eq!(fact_metrics.count, 1);
        assert_eq!(fact_metrics.graded_count, 1);
        assert_eq!(fact_metrics.accuracy, Some(1.0));
        assert_eq!(
            fact_metrics.retrieval.as_ref().map(|r| r.recall_at_1),
            Some(1.0)
        );
        assert_eq!(temporal_metrics.count, 1);
        assert_eq!(temporal_metrics.accuracy, Some(0.0));
    }

    #[test]
    fn capability_aggregation_marks_uncovered_axes_explicitly() {
        let metrics =
            compute_full_metrics(&[qr(AnswerKind::Single, Verdict::Correct, "Berlin")], &[]);
        let context_execution = metrics
            .per_capability
            .iter()
            .find(|m| m.capability == Capability::ContextExecution)
            .expect("all capability axes are present");
        assert_eq!(context_execution.coverage, CapabilityCoverage::NotCovered);
        assert_eq!(context_execution.count, 0);
        assert!(!context_execution.low_confidence);
        assert!(context_execution.retrieval.is_none());
    }
}
