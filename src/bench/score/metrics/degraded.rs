//! Recalls that answered with part of the read pipeline unavailable.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::bench::core::outcome::{QuestionResult, RecallDegradation};

/// How many of a run's recalls answered degraded, in total and per reason.
///
/// A degraded recall is a real answer read without part of the pipeline, or
/// with the semantic lane cut short or approximate — without the semantic
/// lane, the answer comes from term, entity and structured matches only — so
/// a figure over such recalls measures a smaller system than the one
/// configured.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DegradedRecalls {
    /// Recalls that reported a degradation.
    pub total: usize,
    /// Degraded recalls per reason; a reason no recall reported is absent.
    pub by_reason: BTreeMap<RecallDegradation, usize>,
}

impl DegradedRecalls {
    /// Count the degraded recalls among `results`.
    #[must_use]
    pub fn of(results: &[QuestionResult]) -> Self {
        let mut counts = Self::default();
        for reason in results.iter().filter_map(|result| result.recall_degraded) {
            counts.total += 1;
            *counts.by_reason.entry(reason).or_default() += 1;
        }
        counts
    }

    /// `semantic_unavailable 3, …` in reason order; empty when none degraded.
    #[must_use]
    pub fn reasons_label(&self) -> String {
        self.by_reason
            .iter()
            .map(|(reason, count)| format!("{} {count}", reason.id()))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::core::outcome::{AnswerKind, Verdict};
    use crate::bench::score::metrics::tests::qr;

    fn degraded(reason: Option<RecallDegradation>) -> QuestionResult {
        QuestionResult {
            recall_degraded: reason,
            evidence_ranks: None,
            ..qr(AnswerKind::Single, Verdict::Correct, "a")
        }
    }

    #[test]
    fn whole_recalls_count_no_degradation() {
        let counts = DegradedRecalls::of(&[degraded(None), degraded(None)]);
        assert_eq!(counts, DegradedRecalls::default());
        assert_eq!(counts.reasons_label(), "");
    }

    #[test]
    fn degraded_recalls_are_counted_in_total_and_per_reason() {
        let counts = DegradedRecalls::of(&[
            degraded(Some(RecallDegradation::SemanticUnavailable)),
            degraded(None),
            degraded(Some(RecallDegradation::SemanticUnavailable)),
        ]);
        assert_eq!(counts.total, 2);
        assert_eq!(
            counts
                .by_reason
                .get(&RecallDegradation::SemanticUnavailable),
            Some(&2)
        );
        assert_eq!(counts.reasons_label(), "semantic_unavailable 2");
    }

    #[test]
    fn run_metrics_carry_the_degraded_recalls_of_their_questions() {
        let metrics = crate::bench::score::metrics::compute_full_metrics(
            &[
                degraded(Some(RecallDegradation::SemanticUnavailable)),
                degraded(None),
            ],
            &[],
        );
        assert_eq!(metrics.degraded_recalls.total, 1);
    }

    #[test]
    fn per_reason_counts_serialize_under_the_reason_id() {
        let counts = DegradedRecalls::of(&[degraded(Some(RecallDegradation::SemanticUnavailable))]);
        let json = serde_json::to_value(&counts).expect("serialize");
        assert_eq!(
            json,
            serde_json::json!({"total": 1, "by_reason": {"semantic_unavailable": 1}})
        );
        let back: DegradedRecalls = serde_json::from_value(json).expect("deserialize");
        assert_eq!(back, counts);
    }

    /// An approximate or partial semantic read is counted under its own
    /// reason, so it stays visible beside recalls read without the lane.
    #[test]
    fn partial_and_approximate_semantic_reads_are_labelled_by_information_lost() {
        let counts = DegradedRecalls::of(&[
            degraded(Some(RecallDegradation::GraphWalk)),
            degraded(Some(RecallDegradation::SemanticApproximate)),
            degraded(Some(RecallDegradation::SemanticApproximate)),
            degraded(Some(RecallDegradation::SemanticPartial)),
            degraded(Some(RecallDegradation::SemanticUnavailable)),
        ]);
        assert_eq!(counts.total, 5);
        assert_eq!(
            counts.reasons_label(),
            "semantic_unavailable 1, semantic_partial 1, semantic_approximate 2, graph_walk 1"
        );
    }
}
