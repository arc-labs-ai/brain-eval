//! Execution evidence recorded on the metadata: whether the fixed task set
//! completed, and whether any request broke the response contract.

use serde::{Deserialize, Serialize};

use crate::bench::core::outcome::QuestionResult;

use super::repetition::RepetitionEvidence;

/// Evidence for request contract validation.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ContractEvidence {
    /// Requests returning more memories than the configured top-k.
    pub top_k_violations: usize,
    /// All contract errors, including top-k violations.
    pub total_errors: usize,
}

/// Whether the run completed the fixed task set.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TaskCompleteness {
    /// Tasks that failed during ingest or retrieval.
    pub failed: usize,
    /// Expected tasks with no result record.
    pub missing: usize,
    /// Tasks represented more than once.
    pub duplicated: usize,
    /// Conversations whose ENCODE phase failed before any read could be judged.
    #[serde(default)]
    pub ingest_failed_conversations: usize,
    /// Fresh memories whose HyPE derivation did not complete successfully.
    /// This is incomplete benchmark derivation, not a task execution failure.
    #[serde(default)]
    pub incomplete_derivation: usize,
    /// Fresh memories with an explicitly failed HyPE derivation.
    #[serde(default)]
    pub incomplete_derivation_failed: usize,
    /// Fresh memories whose HyPE derivation timed out after remaining live.
    #[serde(default)]
    pub incomplete_derivation_timed_out: usize,
    /// Fresh memories whose HyPE completion was never observed.
    #[serde(default)]
    pub incomplete_derivation_unobserved: usize,
    /// First ingest failure detail, when one was recorded.
    #[serde(default)]
    pub ingest_failure_cause: Option<String>,
    /// Whole-series evidence when these counters describe its first point estimate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    repetition_evidence: Option<RepetitionEvidence>,
    /// False when any contributing run or its measured stability blocks publication.
    pub meets_publication_bar: bool,
}

/// Check the response contract without truncating the returned rank list.
#[must_use]
pub fn top_k_violation(returned: usize, top_k: u32) -> bool {
    returned > top_k as usize
}

/// Observed conversation ingest failures and their first recorded cause.
#[derive(Debug, Default)]
pub struct IngestObservations {
    failed_conversations: usize,
    first_failure: Option<String>,
}

impl IngestObservations {
    /// Retain observed counts and optional cause without copying the cause.
    #[must_use]
    pub fn new(failed_conversations: usize, first_failure: Option<String>) -> Self {
        Self {
            failed_conversations,
            first_failure,
        }
    }

    fn into_parts(self) -> (usize, Option<String>) {
        (self.failed_conversations, self.first_failure)
    }
}

/// Mutually classified incomplete derivations observed for fresh memories.
#[derive(Debug, Default)]
pub struct DerivationObservations {
    failed: usize,
    timed_out: usize,
    unobserved: usize,
}

impl DerivationObservations {
    /// Record existing failure, timeout and missing-observation classifications.
    #[must_use]
    pub fn new(failed: usize, timed_out: usize, unobserved: usize) -> Self {
        Self {
            failed,
            timed_out,
            unobserved,
        }
    }

    fn into_parts(self) -> (usize, usize, usize) {
        (self.failed, self.timed_out, self.unobserved)
    }
}

impl ContractEvidence {
    /// Derive the existing returned-top-k contract counts from recorded answers.
    #[must_use]
    pub fn from_results(results: &[QuestionResult], top_k: u32) -> Self {
        let violations = results
            .iter()
            .filter(|result| top_k_violation(result.memories_retrieved, top_k))
            .count();
        Self {
            top_k_violations: violations,
            total_errors: violations,
        }
    }
}

impl TaskCompleteness {
    /// All contributing runs, while the ordinary counters retain the first estimate.
    pub const fn repetition_evidence(&self) -> Option<&RepetitionEvidence> {
        self.repetition_evidence.as_ref()
    }

    /// Derive task, ingest and derivation evidence with one publication decision.
    #[must_use]
    pub fn from_observations(
        expected: &[String],
        results: &[QuestionResult],
        ingest: IngestObservations,
        derivation: DerivationObservations,
    ) -> Self {
        let (ingest_failed_conversations, ingest_failure_cause) = ingest.into_parts();
        let (
            incomplete_derivation_failed,
            incomplete_derivation_timed_out,
            incomplete_derivation_unobserved,
        ) = derivation.into_parts();
        // Live timeouts are recorded separately, not counted as incomplete.
        let incomplete_derivation = incomplete_derivation_failed + incomplete_derivation_unobserved;
        let mut seen = std::collections::BTreeMap::<&str, usize>::new();
        let mut failed = 0;
        for result in results {
            *seen.entry(result.question_id.as_str()).or_insert(0) += 1;
            if result.ingestion_failed || result.retrieval_failed {
                failed += 1;
            }
        }
        let missing = expected
            .iter()
            .filter(|id| !seen.contains_key(id.as_str()))
            .count();
        let duplicated = seen.values().filter(|count| **count > 1).count();
        Self {
            failed,
            missing,
            duplicated,
            ingest_failed_conversations,
            incomplete_derivation,
            incomplete_derivation_failed,
            incomplete_derivation_timed_out,
            incomplete_derivation_unobserved,
            ingest_failure_cause,
            repetition_evidence: None,
            meets_publication_bar: failed == 0
                && missing == 0
                && duplicated == 0
                && results.len() == expected.len()
                && ingest_failed_conversations == 0
                && incomplete_derivation == 0,
        }
    }
}

/// Finalize one validated raw task value with its own series observations.
pub fn finalize_repetitions(
    mut task: TaskCompleteness,
    evidence: RepetitionEvidence,
) -> TaskCompleteness {
    task.meets_publication_bar = evidence.permits_publication();
    task.repetition_evidence = Some(evidence);
    task
}

/// Derive task completeness without additional ingest or derivation observations.
#[must_use]
pub fn task_completeness(expected: &[String], results: &[QuestionResult]) -> TaskCompleteness {
    TaskCompleteness::from_observations(
        expected,
        results,
        IngestObservations::default(),
        DerivationObservations::default(),
    )
}

#[cfg(test)]
mod comparability_evidence_tests {
    use super::{task_completeness, top_k_violation};
    use crate::bench::core::instance::QuestionType;
    use crate::bench::core::outcome::{AnswerKind, QuestionResult, Verdict};

    fn result(id: &str, failed: bool) -> QuestionResult {
        QuestionResult {
            question_id: id.to_owned(),
            dataset_category: None,
            question_type: QuestionType::SingleHop,
            question: String::new(),
            ground_truth: String::new(),
            system_answer: String::new(),
            answer_kind: AnswerKind::None,
            verdict: Verdict::NotJudged,
            score: 0.0,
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
            ingestion_failed: failed,
            retrieval_failed: false,
            write_attempted: 0,
            write_stored: 0,
            write_deduplicated: 0,
        }
    }

    #[test]
    fn oversized_returned_set_is_a_contract_error() {
        assert!(top_k_violation(101, 100));
    }

    #[test]
    fn failed_task_removes_publication_bar() {
        let evidence = task_completeness(&["q1".into()], &[result("q1", true)]);
        assert_eq!(evidence.failed, 1);
        assert!(!evidence.meets_publication_bar);
    }
}

#[cfg(test)]
mod publication_observation_tests {
    use super::{DerivationObservations, IngestObservations, TaskCompleteness};

    #[test]
    fn publication_observations_require_successful_ingest_and_derivation() {
        let clean = TaskCompleteness::from_observations(
            &[],
            &[],
            IngestObservations::default(),
            DerivationObservations::default(),
        );
        assert!(clean.meets_publication_bar);
        let failed = TaskCompleteness::from_observations(
            &[],
            &[],
            IngestObservations::new(1, Some("recorded ingest failure".to_owned())),
            DerivationObservations::default(),
        );
        assert!(!failed.meets_publication_bar);
        assert_eq!(failed.ingest_failed_conversations, 1);
        assert_eq!(
            failed.ingest_failure_cause.as_deref(),
            Some("recorded ingest failure")
        );
        for counts in [(1, 0, 0), (0, 0, 1)] {
            let result = TaskCompleteness::from_observations(
                &[],
                &[],
                IngestObservations::default(),
                DerivationObservations::new(counts.0, counts.1, counts.2),
            );
            assert!(!result.meets_publication_bar);
            assert_eq!(result.incomplete_derivation, 1);
            assert_eq!(
                (
                    result.incomplete_derivation_failed,
                    result.incomplete_derivation_timed_out,
                    result.incomplete_derivation_unobserved
                ),
                counts
            );
            assert!(result.ingest_failure_cause.is_none());
        }
    }
    #[test]
    fn publication_observations_do_not_count_live_timeouts_as_incomplete() {
        let timeout = TaskCompleteness::from_observations(
            &[],
            &[],
            IngestObservations::default(),
            DerivationObservations::new(0, 1, 0),
        );
        assert!(timeout.meets_publication_bar);
        assert_eq!(timeout.incomplete_derivation, 0);
        assert_eq!(timeout.incomplete_derivation_timed_out, 1);
        let mixed = TaskCompleteness::from_observations(
            &[],
            &[],
            IngestObservations::default(),
            DerivationObservations::new(1, 1, 1),
        );
        assert!(!mixed.meets_publication_bar);
        assert_eq!(mixed.incomplete_derivation, 2);
        assert_eq!(mixed.incomplete_derivation_timed_out, 1);
    }
}

#[cfg(test)]
mod repetition_evidence_tests {
    use super::super::repetition::test_report;
    use super::*;
    use crate::bench::{config::RepeatScope, report::build_stability_report};

    #[test]
    fn series_failure_changes_global_flag_without_rewriting_first_counters() {
        let first = test_report();
        let failed = test_report()
            .with_task_completeness(TaskCompleteness::from_observations(
                &[],
                &[],
                IngestObservations::new(1, Some("later ingest".to_owned())),
                DerivationObservations::default(),
            ))
            .expect("raw fixture assembly");
        let summary = build_stability_report(
            &first,
            std::slice::from_ref(&failed),
            0.0,
            RepeatScope::Full,
        );
        let evidence =
            super::super::repetition::observe(&first, &[failed], &summary, RepeatScope::Full);
        let task = super::finalize_repetitions(first.meta.task_completeness, evidence);
        assert!(!task.meets_publication_bar);
        assert_eq!(task.ingest_failed_conversations, 0);
        assert_eq!(task.ingest_failure_cause, None);
        assert!(task
            .repetition_evidence()
            .unwrap()
            .refusal()
            .unwrap()
            .contains("run 2: 1 conversation(s) failed ingest: later ingest"));
    }
}
