//! Execution evidence recorded on the metadata: whether the fixed task set
//! completed, and whether any request broke the response contract.

use serde::{Deserialize, Serialize};

use crate::bench::core::outcome::QuestionResult;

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
    /// False when a task, ingest, or genuinely incomplete derivation blocks publication.
    pub meets_publication_bar: bool,
}

/// Check the response contract without truncating the returned rank list.
#[must_use]
pub fn top_k_violation(returned: usize, top_k: u32) -> bool {
    returned > top_k as usize
}

/// Derive task completeness from the expected ids and recorded results.
#[must_use]
pub fn task_completeness(expected: &[String], results: &[QuestionResult]) -> TaskCompleteness {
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
    TaskCompleteness {
        failed,
        missing,
        duplicated,
        ingest_failed_conversations: 0,
        incomplete_derivation: 0,
        incomplete_derivation_failed: 0,
        incomplete_derivation_timed_out: 0,
        incomplete_derivation_unobserved: 0,
        ingest_failure_cause: None,
        meets_publication_bar: failed == 0
            && missing == 0
            && duplicated == 0
            && results.len() == expected.len(),
    }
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
