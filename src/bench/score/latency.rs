//! Latency aggregation — `LatencyStats` and the p50/p95/mean
//! computer that produces it from `QuestionResult` records.

use serde::{Deserialize, Serialize};

use crate::bench::core::outcome::QuestionResult;
use crate::bench::score::metrics::ConversationWriteCounts;

/// Latency percentiles in milliseconds.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LatencyStats {
    /// Write-pipeline p50; `None` means no conversation was timed.
    pub write_p50_ms: Option<u64>,
    /// Write-pipeline p95; unavailable when no conversation was timed.
    pub write_p95_ms: Option<u64>,
    /// Write-pipeline mean; unavailable when no conversation was timed.
    pub write_mean_ms: Option<u64>,
    /// Read-pipeline p50; `None` means no question was timed.
    pub read_p50_ms: Option<u64>,
    /// Read-pipeline p95; unavailable when no question was timed.
    pub read_p95_ms: Option<u64>,
    /// Read-pipeline mean; unavailable when no question was timed.
    pub read_mean_ms: Option<u64>,
}

/// Compute the LatencyStats over a full run.
#[must_use]
pub fn compute_latency_stats(
    results: &[QuestionResult],
    conversation_writes: &[ConversationWriteCounts],
) -> LatencyStats {
    if results.is_empty() && conversation_writes.is_empty() {
        return LatencyStats {
            write_p50_ms: None,
            write_p95_ms: None,
            write_mean_ms: None,
            read_p50_ms: None,
            read_p95_ms: None,
            read_mean_ms: None,
        };
    }
    let write_n = conversation_writes.len();
    let read_n = results.len();
    let mut write_ms: Vec<u64> = conversation_writes.iter().map(|w| w.latency_ms).collect();
    let mut read_ms: Vec<u64> = results.iter().map(|r| r.read_latency_ms).collect();
    write_ms.sort_unstable();
    read_ms.sort_unstable();
    let write_p50 = write_n / 2;
    let read_p50 = read_n / 2;
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let write_p95 = (((write_n as f64) * 0.95) as usize).min(write_n.saturating_sub(1));
    let read_p95 = (((read_n as f64) * 0.95) as usize).min(read_n.saturating_sub(1));
    LatencyStats {
        write_p50_ms: write_ms.get(write_p50).copied(),
        write_p95_ms: write_ms.get(write_p95).copied(),
        write_mean_ms: (write_n > 0).then(|| write_ms.iter().sum::<u64>() / write_n as u64),
        read_p50_ms: read_ms.get(read_p50).copied(),
        read_p95_ms: read_ms.get(read_p95).copied(),
        read_mean_ms: (read_n > 0).then(|| read_ms.iter().sum::<u64>() / read_n as u64),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn question(write_latency_ms: u64) -> QuestionResult {
        QuestionResult {
            question_id: String::new(),
            question_type: crate::domain::QuestionType::SingleHop,
            dataset_category: None,
            question: String::new(),
            ground_truth: String::new(),
            system_answer: String::new(),
            answer_kind: crate::bench::core::outcome::AnswerKind::None,
            verdict: crate::bench::core::outcome::Verdict::NotJudged,
            score: 0.0,
            write_latency_ms,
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
            recall_degraded: None,
        }
    }

    #[test]
    fn write_latency_is_one_observation_per_conversation() {
        let results = (0..199).map(|_| question(99)).collect::<Vec<_>>();
        let writes = [ConversationWriteCounts {
            latency_ms: 8_372_576,
            ..ConversationWriteCounts::default()
        }];

        let stats = compute_latency_stats(&results, &writes);

        assert_eq!(stats.write_p50_ms, Some(8_372_576));
        assert_eq!(stats.write_p95_ms, Some(8_372_576));
        assert_eq!(stats.write_mean_ms, Some(8_372_576));
    }

    #[test]
    fn empty_populations_are_unavailable_not_zero() {
        let stats = compute_latency_stats(&[], &[]);
        assert!(stats.write_p50_ms.is_none());
        assert!(stats.read_p50_ms.is_none());
        assert!(stats.write_mean_ms.is_none());
        assert!(stats.read_mean_ms.is_none());
    }
}
