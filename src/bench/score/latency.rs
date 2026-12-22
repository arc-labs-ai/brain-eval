//! Latency aggregation — `LatencyStats` and the p50/p95/mean
//! computer that produces it from per-write and per-question samples.
//!
//! A write is timed twice, both from the moment its ENCODE was issued: to
//! its acknowledgement, and to the moment its settlement was observed. A
//! question is timed by its recall.

use serde::{Deserialize, Serialize};

use crate::bench::core::outcome::QuestionResult;
use crate::bench::score::metrics::ConversationWriteCounts;

/// Latency percentiles in milliseconds. A `None` figure means nothing was
/// timed, never a measured zero.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LatencyStats {
    /// Writes timed to their acknowledgement.
    pub write_ack_count: usize,
    /// Per-write ENCODE → acknowledgement p50.
    pub write_ack_p50_ms: Option<u64>,
    /// Per-write ENCODE → acknowledgement p95.
    pub write_ack_p95_ms: Option<u64>,
    /// Per-write ENCODE → acknowledgement mean.
    pub write_ack_mean_ms: Option<u64>,
    /// Writes timed to their observed settlement; deduplicated, failed and
    /// unobserved writes are not.
    pub write_settle_count: usize,
    /// Per-write ENCODE → observed settlement p50.
    pub write_settle_p50_ms: Option<u64>,
    /// Per-write ENCODE → observed settlement p95.
    pub write_settle_p95_ms: Option<u64>,
    /// Per-write ENCODE → observed settlement mean.
    pub write_settle_mean_ms: Option<u64>,
    /// Read-pipeline p50; `None` means no question was timed.
    pub read_p50_ms: Option<u64>,
    /// Read-pipeline p95; unavailable when no question was timed.
    pub read_p95_ms: Option<u64>,
    /// Read-pipeline mean; unavailable when no question was timed.
    pub read_mean_ms: Option<u64>,
}

/// Nearest-rank p50 and p95 and the mean of one population.
struct Spread {
    p50: Option<u64>,
    p95: Option<u64>,
    mean: Option<u64>,
}

impl Spread {
    fn of(mut samples: Vec<u64>) -> Self {
        let n = samples.len();
        if n == 0 {
            return Self {
                p50: None,
                p95: None,
                mean: None,
            };
        }
        samples.sort_unstable();
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let p95 = (((n as f64) * 0.95) as usize).min(n - 1);
        let total: u128 = samples.iter().map(|&sample| u128::from(sample)).sum();
        Self {
            p50: samples.get(n / 2).copied(),
            p95: samples.get(p95).copied(),
            mean: u64::try_from(total / n as u128).ok(),
        }
    }
}

/// Compute the LatencyStats over a full run.
#[must_use]
pub fn compute_latency_stats(
    results: &[QuestionResult],
    conversation_writes: &[ConversationWriteCounts],
) -> LatencyStats {
    let ack: Vec<u64> = conversation_writes
        .iter()
        .flat_map(|write| write.ack_ms.iter().copied())
        .collect();
    let settle: Vec<u64> = conversation_writes
        .iter()
        .flat_map(|write| write.settle_ms.iter().copied())
        .collect();
    let (write_ack_count, write_settle_count) = (ack.len(), settle.len());
    let ack = Spread::of(ack);
    let settle = Spread::of(settle);
    let read = Spread::of(results.iter().map(|r| r.read_latency_ms).collect());
    LatencyStats {
        write_ack_count,
        write_ack_p50_ms: ack.p50,
        write_ack_p95_ms: ack.p95,
        write_ack_mean_ms: ack.mean,
        write_settle_count,
        write_settle_p50_ms: settle.p50,
        write_settle_p95_ms: settle.p95,
        write_settle_mean_ms: settle.mean,
        read_p50_ms: read.p50,
        read_p95_ms: read.p95,
        read_mean_ms: read.mean,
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
            evidence_ranks: None,
        }
    }

    /// The write figures are per write, never the conversation's whole
    /// ingest wall time: a conversation of three writes contributes three
    /// ack samples and as many settle samples as were observed settled.
    #[test]
    fn write_latency_is_one_observation_per_write_for_ack_and_settle_separately() {
        let results = (0..199).map(|_| question(90_772)).collect::<Vec<_>>();
        let writes = [
            ConversationWriteCounts {
                ack_ms: vec![12, 15, 40],
                settle_ms: vec![2_000, 21_000],
                ..ConversationWriteCounts::default()
            },
            ConversationWriteCounts {
                ack_ms: vec![9],
                settle_ms: vec![1_500],
                ..ConversationWriteCounts::default()
            },
        ];

        let stats = compute_latency_stats(&results, &writes);

        assert_eq!(stats.write_ack_count, 4);
        assert_eq!(stats.write_ack_p50_ms, Some(15));
        assert_eq!(stats.write_ack_p95_ms, Some(40));
        assert_eq!(stats.write_ack_mean_ms, Some(19));
        assert_eq!(stats.write_settle_count, 3);
        assert_eq!(stats.write_settle_p50_ms, Some(2_000));
        assert_eq!(stats.write_settle_p95_ms, Some(21_000));
        assert_eq!(stats.write_settle_mean_ms, Some(8_166));
    }

    #[test]
    fn empty_populations_are_unavailable_not_zero() {
        let stats = compute_latency_stats(&[], &[]);
        assert!(stats.write_ack_p50_ms.is_none());
        assert!(stats.write_settle_p50_ms.is_none());
        assert!(stats.read_p50_ms.is_none());
        assert!(stats.write_ack_mean_ms.is_none());
        assert_eq!((stats.write_ack_count, stats.write_settle_count), (0, 0));
        assert!(stats.read_mean_ms.is_none());
    }
}
