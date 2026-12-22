//! Encode-side write quality — the per-conversation counters and the run
//! summary built from them.
//!
//! The counters are recorded once per ingested conversation, never per
//! question: the per-question copies are amortised and summing them
//! multiplies the write side by the question count.

use serde::{Deserialize, Serialize};

/// Encode-side quality summary.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WriteQualityMetrics {
    /// Total ENCODE attempts across all ingested conversations.
    pub total_attempted: u64,
    /// Total ENCODEs that produced a fresh memory across all conversations.
    pub total_stored: u64,
    /// Total ENCODEs that hit the fingerprint dedupe path across all conversations.
    pub total_deduplicated: u64,
    /// Total ENCODEs re-sent after Brain refused them as overloaded.
    pub total_overloaded_retries: u64,
    /// `total_stored / total_attempted`.
    pub store_rate: Option<f64>,
    /// `total_deduplicated / total_attempted`.
    pub dedup_rate: Option<f64>,
}

/// Write counters recorded once for each ingested conversation.
#[derive(Debug, Clone, Default)]
pub struct ConversationWriteCounts {
    /// Each acknowledged write's ENCODE → acknowledgement time, in milliseconds.
    pub ack_ms: Vec<u64>,
    /// Each write's ENCODE → observed settlement time, in milliseconds, for
    /// the writes observed settled.
    pub settle_ms: Vec<u64>,
    /// Total ENCODE attempts for the conversation.
    pub attempted: u64,
    /// Total ENCODEs that produced a fresh memory for the conversation.
    pub stored: u64,
    /// Total ENCODEs that hit the fingerprint dedupe path for the conversation.
    pub deduplicated: u64,
    /// ENCODEs re-sent after Brain refused them as overloaded.
    pub overloaded_retries: u64,
}

pub fn compute_write_quality(
    conversation_writes: &[ConversationWriteCounts],
) -> WriteQualityMetrics {
    let total_attempted: u64 = conversation_writes.iter().map(|w| w.attempted).sum();
    let total_stored: u64 = conversation_writes.iter().map(|w| w.stored).sum();
    let total_deduplicated: u64 = conversation_writes.iter().map(|w| w.deduplicated).sum();
    let total_overloaded_retries: u64 = conversation_writes
        .iter()
        .map(|w| w.overloaded_retries)
        .sum();
    #[allow(clippy::cast_precision_loss)]
    let (store_rate, dedup_rate) = if total_attempted > 0 {
        (
            Some(total_stored as f64 / total_attempted as f64),
            Some(total_deduplicated as f64 / total_attempted as f64),
        )
    } else {
        (None, None)
    };
    WriteQualityMetrics {
        total_attempted,
        total_stored,
        total_deduplicated,
        total_overloaded_retries,
        store_rate,
        dedup_rate,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::core::outcome::{AnswerKind, QuestionResult, Verdict};
    use crate::bench::score::metrics::{compute_full_metrics, tests::qr};

    /// Write counters come from the per-conversation records, never from the
    /// per-question copies beside them.
    ///
    /// `QuestionResult::write_attempted` is AMORTISED: every question sharing a
    /// conversation reports that whole conversation's encode count. Summing it
    /// multiplies the write side by the number of questions, and that is not
    /// hypothetical — a shipped LoCoMo report claimed 83381 ENCODE attempts for
    /// one 419-turn conversation, which is 199 × 419, while its own
    /// `write.conversations` list held the single correct row. The shape below
    /// is that exact run, so a regression to summing the question records
    /// reproduces 83381 instead of merely reading zero.
    #[test]
    fn write_quality_counts_each_conversation_once() {
        let results: Vec<QuestionResult> = (0..199)
            .map(|_| {
                let mut r = qr(AnswerKind::Single, Verdict::NotJudged, "");
                r.write_attempted = 419;
                r.write_stored = 419;
                r
            })
            .collect();
        let conversation_writes = [ConversationWriteCounts {
            attempted: 419,
            stored: 419,
            ..ConversationWriteCounts::default()
        }];

        let metrics = compute_full_metrics(&results, &conversation_writes);

        assert_eq!(
            metrics.write_quality.total_attempted, 419,
            "one conversation attempted 419 encodes; 83381 would be 199 questions \
             each re-counting it"
        );
        assert_eq!(metrics.write_quality.total_stored, 419);
        assert_eq!(metrics.write_quality.total_deduplicated, 0);
        assert!((metrics.write_quality.store_rate.expect("attempts") - 1.0).abs() < f64::EPSILON);
        assert!(metrics.write_quality.dedup_rate.expect("attempts").abs() < f64::EPSILON);
    }
}
