//! Preflight ingest-duration estimate, from the derivation rates measured on
//! the engine the benchmark figures came from.

/// Observed aggregate derivation ceiling, in memories per minute, on the
/// engine used for the benchmark estimate. This came from the measured
/// full-run ceiling of approximately 33 memories/minute, so it is an
/// estimate rather than a server guarantee.
pub const MEASURED_INGEST_THROUGHPUT_MEMORIES_PER_MINUTE: f64 = 33.0;

/// Observed per-conversation derivation rate, in memories per minute, when a
/// conversation is running alone. This came from the approximately 3.3
/// memories/minute sequential tail observed in the four-hour LoCoMo run.
pub const MEASURED_SEQUENTIAL_INGEST_RATE_MEMORIES_PER_MINUTE: f64 = 3.3;

/// Estimate ingest time while accounting for the final conversations that
/// remain after the concurrency slots have filled. The selected conversations
/// are treated as equal-sized because only their aggregate turn count is
/// available to the preflight; a missing or empty workload has no estimate.
#[must_use]
pub fn estimate_ingest_minutes(
    memories: usize,
    conversations: usize,
    concurrency: usize,
) -> Option<f64> {
    if memories == 0 || conversations == 0 || concurrency == 0 {
        return None;
    }

    let average_memories = memories as f64 / conversations as f64;
    let mut remaining = conversations;
    let mut minutes = 0.0;
    while remaining > 0 {
        let active = remaining.min(concurrency);
        let throughput = (active as f64 * MEASURED_SEQUENTIAL_INGEST_RATE_MEMORIES_PER_MINUTE)
            .min(MEASURED_INGEST_THROUGHPUT_MEMORIES_PER_MINUTE);
        minutes += average_memories * active as f64 / throughput;
        remaining -= active;
    }
    Some(minutes)
}

#[cfg(test)]
mod tests {

    #[test]
    fn ingest_estimate_models_the_concurrency_tail() {
        let with_tail = super::estimate_ingest_minutes(1_000, 10, 8)
            .expect("non-empty workload has an estimate");
        let without_tail = super::estimate_ingest_minutes(1_000, 10, 10)
            .expect("non-empty workload has an estimate");
        assert!(with_tail > without_tail);
    }

    #[test]
    fn ingest_estimate_is_unavailable_without_turns_or_conversations() {
        assert_eq!(super::estimate_ingest_minutes(0, 10, 8), None);
        assert_eq!(super::estimate_ingest_minutes(100, 0, 8), None);
    }
}
