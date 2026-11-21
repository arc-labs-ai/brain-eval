//! Ceilings and defaults a run is held to: the server's RECALL cap, the
//! answer model's token budget, and the default repetition, tolerance and
//! concurrency figures.

/// Server-side ceiling on RECALL `max_results`, mirroring brain-db's
/// `MAX_RECALL_RESULTS`.
///
/// The server CLAMPS an over-cap `max_results` to this value rather than
/// refusing the request — the refusal (`TopKOutOfRange`) was deleted. A
/// clamp is invisible to the client, so a harness that asked for more than
/// the ceiling would label its metrics with a `k` the server never served
/// and record that `k` in the run report. [`RunConfig::from_env`] clamps
/// here instead, so the configured cap is always the one actually honoured.
///
/// [`RunConfig::from_env`]: super::RunConfig::from_env
pub const MAX_RECALL_RESULTS: u32 = 1000;

/// Answer-model context window used by formal runs.
pub const ANSWER_WINDOW_TOKENS: u32 = 128_000;
/// Tokens reserved for the answer model's own output, so they cannot be spent
/// on retrieved context.
pub const ANSWER_OUTPUT_RESERVED_TOKENS: u32 = 8_192;
/// Headroom kept back so a tokenizer disagreement cannot overflow the window.
pub const ANSWER_SAFETY_RESERVED_TOKENS: u32 = 2_048;
/// Tokens left for retrieved candidates after output and safety reservations.
pub const ANSWER_INPUT_BUDGET_TOKENS: u32 =
    ANSWER_WINDOW_TOKENS - ANSWER_OUTPUT_RESERVED_TOKENS - ANSWER_SAFETY_RESERVED_TOKENS;

/// Clamp a requested RECALL cap to [`MAX_RECALL_RESULTS`], warning when it
/// has to.
///
/// Warn rather than fail: the run is still valid, just at a smaller cap than
/// asked for. Silence would be the bug — the server clamps without saying so,
/// which is precisely what makes an unclamped request a wrong *reported*
/// number rather than an error.
///
/// Crate-visible because the scale recall probe
/// (`crate::blackbox::scale::recall`) applies the same clamp to the `top_k`
/// it labels its metrics with. Two implementations of one ceiling would be
/// free to drift.
pub(crate) fn clamp_top_k(requested: u32) -> u32 {
    if requested > MAX_RECALL_RESULTS {
        tracing::warn!(
            requested,
            ceiling = MAX_RECALL_RESULTS,
            "BRAIN_EVAL_TOP_K exceeds the server's RECALL ceiling; clamping \
             (the server would clamp silently)"
        );
        return MAX_RECALL_RESULTS;
    }
    requested
}

/// Default number of repetitions used by the stability gate.
///
/// Three is enough to SEE the spread and not enough to bound it. Measured on
/// LoCoMo (`reports/conv26-llmjudge{,2,3}`), three read-only repetitions over
/// one persisted corpus scored 0.6281 / 0.6482 / 0.6734 — a 0.045 spread with
/// nothing an operator chose differing between them. A figure built from three
/// observations therefore reports an observed range, not an interval; see
/// [`crate::bench::score::stats::MIN_BAND_REPETITIONS`] for the count an
/// interval needs and why. Three is the default anyway because it is the
/// cheapest count that cannot report a spread of zero by construction.
pub const DEFAULT_REPETITIONS: usize = 3;

/// Default permitted movement between identical repetitions.
///
/// Zero: the gate's question is "did repeating the identical protocol
/// reproduce the identical number", and any non-zero tolerance answers a
/// different, weaker question that the operator has to choose deliberately.
pub const DEFAULT_STABILITY_TOLERANCE: f64 = 0.0;

/// Conversations in flight when nothing is configured.
///
/// Chosen to overlap latency without becoming a load test of the server the
/// eval is supposed to be measuring: a benchmark that saturates the box
/// reports its own queueing delay as Brain's latency. Raise it for a
/// dedicated host; set `1` to go back to strict sequence.
pub const DEFAULT_CONCURRENCY: usize = 8;

/// Clamp a configured concurrency into the usable range.
///
/// `0` is meaningless (no work would ever run) and is treated as "unset" →
/// the default, rather than hanging or silently doing nothing.
#[must_use]
pub fn normalize_concurrency(requested: usize) -> usize {
    if requested == 0 {
        DEFAULT_CONCURRENCY
    } else {
        requested
    }
}

#[cfg(test)]
mod tests {
    use super::{clamp_top_k, MAX_RECALL_RESULTS};

    #[test]
    fn an_over_cap_top_k_is_clamped_to_the_ceiling() {
        // The server clamps instead of refusing (`TopKOutOfRange` was
        // deleted), so an unclamped value would reach the run report as a
        // `k` that was never served.
        assert_eq!(clamp_top_k(MAX_RECALL_RESULTS + 1), MAX_RECALL_RESULTS);
        assert_eq!(clamp_top_k(50_000), MAX_RECALL_RESULTS);
    }

    #[test]
    fn a_within_cap_top_k_is_passed_through_unchanged() {
        assert_eq!(clamp_top_k(0), 0);
        assert_eq!(clamp_top_k(50), 50);
        assert_eq!(clamp_top_k(MAX_RECALL_RESULTS), MAX_RECALL_RESULTS);
    }
}
