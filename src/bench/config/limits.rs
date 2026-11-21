//! Defaults a run is held to: the answer model's token budget, and the
//! default repetition, tolerance and concurrency figures.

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
