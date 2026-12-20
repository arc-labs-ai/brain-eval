//! The answer model's token budget a run is held to.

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
