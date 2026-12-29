//! Every completion also returns what it cost (`CompletionOutput::usage`).
//! The harness spends real tokens grading and synthesizing, and that spend is
//! invisible to the server-side figures the eval reports, so it has to come
//! from the provider's own `usage` block or not at all.

/// Provider-reported token usage for ONE API call.
///
/// Only the two quantities both providers report are kept: Anthropic's
/// `usage.input_tokens` / `usage.output_tokens` and OpenAI's
/// `usage.prompt_tokens` / `usage.completion_tokens`. OpenAI's `total_tokens`
/// is deliberately not stored — it is the sum of the other two, and a stored
/// sum can drift out of agreement with its parts. Anthropic's cache fields
/// (`cache_creation_input_tokens` / `cache_read_input_tokens`) are not read
/// either: this client never requests prompt caching, so there is nothing for
/// them to account for.
///
/// The four field names are not guessed: they match the provider
/// deserializers Brain itself runs in production,
/// `brain-llm/src/providers/{anthropic,openai}.rs`, which document the wire
/// shape and have been reading these bodies for real.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TokenUsage {
    /// Prompt tokens billed for the request.
    pub input_tokens: u64,
    /// Tokens the model generated.
    pub output_tokens: u64,
}

impl TokenUsage {
    /// Prompt + generated tokens.
    #[must_use]
    pub const fn total(self) -> u64 {
        self.input_tokens.saturating_add(self.output_tokens)
    }

    /// Sum of two calls' usage. Not `impl Add`: this is an accumulation
    /// detail of [`UsageTally`], not arithmetic anyone else should reach for.
    const fn plus(self, other: Self) -> Self {
        Self {
            input_tokens: self.input_tokens.saturating_add(other.input_tokens),
            output_tokens: self.output_tokens.saturating_add(other.output_tokens),
        }
    }
}
/// What one HTTP attempt cost.
///
/// Three states, not an `Option<TokenUsage>`, because "nothing was billed"
/// and "something may have been billed and we cannot tell" are opposite
/// answers that an `Option` would collapse into the same `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttemptCost {
    /// The provider reported the usage.
    Reported(TokenUsage),
    /// Nothing was generated, so nothing was billed — an HTTP error response
    /// (4xx, 5xx, 429). A retry on one of these is free and must not make the
    /// completion read as unmeasured.
    NotBilled,
    /// Possibly billed, amount unknowable: a transport failure or timeout,
    /// where the provider may have generated (and charged for) a reply that
    /// never reached us, or a success body carrying no readable `usage`.
    Unknown,
}

/// Token spend for ONE logical completion, summed over every attempt it took.
///
/// A retried completion bills every attempt that actually generated, so the
/// last attempt's `usage` is an instalment, not the bill — and reporting it as
/// the bill under-reports exactly when cost spikes. Hence the accumulation.
///
/// `unknown_attempts` is the honesty half: while it is nonzero the sum is a
/// FLOOR rather than the bill, so [`Self::total`] withholds a number instead
/// of publishing the floor as one. A provider that stops sending `usage` then
/// reads as unmeasured rather than as free.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UsageTally {
    reported: Option<TokenUsage>,
    unknown_attempts: u32,
}

impl UsageTally {
    /// Fold one attempt's cost in.
    fn push(&mut self, cost: AttemptCost) {
        match cost {
            AttemptCost::Reported(usage) => {
                self.reported = Some(match self.reported {
                    Some(acc) => acc.plus(usage),
                    None => usage,
                });
            }
            AttemptCost::NotBilled => {}
            AttemptCost::Unknown => {
                self.unknown_attempts = self.unknown_attempts.saturating_add(1);
            }
        }
    }

    /// Tokens this completion billed, or `None` when the number would be a
    /// floor rather than the bill — no attempt reported usage, or at least one
    /// attempt's cost is unknowable. Callers must treat `None` as unmeasured,
    /// never as zero.
    #[must_use]
    pub fn total(&self) -> Option<u64> {
        match self.reported {
            Some(usage) if self.unknown_attempts == 0 => Some(usage.total()),
            _ => None,
        }
    }
}
/// Fold one HTTP attempt into the tally through its private owner method.
/// Available only through the private usage adapter module.
pub fn record_attempt(tally: &mut UsageTally, cost: AttemptCost) {
    tally.push(cost);
}

/// An attempt that succeeded but reported no readable usage is `Unknown`, not
/// zero: the provider generated a reply and billed for it either way.
pub fn cost_of(usage: Option<TokenUsage>) -> AttemptCost {
    usage.map_or(AttemptCost::Unknown, AttemptCost::Reported)
}

/// Read `usage` out of a body whose reply shape did not parse — the reply was
/// generated and billed even though we cannot use it.
pub fn salvage(
    body: &str,
    read: fn(&serde_json::Value) -> Option<TokenUsage>,
) -> Option<TokenUsage> {
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    read(value.get("usage")?)
}

#[cfg(test)]
mod tests {
    use super::super::anthropic::parse_anthropic_body;
    use super::super::openai::parse_openai_body;
    use super::{AttemptCost, UsageTally};

    #[test]
    fn a_body_without_usage_is_unmeasured_not_free() {
        // The reply must still parse — losing the cost figure must not lose
        // the graded answer — but the cost must read as unknown, so that a
        // provider which stops sending `usage` cannot report as free.
        for body in [
            r#"{"content":[{"type":"text","text":"Berlin"}]}"#,
            r#"{"content":[{"type":"text","text":"Berlin"}],"usage":{"renamed":1}}"#,
        ] {
            let (text, cost) = parse_anthropic_body(body).expect("parses");
            assert_eq!(text, "Berlin");
            assert_eq!(cost, AttemptCost::Unknown);
        }
        let (text, cost) =
            parse_openai_body(r#"{"choices":[{"message":{"content":"Berlin"}}]}"#).expect("parses");
        assert_eq!(text, "Berlin");
        assert_eq!(cost, AttemptCost::Unknown);

        let mut tally = UsageTally::default();
        tally.push(AttemptCost::Unknown);
        assert_eq!(tally.total(), None);
    }
}
