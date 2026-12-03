//! Shared LLM HTTP client for the `live-llm` eval paths (answer synthesis
//! and the answer judge).
//!
//! The evaluator reads `BRAIN__LLM__API_KEY` for its judge and synthesizer.
//! The Docker harness registers the same key as the namespace LLM credential
//! over a loopback relay, keeping it out of container environment and arguments.
//! The provider (Anthropic / OpenAI) is derived from the model id. The model
//! is overridable via a caller-named env var (so the synthesizer and judge
//! can use different models), falling back to `BRAIN__LLM__MODEL` then a
//! built-in default. Compiled unconditionally: the runner and the server
//! lifecycle resolve the configured model and its provider whether or not
//! the `live-llm` feature is on.
//!
//! [`crate::llm::LlmClient::complete`] retries transient failures (5xx / 429 / network)
//! and fails fast on 4xx (bad key, no credit, unknown model), returning the
//! error message so the caller can fall back to its non-LLM path and
//! surface the reason.

mod anthropic;
mod openai;
mod provider;
mod usage;

pub use provider::{configured_model, provider_for_model};

use crate::client::ProviderDialect;
pub use usage::{TokenUsage, UsageTally};

use std::time::Duration;
use usage::AttemptCost;
use usage::{cost_of, record_attempt};

const MAX_RETRIES: u32 = 3;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
/// A completion: the model's reply plus what producing it cost.
#[derive(Debug)]
pub struct CompletionOutput {
    /// The reply text — the forced tool's arguments when a schema was given,
    /// otherwise the concatenated text blocks.
    pub text: String,
    /// Token spend across every attempt this completion took.
    pub usage: UsageTally,
}

/// A configured provider client.
pub struct LlmClient {
    client: reqwest::Client,
    provider: ProviderDialect,
    api_key: String,
    model: String,
}

/// A single API call's failure, with whether retrying could help.
#[derive(Debug)]
struct CallError {
    message: String,
    retryable: bool,
    /// What the failed attempt cost. A 200 whose body we cannot read was
    /// still generated and still billed, so dropping its usage would
    /// under-report precisely the attempt we are complaining about.
    cost: AttemptCost,
}

impl LlmClient {
    /// Build from the single shared credential `BRAIN__LLM__API_KEY`, or
    /// `None` if it is unset. The model resolves from `model_override_env`
    /// (e.g. `BRAIN_EVAL_JUDGE_MODEL`) first, then the shared
    /// `BRAIN__LLM__MODEL`, then the private `DEFAULT_MODEL`; the provider is derived
    /// from the resolved model id.
    #[must_use]
    pub fn from_env(model_override_env: &str) -> Option<Self> {
        let api_key = nonempty_env("BRAIN__LLM__API_KEY")?;
        let model = std::env::var(model_override_env)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(configured_model);
        let provider = provider_for_model(&model);

        let client = reqwest::Client::builder()
            .timeout(REQUEST_TIMEOUT)
            .build()
            .ok()?;

        Some(Self {
            client,
            provider,
            api_key,
            model,
        })
    }

    /// `<provider>:<model>` identity for report headers.
    #[must_use]
    pub fn describe(&self) -> String {
        format!("{}:{}", self.provider.kind(), self.model)
    }

    /// Send `prompt`, returning the model's text reply and what it cost.
    /// Retries transient failures; fails fast on 4xx. `Err` carries a
    /// human-readable reason.
    pub async fn complete(
        &self,
        prompt: &str,
        max_tokens: u32,
    ) -> Result<CompletionOutput, String> {
        self.complete_inner(prompt, max_tokens, None).await
    }

    /// Like [`Self::complete`], but constrains the reply to a JSON object.
    ///
    /// `schema` is the JSON Schema the answer must satisfy, and it must
    /// list its `required` fields. On Anthropic it becomes a forced tool
    /// call, where the schema is the ONLY thing making a field mandatory —
    /// a permissive `{"type": "object"}` lets the model return
    /// `{"reasoning": …}` with no verdict at all, which deserialises to
    /// nothing and silently drops the grade to the heuristic judge.
    ///
    /// OpenAI keeps `response_format: json_object` rather than taking the
    /// schema: that path is long-standing and known-good, and the field
    /// order the judge prompt depends on is already honoured there.
    pub async fn complete_json(
        &self,
        prompt: &str,
        max_tokens: u32,
        schema: serde_json::Value,
    ) -> Result<CompletionOutput, String> {
        self.complete_inner(prompt, max_tokens, Some(schema)).await
    }

    async fn complete_inner(
        &self,
        prompt: &str,
        max_tokens: u32,
        json_mode: Option<serde_json::Value>,
    ) -> Result<CompletionOutput, String> {
        with_retries(|| self.call(prompt, max_tokens, json_mode.as_ref())).await
    }

    async fn call(
        &self,
        prompt: &str,
        max_tokens: u32,
        json_mode: Option<&serde_json::Value>,
    ) -> Result<(String, AttemptCost), CallError> {
        match self.provider {
            ProviderDialect::Anthropic => {
                anthropic::call_anthropic(self, prompt, max_tokens, json_mode).await
            }
            ProviderDialect::OpenAi => {
                openai::call_openai(self, prompt, max_tokens, json_mode.is_some()).await
            }
        }
    }
}

/// Run `attempt` up to [`MAX_RETRIES`] times, accumulating what every attempt
/// cost into the completion's tally.
///
/// Factored out of the HTTP call so the retry-and-accounting rule — the part
/// that decides whether a run's reported cost is the bill or a floor — is
/// testable without a provider.
async fn with_retries<F, Fut>(mut attempt: F) -> Result<CompletionOutput, String>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<(String, AttemptCost), CallError>>,
{
    let mut usage = UsageTally::default();
    let mut last_err = String::from("no attempt made");
    for n in 0..MAX_RETRIES {
        if n > 0 {
            // 0.5s, 1s, 2s backoff.
            tokio::time::sleep(Duration::from_millis(500u64 << (n - 1))).await;
        }
        match attempt().await {
            Ok((text, cost)) => {
                record_attempt(&mut usage, cost);
                return Ok(CompletionOutput { text, usage });
            }
            Err(e) => {
                record_attempt(&mut usage, e.cost);
                let retryable = e.retryable;
                last_err = e.message;
                if !retryable {
                    break;
                }
            }
        }
    }
    Err(last_err)
}
fn nonempty_env(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.trim().is_empty())
}
/// Network/transport error — worth a retry. Cost is `Unknown`, not zero: a
/// timeout is the one failure that can still bill, because the provider may
/// have generated the whole reply before we gave up on reading it.
fn net_err(e: reqwest::Error) -> CallError {
    CallError {
        message: e.to_string(),
        retryable: true,
        cost: AttemptCost::Unknown,
    }
}

/// HTTP error response. 5xx / 429 are transient; 4xx (bad key, no credit,
/// unknown model) are not. Neither generated anything, so neither was billed —
/// and that matters: counting a retried 429 as unknown spend would make a
/// rate-limited run report its cost as unmeasured.
fn http_err(provider: &str, status: reqwest::StatusCode, body: &str) -> CallError {
    CallError {
        message: format!("{provider} {status}: {}", truncate(body, 300)),
        retryable: status.is_server_error() || status.as_u16() == 429,
        cost: AttemptCost::NotBilled,
    }
}

/// Malformed success body — a retry won't change it. The reply was still
/// generated and billed, so `usage` is salvaged from the body when it is
/// readable.
fn parse_err(e: serde_json::Error, usage: Option<TokenUsage>) -> CallError {
    CallError {
        message: e.to_string(),
        retryable: false,
        cost: cost_of(usage),
    }
}

/// Truncate to at most `max` bytes with an ellipsis (for error/log
/// messages). Cuts on a UTF-8 char boundary so a multibyte sequence is
/// never split — this runs on error/fallback paths (API error bodies,
/// unparseable model replies) where the input is untrusted, so slicing
/// `&s[..max]` directly would panic exactly when something is already wrong.
#[must_use]
pub fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let end = (0..=max)
        .rev()
        .find(|&i| s.is_char_boundary(i))
        .unwrap_or(0);
    format!("{}…", &s[..end])
}

#[cfg(test)]
mod tests {
    use super::usage::{AttemptCost, TokenUsage};
    use super::{truncate, with_retries, CallError};

    fn retryable(cost: AttemptCost) -> CallError {
        CallError {
            message: "transient".to_owned(),
            retryable: true,
            cost,
        }
    }
    #[test]
    fn describe_uses_the_namespace_provider_dialect() {
        for (model, expected) in [
            ("ClAuDe-sonnet", "anthropic:ClAuDe-sonnet"),
            ("gpt-4o-mini", "openai:gpt-4o-mini"),
        ] {
            let client = super::LlmClient {
                client: reqwest::Client::new(),
                provider: super::provider_for_model(model),
                api_key: String::new(),
                model: model.to_owned(),
            };
            assert_eq!(client.describe(), expected);
        }
    }

    #[test]
    fn truncate_short_string_is_unchanged() {
        assert_eq!(truncate("hi", 300), "hi");
    }

    #[test]
    fn truncate_never_splits_a_multibyte_codepoint() {
        // "€" is 3 bytes; a byte-cut at max=1 or 2 lands mid-codepoint and
        // would panic on `&s[..max]`. The boundary-safe cut must not.
        let s = "€€€€€"; // 15 bytes, 5 chars
        for max in 0..=15 {
            let out = truncate(s, max); // must not panic for any cut point
            assert!(s.starts_with(out.trim_end_matches('…')));
        }
    }
    #[tokio::test(start_paused = true)]
    async fn a_retry_bills_every_attempt_that_generated() {
        let attempts = std::cell::Cell::new(0_u32);
        let out = with_retries(|| {
            let n = attempts.get();
            attempts.set(n + 1);
            async move {
                if n == 0 {
                    // Generated, billed, then lost — the case where reporting
                    // only the last attempt under-reports.
                    Err(retryable(AttemptCost::Reported(TokenUsage {
                        input_tokens: 100,
                        output_tokens: 20,
                    })))
                } else {
                    Ok((
                        "ok".to_owned(),
                        AttemptCost::Reported(TokenUsage {
                            input_tokens: 100,
                            output_tokens: 5,
                        }),
                    ))
                }
            }
        })
        .await
        .expect("second attempt succeeds");
        assert_eq!(attempts.get(), 2);
        assert_eq!(out.text, "ok");
        assert_eq!(out.usage.total(), Some(225));
    }
    #[tokio::test(start_paused = true)]
    async fn a_free_retry_leaves_the_measurement_intact() {
        // A retried 429 generated nothing, so the completion's cost is still
        // exactly what the successful attempt reported.
        let attempts = std::cell::Cell::new(0_u32);
        let out = with_retries(|| {
            let n = attempts.get();
            attempts.set(n + 1);
            async move {
                if n == 0 {
                    Err(retryable(AttemptCost::NotBilled))
                } else {
                    Ok((
                        "ok".to_owned(),
                        AttemptCost::Reported(TokenUsage {
                            input_tokens: 10,
                            output_tokens: 1,
                        }),
                    ))
                }
            }
        })
        .await
        .expect("second attempt succeeds");
        assert_eq!(out.usage.total(), Some(11));
    }
    #[tokio::test(start_paused = true)]
    async fn one_unknowable_attempt_makes_the_whole_figure_unavailable() {
        // A timeout may have billed an unknown amount. The remaining sum is a
        // floor, and publishing a floor as the bill is the under-report this
        // accounting exists to prevent.
        let attempts = std::cell::Cell::new(0_u32);
        let out = with_retries(|| {
            let n = attempts.get();
            attempts.set(n + 1);
            async move {
                if n == 0 {
                    Err(retryable(AttemptCost::Unknown))
                } else {
                    Ok((
                        "ok".to_owned(),
                        AttemptCost::Reported(TokenUsage {
                            input_tokens: 10,
                            output_tokens: 1,
                        }),
                    ))
                }
            }
        })
        .await
        .expect("second attempt succeeds");
        assert_eq!(out.usage.total(), None);
    }
}
