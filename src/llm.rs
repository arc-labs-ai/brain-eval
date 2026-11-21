//! Shared LLM HTTP client for the `live-llm` eval paths (answer synthesis
//! and the answer judge).
//!
//! Provider-agnostic and single-credential: the key comes from the one
//! shared `BRAIN__LLM__API_KEY` (the same var Brain itself uses), and the
//! provider (Anthropic / OpenAI) is derived from the model id. The model
//! is overridable via a caller-named env var (so the synthesizer and judge
//! can use different models), falling back to `BRAIN__LLM__MODEL` then a
//! built-in default. Compiled only under the `live-llm` feature (it pulls
//! in `reqwest`).
//!
//! [`crate::llm::LlmClient::complete`] retries transient failures (5xx / 429 / network)
//! and fails fast on 4xx (bad key, no credit, unknown model), returning the
//! error message so the caller can fall back to its non-LLM path and
//! surface the reason.
//!
//! Every completion also returns what it cost (`CompletionOutput::usage`).
//! The harness spends real tokens grading and synthesizing, and that spend is
//! invisible to the server-side figures the eval reports, so it has to come
//! from the provider's own `usage` block or not at all.

use std::time::Duration;

use serde::Deserialize;

/// Tool name used to force structured output on Anthropic.
const JSON_TOOL: &str = "emit_json";

const ANTHROPIC_URL: &str = "https://api.anthropic.com/v1/messages";
const OPENAI_URL: &str = "https://api.openai.com/v1/chat/completions";
/// Default model when neither the caller-specific override nor
/// `BRAIN__LLM__MODEL` is set. Provider is derived from the id.
const DEFAULT_MODEL: &str = "gpt-4o-mini";
const MAX_RETRIES: u32 = 3;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug)]
pub(crate) enum Provider {
    /// Anthropic's provider API.
    Anthropic,
    /// OpenAI's provider API.
    OpenAI,
}

impl Provider {
    /// The provider label expected by Brain's namespace credential protocol.
    pub(crate) fn wire_name(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::OpenAI => "openai",
        }
    }
}

/// Resolve the shared namespace credential model using Brain's normal default.
pub(crate) fn configured_model() -> String {
    nonempty_env("BRAIN__LLM__MODEL").unwrap_or_else(|| DEFAULT_MODEL.to_owned())
}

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
enum AttemptCost {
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
    provider: Provider,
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
        let p = match self.provider {
            Provider::Anthropic => "anthropic",
            Provider::OpenAI => "openai",
        };
        format!("{p}:{}", self.model)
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
            Provider::Anthropic => self.call_anthropic(prompt, max_tokens, json_mode).await,
            Provider::OpenAI => {
                self.call_openai(prompt, max_tokens, json_mode.is_some())
                    .await
            }
        }
    }

    async fn call_anthropic(
        &self,
        prompt: &str,
        max_tokens: u32,
        json_mode: Option<&serde_json::Value>,
    ) -> Result<(String, AttemptCost), CallError> {
        let mut body = serde_json::json!({
            "model": self.model,
            "max_tokens": max_tokens,
            // Deterministic grading/synthesis for reproducible eval numbers.
            "temperature": 0,
            "messages": [{ "role": "user", "content": prompt }],
        });
        if let Some(schema) = json_mode {
            // `json_mode` used to be accepted here and dropped on the floor
            // while `call_openai` honoured it, so the SAME judge prompt was
            // schema-constrained on one provider and free text on the other.
            // Measured consequence on a real run: the model answered in a
            // ```json fence with a long `reasoning` string, the reply hit
            // `max_tokens` mid-string so it carried no closing brace, the
            // brace-span parser found nothing to parse, and the grade
            // silently degraded to the heuristic judge. A run can lose most
            // of its LLM grading that way and still print a number.
            //
            // A forced tool call is Anthropic's structured-output mechanism:
            // the model fills the schema instead of writing prose about it.
            body["tools"] = serde_json::json!([{
                "name": JSON_TOOL,
                "description": "Return the answer as arguments to this tool.",
                // Deliberately permissive: callers here parse the object
                // themselves and each judge wants different keys, so pinning
                // a shape would reject valid replies.
                "input_schema": schema,
            }]);
            body["tool_choice"] = serde_json::json!({ "type": "tool", "name": JSON_TOOL });
        }
        let resp = self
            .client
            .post(ANTHROPIC_URL)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .await
            .map_err(net_err)?;
        let status = resp.status();
        let text = resp.text().await.map_err(net_err)?;
        if !status.is_success() {
            return Err(http_err("anthropic", status, &text));
        }
        parse_anthropic_body(&text)
    }

    async fn call_openai(
        &self,
        prompt: &str,
        max_tokens: u32,
        json_mode: bool,
    ) -> Result<(String, AttemptCost), CallError> {
        let mut body = serde_json::json!({
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "messages": [{ "role": "user", "content": prompt }],
        });
        if json_mode {
            // Constrain the reply to a syntactically valid JSON object so the
            // grader never has to salvage a verdict from prose.
            body["response_format"] = serde_json::json!({ "type": "json_object" });
        }
        let resp = self
            .client
            .post(OPENAI_URL)
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await
            .map_err(net_err)?;
        let status = resp.status();
        let text = resp.text().await.map_err(net_err)?;
        if !status.is_success() {
            return Err(http_err("openai", status, &text));
        }
        parse_openai_body(&text)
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
                usage.push(cost);
                return Ok(CompletionOutput { text, usage });
            }
            Err(e) => {
                usage.push(e.cost);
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

/// Parse an Anthropic `/v1/messages` success body into reply text + cost.
fn parse_anthropic_body(body: &str) -> Result<(String, AttemptCost), CallError> {
    #[derive(Deserialize)]
    struct Resp {
        content: Vec<Block>,
        /// Read as a raw `Value`, not a typed struct, on purpose: a `usage`
        /// block that changes shape must cost us the cost figure only, not
        /// the reply. Typed here, one renamed field would turn every graded
        /// answer into a parse error.
        #[serde(default)]
        usage: Option<serde_json::Value>,
    }
    #[derive(Deserialize)]
    struct Block {
        #[serde(rename = "type", default)]
        kind: String,
        #[serde(default)]
        text: String,
        /// Arguments of a `tool_use` block — present when `json_mode`
        /// forced the tool. Anthropic validated these before sending,
        /// so they are a JSON value, not a string that might not be one.
        #[serde(default)]
        input: Option<serde_json::Value>,
    }
    let parsed: Resp =
        serde_json::from_str(body).map_err(|e| parse_err(e, salvage(body, anthropic_usage)))?;
    let cost = cost_of(parsed.usage.as_ref().and_then(anthropic_usage));
    // Tool arguments win: when the tool was forced, any text block beside
    // it is commentary, and taking that instead is what handed the parser
    // a fence to choke on.
    if let Some(args) = parsed
        .content
        .iter()
        .find(|b| b.kind == "tool_use")
        .and_then(|b| b.input.as_ref())
    {
        return Ok((args.to_string(), cost));
    }
    Ok((parsed.content.into_iter().map(|b| b.text).collect(), cost))
}

/// Parse an OpenAI `/v1/chat/completions` success body into reply text + cost.
fn parse_openai_body(body: &str) -> Result<(String, AttemptCost), CallError> {
    #[derive(Deserialize)]
    struct Resp {
        choices: Vec<Choice>,
        /// Raw `Value` for the same reason as the Anthropic shape above.
        #[serde(default)]
        usage: Option<serde_json::Value>,
    }
    #[derive(Deserialize)]
    struct Choice {
        message: Message,
    }
    #[derive(Deserialize)]
    struct Message {
        #[serde(default)]
        content: String,
    }
    let parsed: Resp =
        serde_json::from_str(body).map_err(|e| parse_err(e, salvage(body, openai_usage)))?;
    let cost = cost_of(parsed.usage.as_ref().and_then(openai_usage));
    Ok((
        parsed
            .choices
            .into_iter()
            .next()
            .map(|c| c.message.content)
            .unwrap_or_default(),
        cost,
    ))
}

/// Anthropic Messages: `usage: {input_tokens, output_tokens, …}`.
fn anthropic_usage(usage: &serde_json::Value) -> Option<TokenUsage> {
    Some(TokenUsage {
        input_tokens: usage.get("input_tokens")?.as_u64()?,
        output_tokens: usage.get("output_tokens")?.as_u64()?,
    })
}

/// OpenAI chat completions: `usage: {prompt_tokens, completion_tokens,
/// total_tokens}`.
fn openai_usage(usage: &serde_json::Value) -> Option<TokenUsage> {
    Some(TokenUsage {
        input_tokens: usage.get("prompt_tokens")?.as_u64()?,
        output_tokens: usage.get("completion_tokens")?.as_u64()?,
    })
}

/// An attempt that succeeded but reported no readable usage is `Unknown`, not
/// zero: the provider generated a reply and billed for it either way.
fn cost_of(usage: Option<TokenUsage>) -> AttemptCost {
    usage.map_or(AttemptCost::Unknown, AttemptCost::Reported)
}

/// Read `usage` out of a body whose reply shape did not parse — the reply was
/// generated and billed even though we cannot use it.
fn salvage(body: &str, read: fn(&serde_json::Value) -> Option<TokenUsage>) -> Option<TokenUsage> {
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    read(value.get("usage")?)
}

fn nonempty_env(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.trim().is_empty())
}

/// Derive the provider from the model id, matching Brain's own rule:
/// `claude*` → Anthropic, everything else → OpenAI.
pub(crate) fn provider_for_model(model: &str) -> Provider {
    if model.to_ascii_lowercase().starts_with("claude") {
        Provider::Anthropic
    } else {
        Provider::OpenAI
    }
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
    use super::{
        parse_anthropic_body, parse_openai_body, provider_for_model, truncate, with_retries,
        AttemptCost, CallError, TokenUsage, UsageTally,
    };

    /// A real Anthropic `/v1/messages` 200 body, trimmed to the fields this
    /// client reads plus the `usage` block as the API sends it.
    const ANTHROPIC_BODY: &str = r#"{
        "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-haiku-20241022",
        "content": [{"type": "text", "text": "Berlin"}],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {"input_tokens": 2095, "output_tokens": 503}
    }"#;

    /// A real OpenAI `/v1/chat/completions` 200 body, same treatment.
    const OPENAI_BODY: &str = r#"{
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Berlin"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 19, "completion_tokens": 7, "total_tokens": 26}
    }"#;

    fn retryable(cost: AttemptCost) -> CallError {
        CallError {
            message: "transient".to_owned(),
            retryable: true,
            cost,
        }
    }

    #[test]
    fn provider_derivation_uses_the_shared_model_helper() {
        assert_eq!(
            provider_for_model("claude-3-5-haiku").wire_name(),
            "anthropic"
        );
        assert_eq!(provider_for_model("gpt-4o-mini").wire_name(), "openai");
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

    #[test]
    fn anthropic_usage_comes_off_input_and_output_tokens() {
        let (text, cost) = parse_anthropic_body(ANTHROPIC_BODY).expect("parses");
        assert_eq!(text, "Berlin");
        assert_eq!(
            cost,
            AttemptCost::Reported(TokenUsage {
                input_tokens: 2095,
                output_tokens: 503,
            })
        );
    }

    #[test]
    fn openai_usage_comes_off_prompt_and_completion_tokens() {
        let (text, cost) = parse_openai_body(OPENAI_BODY).expect("parses");
        assert_eq!(text, "Berlin");
        // `total_tokens` (26) is the sum and is deliberately not stored.
        assert_eq!(
            cost,
            AttemptCost::Reported(TokenUsage {
                input_tokens: 19,
                output_tokens: 7,
            })
        );
    }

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
