//! Shared LLM HTTP client for the `live-llm` eval paths (answer synthesis
//! and the answer judge).
//!
//! Completions retry transient HTTP and network failures and return a
//! redacted reason when the provider call fails.

mod anthropic;
mod limit;
mod stream;
pub use limit::{ProviderBudget, ProviderLimiter};
mod openai;
mod provider;
mod usage;

#[cfg(test)]
mod proxy_tests;

pub use provider::{ModelPolicyError, ValidatedModel, DEFAULT_OPENAI_MODEL};

use crate::client::{Environment, ProviderDialect};
use crate::run::{Event, Journal};
pub use usage::{TokenUsage, UsageTally};

use reqwest::{header::HeaderValue, Url};
use std::{ffi::OsString, fmt, time::Duration};
use usage::AttemptCost;
use usage::{cost_of, record_attempt};

const MAX_RETRIES: u32 = 3;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
const STREAM_ATTEMPT_DEADLINE: Duration = Duration::from_secs(15 * 60);
const MAX_JSON_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

/// Validate an Eval model slot using its override in `env`, then
/// `BRAIN__LLM__MODEL`, then the OpenAI default. A present blank or
/// non-Unicode value is rejected.
pub fn model_from_environment(
    model_override_env: &str,
    env: &Environment,
) -> Result<ValidatedModel, ModelPolicyError> {
    provider::resolve_model(Some(model_override_env), |key| env.var_os(key))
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

/// A validated model, operation URL, and credential for evaluator calls.
#[derive(Clone)]
pub struct ProviderBinding {
    model: ValidatedModel,
    endpoint: Url,
    credential: HeaderValue,
}

impl fmt::Debug for ProviderBinding {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProviderBinding")
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

impl ProviderBinding {
    /// Resolve a provider base URL and credential without constructing an HTTP client.
    pub fn new(
        model: ValidatedModel,
        base_url: &str,
        api_key: &str,
    ) -> Result<Self, LlmClientConfigError> {
        Self::from_base(model, &ProviderBaseUrl::parse(base_url)?, api_key)
    }

    /// Bind a validated provider base to the model's operation and credential.
    pub fn from_base(
        model: ValidatedModel,
        base_url: &ProviderBaseUrl,
        api_key: &str,
    ) -> Result<Self, LlmClientConfigError> {
        if api_key.trim().is_empty() {
            return Err(LlmClientConfigError::MissingCredential);
        }
        if !api_key.bytes().all(|byte| byte.is_ascii_graphic()) {
            return Err(LlmClientConfigError::InvalidCredential);
        }
        let mut credential = match model.provider() {
            ProviderDialect::OpenAi => HeaderValue::from_str(&format!("Bearer {api_key}")),
            ProviderDialect::Anthropic => HeaderValue::from_str(api_key),
        }
        .map_err(|_| LlmClientConfigError::InvalidCredential)?;
        credential.set_sensitive(true);
        Ok(Self {
            endpoint: base_url.endpoint(model.provider()),
            model,
            credential,
        })
    }
}

/// An HTTP(S) evaluator provider base with no credentials or operation route.
#[derive(Clone)]
pub struct ProviderBaseUrl(Url);

impl ProviderBaseUrl {
    /// Parse a proxy base without opening an HTTP connection.
    pub fn parse(base_url: &str) -> Result<Self, LlmClientConfigError> {
        let invalid = || LlmClientConfigError::InvalidBaseUrl;
        let (_, authority_and_path) = base_url.split_once("://").ok_or_else(invalid)?;
        let authority = authority_and_path
            .split(['/', '?', '#'])
            .next()
            .unwrap_or("");
        if authority.is_empty()
            || authority.contains('@')
            || base_url.contains('\\')
            || base_url
                .chars()
                .any(|ch| ch.is_whitespace() || ch.is_ascii_control())
        {
            return Err(invalid());
        }
        let url = Url::parse(base_url).map_err(|_| invalid())?;
        if !matches!(url.scheme(), "http" | "https")
            || !url.has_host()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.port() == Some(0)
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err(invalid());
        }
        let path = url.path().trim_end_matches('/');
        if path.ends_with("/chat/completions") || path.ends_with("/messages") {
            return Err(invalid());
        }
        Ok(Self(url))
    }

    /// Return the validated base URL without an operation suffix.
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }

    fn endpoint(&self, dialect: ProviderDialect) -> Url {
        let mut endpoint = self.0.clone();
        let path = self.0.path().trim_end_matches('/');
        let operation = match dialect {
            ProviderDialect::OpenAi => "chat/completions",
            ProviderDialect::Anthropic => "messages",
        };
        endpoint.set_path(&format!("{path}/{operation}"));
        endpoint
    }
}

/// A configured provider client.
pub struct LlmClient {
    client: reqwest::Client,
    binding: ProviderBinding,
    journal: Option<Journal>,
    limiter: Option<ProviderLimiter>,
}

/// A single API call's failure, with whether retrying could help.
#[derive(Debug)]
struct CallError {
    kind: CallErrorKind,
    retryable: bool,
    retry_after: Option<Duration>,
    /// The cost of the failed attempt, including billed replies that could not be decoded.
    cost: AttemptCost,
}

#[derive(Debug, thiserror::Error)]
enum CallErrorKind {
    #[error("Eval LLM request exceeds the configured tokens-per-minute budget")]
    Budget,
    #[error("Eval LLM request timed out")]
    Timeout,
    #[error("Eval LLM connection failed")]
    Connection,
    #[error("Eval LLM transport failed")]
    Transport,
    #[error("{provider} HTTP {status}")]
    HttpStatus { provider: &'static str, status: u16 },
    #[error("malformed Eval LLM response JSON")]
    MalformedResponse,
}

/// Failure to configure an evaluator LLM client.
#[derive(Debug, thiserror::Error)]
pub enum LlmClientConfigError {
    /// A live scoring binding requires a build with live LLM support.
    #[error("configured scoring requires the live-llm build feature")]
    LiveScoringUnavailable,
    /// The configured model failed validation.
    #[error(transparent)]
    Model(#[from] ModelPolicyError),
    /// The configured base URL is malformed or includes an operation path.
    #[error("invalid Eval LLM base URL")]
    InvalidBaseUrl,
    /// The credential is absent or blank.
    #[error("missing Eval LLM credential")]
    MissingCredential,
    /// The credential cannot be sent in an HTTP header.
    #[error("invalid Eval LLM credential")]
    InvalidCredential,
    /// The HTTP client could not be initialized.
    #[error("could not initialize the Eval LLM HTTP client")]
    HttpClient(#[source] reqwest::Error),
}

impl LlmClient {
    /// Validate the model override or shared selection before reading the key.
    /// A valid selection with no `BRAIN__LLM__API_KEY` in `env` returns `Ok(None)`.
    pub fn from_environment(
        model_override_env: &str,
        env: &Environment,
    ) -> Result<Option<Self>, LlmClientConfigError> {
        Self::from_env_with(model_override_env, |key| env.var_os(key))
    }

    fn from_env_with(
        model_override_env: &str,
        read_env: impl Fn(&str) -> Option<OsString>,
    ) -> Result<Option<Self>, LlmClientConfigError> {
        let model = provider::resolve_model(Some(model_override_env), &read_env)?;
        let Some(api_key) = read_env("BRAIN__LLM__API_KEY")
            .and_then(|value| value.into_string().ok())
            .filter(|value| !value.trim().is_empty())
        else {
            return Ok(None);
        };

        let base_url = model.provider().base_url();
        Self::from_binding(ProviderBinding::new(model, base_url, &api_key)?).map(Some)
    }

    /// Construct the executable transport for a validated binding.
    pub fn from_binding(binding: ProviderBinding) -> Result<Self, LlmClientConfigError> {
        let client = reqwest::Client::builder()
            .connect_timeout(REQUEST_TIMEOUT)
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(LlmClientConfigError::HttpClient)?;
        Ok(Self {
            client,
            binding,
            journal: None,
            limiter: None,
        })
    }

    /// Share the configured provider transport and observe retried requests.
    pub fn observing_retries(&self, journal: Journal) -> Self {
        Self {
            client: self.client.clone(),
            binding: self.binding.clone(),
            journal: Some(journal),
            limiter: self.limiter.clone(),
        }
    }

    /// Share the transport and apply the run-wide provider budget.
    pub fn limited(&self, limiter: ProviderLimiter) -> Self {
        Self {
            client: self.client.clone(),
            binding: self.binding.clone(),
            journal: self.journal.clone(),
            limiter: Some(limiter),
        }
    }

    /// `<provider>:<model>` identity for report headers.
    #[must_use]
    pub fn describe(&self) -> String {
        let model = &self.binding.model;
        format!("{}:{}", model.provider().kind(), model.model())
    }

    /// Explicit sampling temperature sent by the configured transport.
    #[must_use]
    pub fn request_temperature(&self) -> Option<f64> {
        match self.binding.model.provider() {
            ProviderDialect::Anthropic => Some(f64::from(anthropic::REQUEST_TEMPERATURE)),
            ProviderDialect::OpenAi => {
                openai::request_temperature(self.binding.model.model()).map(f64::from)
            }
        }
    }

    async fn response(
        &self,
        request: reqwest::RequestBuilder,
        parse: fn(&str) -> Result<(String, AttemptCost), CallError>,
    ) -> Result<(String, AttemptCost), CallError> {
        let request = if self.limiter.is_some() {
            request.timeout(STREAM_ATTEMPT_DEADLINE)
        } else {
            request.timeout(REQUEST_TIMEOUT)
        };
        let mut response = request.send().await.map_err(net_err)?;
        let status = response.status();
        if !status.is_success() {
            let mut error = http_err(self.binding.model.provider(), status);
            error.retry_after = response
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|header| header.to_str().ok())
                .and_then(retry_after);
            return Err(error);
        }
        if response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|header| header.to_str().ok())
            .is_some_and(|content_type| content_type.starts_with("text/event-stream"))
        {
            stream::read(response, self.binding.model.provider()).await
        } else {
            let mut body = Vec::new();
            while let Some(chunk) = response.chunk().await.map_err(net_err)? {
                if chunk.len() > MAX_JSON_RESPONSE_BYTES - body.len() {
                    return Err(parse_err(None));
                }
                body.extend_from_slice(&chunk);
            }
            parse(std::str::from_utf8(&body).map_err(|_| parse_err(None))?)
        }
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
        with_retries(self.journal.as_ref(), || async {
            let _permit = match &self.limiter {
                Some(limiter) => Some(
                    limiter
                        .acquire(prompt.len().saturating_add(max_tokens as usize))
                        .await
                        .ok_or(CallError {
                            kind: CallErrorKind::Budget,
                            retryable: false,
                            retry_after: None,
                            cost: AttemptCost::NotBilled,
                        })?,
                ),
                None => None,
            };
            let result = self.call(prompt, max_tokens, json_mode.as_ref()).await;
            if let (Some(limiter), Err(error)) = (&self.limiter, &result) {
                if error.retryable {
                    if let Some(delay) = error.retry_after {
                        limiter.delay(delay);
                    } else if matches!(error.kind, CallErrorKind::HttpStatus { status: 429, .. }) {
                        limiter.delay(Duration::from_millis(500));
                    }
                }
            }
            result
        })
        .await
    }

    async fn call(
        &self,
        prompt: &str,
        max_tokens: u32,
        json_mode: Option<&serde_json::Value>,
    ) -> Result<(String, AttemptCost), CallError> {
        match self.binding.model.provider() {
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
async fn with_retries<F, Fut>(
    journal: Option<&Journal>,
    mut attempt: F,
) -> Result<CompletionOutput, String>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<(String, AttemptCost), CallError>>,
{
    let mut usage = UsageTally::default();
    let mut last_err = String::from("no attempt made");
    let mut retry_delay = Duration::ZERO;
    for n in 0..MAX_RETRIES {
        if n > 0 {
            // 0.5s, 1s, 2s backoff.
            tokio::time::sleep(retry_delay.max(Duration::from_millis(500u64 << (n - 1)))).await;
        }
        match attempt().await {
            Ok((text, cost)) => {
                record_attempt(&mut usage, cost);
                return Ok(CompletionOutput { text, usage });
            }
            Err(e) => {
                record_attempt(&mut usage, e.cost);
                let retryable = e.retryable;
                retry_delay = e.retry_after.unwrap_or_default();
                last_err = e.kind.to_string();
                if !retryable {
                    break;
                }
                if let Some(journal) = journal.filter(|_| n + 1 < MAX_RETRIES) {
                    let event = if matches!(e.kind, CallErrorKind::HttpStatus { status: 429, .. }) {
                        Event::ProviderThrottled
                    } else {
                        Event::ProviderRetried
                    };
                    let _ = journal.record(event).await;
                }
            }
        }
    }
    Err(last_err)
}
fn retry_after(value: &str) -> Option<Duration> {
    value.parse().ok().map(Duration::from_secs).or_else(|| {
        let date = httpdate::parse_http_date(value).ok()?;
        Some(
            date.duration_since(std::time::SystemTime::now())
                .unwrap_or_default(),
        )
    })
}

/// Network/transport error — worth a retry. Cost is `Unknown`, not zero: a
/// timeout is the one failure that can still bill, because the provider may
/// have generated the whole reply before we gave up on reading it.
fn net_err(e: reqwest::Error) -> CallError {
    CallError {
        kind: if e.is_timeout() {
            CallErrorKind::Timeout
        } else if e.is_connect() {
            CallErrorKind::Connection
        } else {
            CallErrorKind::Transport
        },
        retryable: true,
        retry_after: None,
        cost: AttemptCost::Unknown,
    }
}

/// HTTP error response. 5xx / 429 are transient; 4xx (bad key, no credit,
/// unknown model) are not. Neither generated anything, so neither was billed —
/// and that matters: counting a retried 429 as unknown spend would make a
/// rate-limited run report its cost as unmeasured.
fn http_err(provider: ProviderDialect, status: reqwest::StatusCode) -> CallError {
    CallError {
        kind: CallErrorKind::HttpStatus {
            provider: provider.kind(),
            status: status.as_u16(),
        },
        retryable: status.is_server_error() || status.as_u16() == 429,
        retry_after: None,
        cost: AttemptCost::NotBilled,
    }
}

/// Malformed success body — a retry won't change it. The reply was still
/// generated and billed, so `usage` is salvaged from the body when it is
/// readable.
fn parse_err(usage: Option<TokenUsage>) -> CallError {
    CallError {
        kind: CallErrorKind::MalformedResponse,
        retryable: false,
        retry_after: None,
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
    use super::{truncate, with_retries, CallError, CallErrorKind};

    #[test]
    fn model_slot_uses_override_then_shared_then_default() {
        use super::{provider::resolve_model, ModelPolicyError, DEFAULT_OPENAI_MODEL};

        for (override_value, shared_value, expected) in [
            (Some("claude-sonnet"), Some("gpt-5"), Ok("claude-sonnet")),
            (None, Some("gpt-6-tiny"), Ok("gpt-6-tiny")),
            (None, None, Ok(DEFAULT_OPENAI_MODEL)),
            (
                Some(""),
                Some("gpt-6.2-sol"),
                Err(ModelPolicyError::InvalidModel),
            ),
            (None, Some(""), Err(ModelPolicyError::InvalidModel)),
        ] {
            let selected = resolve_model(Some("MODEL_OVERRIDE"), |key| match key {
                "MODEL_OVERRIDE" => override_value.map(Into::into),
                "BRAIN__LLM__MODEL" => shared_value.map(Into::into),
                _ => unreachable!(),
            });
            assert_eq!(
                selected.as_ref().map(|model| model.model()),
                expected.as_ref().copied()
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn model_slot_refuses_non_unicode_environment_values() {
        use super::{provider::resolve_model, ModelPolicyError};
        use std::{ffi::OsString, os::unix::ffi::OsStringExt};

        for variable in ["MODEL_OVERRIDE", "BRAIN__LLM__MODEL"] {
            let selected = resolve_model(Some("MODEL_OVERRIDE"), |key| {
                (key == variable).then(|| OsString::from_vec(vec![0xff]))
            });
            assert!(matches!(selected, Err(ModelPolicyError::NonUnicodeModel)));
        }
    }

    fn retryable(cost: AttemptCost) -> CallError {
        CallError {
            kind: CallErrorKind::Transport,
            retryable: true,
            retry_after: None,
            cost,
        }
    }
    #[test]
    fn describe_uses_the_validated_model_and_provider() {
        for (model, expected) in [
            ("ClAuDe-sonnet", "anthropic:ClAuDe-sonnet"),
            ("gpt-6.2-sol", "openai:gpt-6.2-sol"),
        ] {
            let client = super::LlmClient::from_env_with("MODEL_OVERRIDE", |key| match key {
                "MODEL_OVERRIDE" => Some(model.into()),
                "BRAIN__LLM__MODEL" => panic!("the override must win"),
                "BRAIN__LLM__API_KEY" => Some("test-key".into()),
                _ => None,
            })
            .unwrap()
            .unwrap();
            assert_eq!(client.describe(), expected);
        }
    }

    #[test]
    fn invalid_model_refuses_client_before_key_lookup() {
        for variable in ["MODEL_OVERRIDE", "BRAIN__LLM__MODEL"] {
            let result = super::LlmClient::from_env_with("MODEL_OVERRIDE", |key| match key {
                "BRAIN__LLM__API_KEY" => panic!("invalid models must fail before key lookup"),
                key if key == variable => Some("gpt-5.1-2025-11-13".into()),
                _ => None,
            });
            assert!(matches!(
                result,
                Err(super::LlmClientConfigError::Model(
                    super::ModelPolicyError::InvalidModel
                ))
            ));
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_unicode_model_refuses_client_before_key_lookup() {
        use std::os::unix::ffi::OsStringExt;

        let result = super::LlmClient::from_env_with("MODEL_OVERRIDE", |key| match key {
            "MODEL_OVERRIDE" => Some(std::ffi::OsString::from_vec(vec![0xff])),
            _ => panic!("invalid models must fail before any fallback or key lookup"),
        });
        assert!(matches!(
            result,
            Err(super::LlmClientConfigError::Model(
                super::ModelPolicyError::NonUnicodeModel
            ))
        ));
    }

    #[test]
    fn valid_model_without_key_returns_no_client() {
        let result = super::LlmClient::from_env_with("MODEL_OVERRIDE", |key| {
            (key == "BRAIN__LLM__MODEL").then(|| "claude-sonnet".into())
        });
        assert!(matches!(result, Ok(None)));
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
        let out = with_retries(None, || {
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
    async fn a_retry_waits_at_least_the_provider_retry_after() {
        let attempts = std::cell::Cell::new(0_u32);
        let started = tokio::time::Instant::now();
        let out = with_retries(None, || {
            let n = attempts.get();
            attempts.set(n + 1);
            async move {
                if n == 0 {
                    Err(CallError {
                        kind: CallErrorKind::HttpStatus {
                            provider: "openai",
                            status: 429,
                        },
                        retryable: true,
                        retry_after: Some(std::time::Duration::from_secs(7)),
                        cost: AttemptCost::NotBilled,
                    })
                } else {
                    Ok(("ok".to_owned(), AttemptCost::NotBilled))
                }
            }
        })
        .await
        .expect("the retry after the provider's delay succeeds");
        assert_eq!(out.text, "ok");
        assert_eq!(attempts.get(), 2);
        assert_eq!(started.elapsed(), std::time::Duration::from_secs(7));
    }

    #[test]
    fn retry_after_accepts_delay_seconds_and_http_dates() {
        use std::time::{Duration, SystemTime};

        assert_eq!(super::retry_after("120"), Some(Duration::from_secs(120)));
        let later = httpdate::fmt_http_date(SystemTime::now() + Duration::from_secs(90));
        let delay = super::retry_after(&later).expect("an HTTP date is a delay");
        assert!(delay > Duration::from_secs(80) && delay <= Duration::from_secs(90));
        let past = httpdate::fmt_http_date(SystemTime::UNIX_EPOCH);
        assert_eq!(super::retry_after(&past), Some(Duration::ZERO));
        assert_eq!(super::retry_after("soon"), None);
    }

    #[tokio::test(start_paused = true)]
    async fn a_free_retry_leaves_the_measurement_intact() {
        // A retried 429 generated nothing, so the completion's cost is still
        // exactly what the successful attempt reported.
        let attempts = std::cell::Cell::new(0_u32);
        let out = with_retries(None, || {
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
        let out = with_retries(None, || {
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
