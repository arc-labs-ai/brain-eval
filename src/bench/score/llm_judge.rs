//! LLM-as-judge — proper scoring for free-form benchmark answers.
//!
//! The heuristic judge ([`super::judge`]) is honest for fact-style
//! questions but too blunt for the multi-hop / paraphrased answers in
//! LongMemEval and LoCoMo. This judge asks a real LLM (via the shared
//! [`crate::llm::LlmClient`]) to grade the system's answer against the
//! reference, returning correct / partial / incorrect with a one-line
//! reason.
//!
//! Compiled only under the `live-llm` feature; without a provider key
//! [`LlmJudge::from_environment`] returns `Ok(None)` for a valid model and the
//! runner uses the heuristic judge. Invalid configuration returns an error.
//! A failed call (or unparseable reply) falls back to the
//! heuristic for that one question and emits a one-time warning so
//! a credit-less / wrong key can't masquerade as LLM-judged.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};
use std::sync::Arc;

use crate::bench::score::judge_prompt::JUDGE_PROMPT_VERSION;
use crate::client::Environment;
use crate::llm::{LlmClient, LlmClientConfigError, ProviderBinding};

mod grading;
mod reply;

pub use reply::SupportVerdict;

/// Token budget for the verdict JSON. Generous so a verbose `reasoning`
/// can't get truncated mid-object (which would leave the JSON unclosed and
/// unparseable, forcing a heuristic fallback).
/// Ceiling for a judge reply.
///
/// 512 was too tight and failed in a way that looked like a parse bug. The
/// prompt asks for `{"reasoning": "<1-2 sentences>", "correct": bool}` with
/// reasoning FIRST — deliberately, so the verdict follows the reasoning
/// instead of rationalising it. A model that ignores "1-2 sentences" then
/// spends the whole budget inside the `reasoning` string and the reply ends
/// mid-string, carrying no closing brace and, worse, no `correct` field at
/// all. The brace-span parser returns `None` and the grade silently drops to
/// the heuristic judge, so an over-talkative model quietly degrades the
/// score rather than erroring.
///
/// `max_tokens` is a ceiling, not a charge: raising it costs nothing on
/// replies that stay short, and buys the verdict on the ones that do not.
const MAX_TOKENS: u32 = 1536;

/// Shape the verdict judge must return. `required` is the load-bearing part:
/// on Anthropic this schema IS the constraint, and without `correct` listed
/// the model may answer with reasoning alone — which deserialises to nothing
/// (`VerdictReply::correct` has no serde default) and silently falls back to
/// the heuristic judge.
///
/// `reasoning` stays first to match the prompt, which asks for it before the
/// verdict on purpose so the judgement follows the reasoning.
fn verdict_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "reasoning": { "type": "string", "description": "1-2 sentences." },
            "correct": { "type": "boolean" },
        },
        "required": ["reasoning", "correct"],
    })
}

/// Shape the support judge must return. Same reasoning as above.
fn support_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "supported": { "type": "boolean" },
            "reasoning": { "type": "string", "description": "One short sentence." },
        },
        "required": ["supported", "reasoning"],
    })
}

/// A configured LLM grader.
pub struct LlmJudge {
    client: Arc<LlmClient>,
    /// Set once we've surfaced a judge failure, so the "falling back to
    /// heuristic" warning is emitted once per scoring pass.
    warned: AtomicBool,
    /// How many times [`Self::judge`] silently substituted a heuristic
    /// grade because the LLM call failed or returned an unparseable reply.
    /// Surfaced in the report so a run where the judge died partway can
    /// never look fully LLM-judged in the saved artifact.
    heuristic_fallbacks: AtomicUsize,
    /// Provider-reported tokens this grader has spent, over both the verdict
    /// and support calls. See [`Self::judge_token_total`] for why the figure
    /// is run-level rather than per question.
    tokens: AtomicU64,
    /// Calls whose spend the provider reported.
    metered_calls: AtomicUsize,
    /// Calls whose spend is unknown — no readable `usage`, a retry whose cost
    /// could not be established, or a call that failed outright. Tracked
    /// because the sum beside it is then a floor, not the bill.
    unmetered_calls: AtomicUsize,
}

impl LlmJudge {
    /// Build from `env`. A valid model without a provider key returns `Ok(None)`.
    /// The model is overridable via `BRAIN_EVAL_JUDGE_MODEL`.
    pub fn from_environment(env: &Environment) -> Result<Option<Self>, LlmClientConfigError> {
        Ok(LlmClient::from_environment("BRAIN_EVAL_JUDGE_MODEL", env)?
            .map(|client| Self::with_client(Arc::new(client))))
    }

    /// Build from resolved configuration. An absent binding selects heuristic grading.
    pub fn from_binding(
        binding: Option<&ProviderBinding>,
    ) -> Result<Option<Self>, LlmClientConfigError> {
        Ok(binding
            .cloned()
            .map(LlmClient::from_binding)
            .transpose()?
            .map(|client| Self::with_client(Arc::new(client))))
    }

    /// Enable retry observations for the configured provider client.
    pub fn observe_retries(&mut self, journal: crate::run::Journal) {
        self.client = Arc::new(self.client.observing_retries(journal));
    }

    /// Share the run's provider limiter.
    pub fn limit_provider(&mut self, limiter: crate::llm::ProviderLimiter) {
        self.client = Arc::new(self.client.limited(limiter));
    }

    /// Share the configured client with a fresh set of grading counters.
    pub fn for_pass(&self) -> Self {
        Self::with_client(Arc::clone(&self.client))
    }

    fn with_client(client: Arc<LlmClient>) -> Self {
        Self {
            client,
            warned: AtomicBool::new(false),
            heuristic_fallbacks: AtomicUsize::new(0),
            tokens: AtomicU64::new(0),
            metered_calls: AtomicUsize::new(0),
            unmetered_calls: AtomicUsize::new(0),
        }
    }

    /// `llm:<provider>:<model>@<prompt-version>` identity for the report
    /// header. The prompt version pins which grading instructions ran, so
    /// a methodology change is visible in the report's `judge` line.
    #[must_use]
    pub fn describe(&self) -> String {
        format!("llm:{}@{JUDGE_PROMPT_VERSION}", self.client.describe())
    }

    /// Explicit sampling temperature sent by the judge's transport.
    #[must_use]
    pub fn request_temperature(&self) -> Option<f64> {
        self.client.request_temperature()
    }
}

/// Judge tests and shared HTTP fixtures for judge and synthesis tests.
#[cfg(test)]
pub mod tests;
