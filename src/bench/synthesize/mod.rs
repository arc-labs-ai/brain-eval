//! Answer synthesis — turning a RECALL [`RecallOutcome`] into a
//! candidate answer string the judge can grade.
//!
//! The read path is a smart router that returns memories, not a flat
//! top-k list. Synthesis is therefore uniform over whatever the router
//! surfaced:
//!
//! - **Abstention** (`None`, empty `memories`): the router honestly has
//!   no answer → "I don't know." We never fabricate one.
//! - **Single / Many**: the router returned the memories that answer the
//!   cue. Synthesis composes the answer from their text:
//!   - **Heuristic** ([`synthesize_answer`]): concatenates the memory
//!     texts as a numbered list. Cheap and deterministic.
//!   - **LLM** ([`LlmSynthesizer`], behind `live-llm` + a key): composes
//!     a concise answer from the snippets, or declines when they don't
//!     contain it. Falls back to the heuristic on a failed call.

pub mod prompt;

use brain_db_sdk::wire::types::MemoryResult;

use crate::bench::core::instance::QuestionType;
use crate::client::harness::RecallOutcome;
#[cfg(feature = "live-llm")]
use crate::llm::{LlmClient, LlmClientConfigError, ProviderBinding};

/// Sentinel answer for "no answer available".
const DONT_KNOW: &str = "I don't know.";

/// A synthesized answer and the harness-side LLM tokens it cost.
///
/// The cost travels with the answer rather than accumulating on the
/// synthesizer because the runner answers questions concurrently: a shared
/// counter read after the fact cannot say which question spent what.
#[derive(Debug, Clone)]
pub struct SynthOutput {
    /// The candidate answer the judge will grade.
    pub answer: String,
    /// Provider-reported tokens spent composing it. `None` when no LLM ran
    /// (heuristic path, or an abstention that needs no call) or when the
    /// provider reported no usable `usage` — never read as zero.
    pub tokens: Option<u64>,
    /// Tokens in the reader memory block using o200k_base.
    pub reader_context_tokens: u64,
}

/// Build a candidate answer from a RECALL outcome (heuristic path).
///
/// Abstention (no memories) → "I don't know."; otherwise the top-`cap`
/// memory texts as a numbered list.
#[must_use]
pub fn synthesize_answer(
    question: &str,
    outcome: &RecallOutcome,
    qtype: QuestionType,
    episodic_cap: usize,
) -> String {
    let _ = (question, qtype); // reserved; the shape decides the branch

    if outcome.memories.is_empty() {
        return DONT_KNOW.to_owned();
    }
    numbered_block(&outcome.memories, episodic_cap)
}

/// Top-`cap` memory texts as a `1. … 2. …` numbered list.
fn numbered_block(results: &[MemoryResult], cap: usize) -> String {
    let n = results.len().min(cap.max(1));
    let mut out = String::new();
    for (i, m) in results.iter().take(n).enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(&format!("{}. {}", i + 1, m.text));
    }
    out
}

/// LLM answer synthesizer for the episodic path. Compiled only under
/// `live-llm`; grounded answers and abstentions bypass it entirely
/// (the stored value / honest decline is already the answer).
#[cfg(feature = "live-llm")]
pub struct LlmSynthesizer {
    client: std::sync::Arc<LlmClient>,
    warned: std::sync::atomic::AtomicBool,
}

#[cfg(feature = "live-llm")]
impl LlmSynthesizer {
    /// Build from the environment. A valid model without a provider key returns `Ok(None)`.
    /// Model overridable via `BRAIN_EVAL_SYNTH_MODEL`.
    pub fn from_env() -> Result<Option<Self>, LlmClientConfigError> {
        Ok(LlmClient::from_env("BRAIN_EVAL_SYNTH_MODEL")?
            .map(|client| Self::with_client(std::sync::Arc::new(client))))
    }

    /// Build from resolved configuration. An absent binding selects heuristic synthesis.
    pub fn from_binding(
        binding: Option<&ProviderBinding>,
    ) -> Result<Option<Self>, LlmClientConfigError> {
        Ok(binding
            .cloned()
            .map(LlmClient::from_binding)
            .transpose()?
            .map(|client| Self::with_client(std::sync::Arc::new(client))))
    }

    /// Share the configured client with fresh warning state.
    pub fn for_pass(&self) -> Self {
        Self::with_client(std::sync::Arc::clone(&self.client))
    }

    fn with_client(client: std::sync::Arc<LlmClient>) -> Self {
        Self {
            client,
            warned: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// `llm:<provider>:<model>` identity for logging.
    #[must_use]
    pub fn describe(&self) -> String {
        format!("llm:{}", self.client.describe())
    }

    /// Compose an answer from a RECALL outcome.
    ///
    /// Abstention (no memories) → "I don't know."; otherwise an
    /// LLM-composed answer over the returned memory snippets, falling
    /// back to the heuristic numbered block on a failed / empty reply.
    pub async fn synthesize(
        &self,
        question: &str,
        outcome: &RecallOutcome,
        qtype: QuestionType,
        episodic_cap: usize,
    ) -> SynthOutput {
        if outcome.memories.is_empty() {
            return SynthOutput {
                reader_context_tokens: 0,
                answer: DONT_KNOW.to_owned(),
                tokens: None,
            };
        }
        let context = prompt::memory_block(&outcome.memories, episodic_cap);
        let prompt = prompt::render_reader_prompt(question, &context);
        let span = tracing::Span::current();
        let context_tokens = tokio::task::spawn_blocking(move || {
            span.in_scope(|| tiktoken_rs::o200k_base_singleton().count_ordinary(&context) as u64)
        });
        let response = self.client.complete(&prompt, 512).await;
        let reader_context_tokens = context_tokens.await.expect("reader context tokenizer");
        match response {
            // An empty reply still cost what it cost, so the fallback keeps
            // the usage: the answer degraded, the bill did not.
            Ok(out) if out.text.trim().is_empty() => {
                self.warn_once("empty reply");
                SynthOutput {
                    answer: synthesize_answer(question, outcome, qtype, episodic_cap),
                    tokens: out.usage.total(),
                    reader_context_tokens,
                }
            }
            Ok(out) => SynthOutput {
                answer: out.text.trim().to_owned(),
                tokens: out.usage.total(),
                reader_context_tokens,
            },
            Err(e) => {
                self.warn_once(&e);
                SynthOutput {
                    answer: synthesize_answer(question, outcome, qtype, episodic_cap),
                    reader_context_tokens,
                    // A failed call's spend is unknowable — it may have
                    // generated and been billed before the error.
                    tokens: None,
                }
            }
        }
    }

    fn warn_once(&self, error_kind: &str) {
        use std::sync::atomic::Ordering;
        if !self.warned.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                error_kind,
                "LLM synthesizer failed, using heuristic synthesis"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_db_sdk::wire::types::{AnswerShapeWire, MemoryKindWire, MemoryResult};

    /// A `MemoryResult` carrying nothing but `text`. Shared with
    /// [`super::prompt`]'s tests, which render that text into the prompt.
    pub fn mem(text: &str) -> MemoryResult {
        MemoryResult {
            speaker: None,
            matched_statements: Vec::new(),
            exchange: vec![brain_db_sdk::wire::types::ExchangeMember {
                memory_id: 1,
                text: text.into(),
                occurred_at_unix_nanos: None,
                created_at_unix_nanos: 0,
                speaker: None,
                matched: true,
            }],
            memory_id: 0,
            text: text.to_owned(),
            similarity_score: 0.0,
            confidence: 0.0,
            salience: 0.0,
            kind: MemoryKindWire::Episodic,
            space_id: [0u8; 16],
            session_id: 0,
            created_at_unix_nanos: 0,
            last_accessed_at_unix_nanos: 0,
            edges: None,
            contributing_retrievers: Vec::new(),
            fused_score: 0.0,
            rerank_score: None,
            salience_initial: 0.0,
            access_count: 0,
            lsn: 0,
            flags: 0,
            consolidated_at_unix_nanos: None,
            occurred_at_unix_nanos: None,
            edges_out_count: 0,
            edges_in_count: 0,
            graph: None,
        }
    }

    fn memories(shape: AnswerShapeWire, texts: &[&str]) -> RecallOutcome {
        RecallOutcome {
            shape,
            memories: texts.iter().map(|t| mem(t)).collect(),
            latency_ms: 0,
        }
    }

    fn abstain() -> RecallOutcome {
        RecallOutcome {
            shape: AnswerShapeWire::Empty,
            memories: Vec::new(),
            latency_ms: 0,
        }
    }

    #[cfg(feature = "live-llm")]
    #[tokio::test]
    async fn recall_reader_keeps_context_tokens_on_provider_failure_and_empty_reply() {
        use crate::bench::score::llm_judge::tests::{with_scoring_reply, REPLY_SENTINEL};

        assert!(LlmSynthesizer::from_binding(None).unwrap().is_none());
        let failed_body = serde_json::json!({"error": REPLY_SENTINEL}).to_string();
        let empty_body = serde_json::json!({
            "choices": [{"message": {"content": " "}}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3},
        })
        .to_string();
        for (status, body, error_kind, tokens) in [
            ("401 Unauthorized", &failed_body, "HTTP 401", None),
            ("200 OK", &empty_body, "empty reply", Some(5)),
        ] {
            let (result, logs) = with_scoring_reply(status, body, |binding| async move {
                let synth = LlmSynthesizer::from_binding(Some(&binding))
                    .unwrap()
                    .unwrap();
                let outcome = memories(AnswerShapeWire::Singular, &["Berlin"]);
                synth
                    .synthesize("Where?", &outcome, QuestionType::SingleHop, 1)
                    .await
            })
            .await;
            assert_eq!(result.answer, "1. Berlin");
            assert_eq!(result.tokens, tokens);
            assert_eq!(
                result.reader_context_tokens,
                tiktoken_rs::o200k_base_singleton().count_ordinary("1.\n   [matched] Berlin\n")
                    as u64,
            );
            assert!(logs.contains(error_kind));
        }
    }

    #[test]
    fn abstention_yields_dont_know() {
        let a = synthesize_answer("q", &abstain(), QuestionType::SingleHop, 5);
        assert!(a.to_lowercase().contains("don't know"));
    }

    #[test]
    fn single_renders_the_one_memory() {
        let a = synthesize_answer(
            "where?",
            &memories(AnswerShapeWire::Singular, &["Berlin"]),
            QuestionType::SingleHop,
            5,
        );
        assert!(a.contains("Berlin"));
    }

    #[test]
    fn many_concatenates_top_k() {
        let a = synthesize_answer(
            "q",
            &memories(AnswerShapeWire::Set, &["Paris", "Berlin", "Rome"]),
            QuestionType::SingleHop,
            2,
        );
        assert!(a.contains("Paris"));
        assert!(a.contains("Berlin"));
        assert!(!a.contains("Rome"));
    }

    #[test]
    fn empty_is_dont_know() {
        let a = synthesize_answer(
            "q",
            &memories(AnswerShapeWire::Empty, &[]),
            QuestionType::SingleHop,
            5,
        );
        assert!(a.to_lowercase().contains("don't know"));
    }
}
