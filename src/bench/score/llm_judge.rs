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
//! [`LlmJudge::from_env`] returns `Ok(None)` for a valid model and the
//! runner uses the heuristic judge. Invalid configuration returns an error.
//! A failed call (or unparseable reply) falls back to the
//! heuristic for that one question and emits a one-time warning so
//! a credit-less / wrong key can't masquerade as LLM-judged.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use tracing::warn;

use crate::bench::core::outcome::{JudgeResult, SupportGrade, Verdict};
use crate::bench::score::judge::judge_answer_heuristic;
use crate::bench::score::judge_prompt::{
    verdict_type_guidance, JUDGE_PROMPT_VERSION, SUPPORT_PROMPT_TEMPLATE, VERDICT_PROMPT_TEMPLATE,
};
use crate::domain::QuestionType;
use crate::llm::{LlmClient, LlmClientConfigError, ProviderBinding};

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
    /// Build from the environment. A valid model without a provider key returns `Ok(None)`.
    /// The model is overridable via `BRAIN_EVAL_JUDGE_MODEL`.
    pub fn from_env() -> Result<Option<Self>, LlmClientConfigError> {
        Ok(LlmClient::from_env("BRAIN_EVAL_JUDGE_MODEL")?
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

    /// Grade one answer. Falls back to the heuristic judge on a failed call
    /// or an unparseable reply.
    pub async fn judge(
        &self,
        question_id: &str,
        qtype: QuestionType,
        question: &str,
        ground_truth: &str,
        system_answer: &str,
    ) -> JudgeResult {
        self.judge_with_fallback(question_id, qtype, question, ground_truth, system_answer)
            .await
            .0
    }

    /// Grade one answer and identify whether its verdict came from fallback.
    pub async fn judge_with_fallback(
        &self,
        question_id: &str,
        qtype: QuestionType,
        question: &str,
        ground_truth: &str,
        system_answer: &str,
    ) -> (JudgeResult, bool) {
        let prompt = render_verdict_prompt(qtype, question, ground_truth, system_answer);
        match self
            .client
            .complete_json(&prompt, MAX_TOKENS, verdict_schema())
            .await
        {
            Ok(out) => {
                // One figure, read once and used twice: the run-level
                // accumulator and this question's `grading_tokens` must be fed
                // the SAME value, or the run total stops reconciling with the
                // sum of its questions.
                //
                // Recorded before the reply is parsed: an unparseable verdict
                // was still generated and still billed, and that spend is
                // exactly the spend worth seeing.
                let tokens = out.usage.total();
                self.record_spend(tokens);
                if let Some(verdict) = parse_verdict(question_id, &out.text, tokens) {
                    (verdict, false)
                } else {
                    self.heuristic_fallbacks.fetch_add(1, Ordering::Relaxed);
                    self.warn_once("unparseable verdict reply");
                    // The grade is the heuristic's, but the COST is this call's:
                    // the model generated and billed a reply we could not read.
                    // Leaving the heuristic's `Some(0)` would report the
                    // question as free and lose the spend from the run total.
                    (
                        JudgeResult {
                            grading_tokens: tokens,
                            ..judge_answer_heuristic(
                                question_id,
                                qtype,
                                ground_truth,
                                system_answer,
                            )
                        },
                        true,
                    )
                }
            }
            Err(e) => {
                self.record_spend(None);
                self.heuristic_fallbacks.fetch_add(1, Ordering::Relaxed);
                self.warn_once(&e);
                // A failed call may still have been billed for a reply that
                // never arrived, so its cost is unknown — not the heuristic's
                // known zero.
                (
                    JudgeResult {
                        grading_tokens: None,
                        ..judge_answer_heuristic(question_id, qtype, ground_truth, system_answer)
                    },
                    true,
                )
            }
        }
    }

    /// How many `judge` calls fell back to the heuristic grader because the
    /// LLM call failed or returned an unparseable reply. A non-zero count
    /// means the run's accuracy is not fully LLM-judged.
    #[must_use]
    pub fn heuristic_fallback_count(&self) -> usize {
        self.heuristic_fallbacks.load(Ordering::Relaxed)
    }

    /// Fold one judge call's provider-reported spend in. `None` means the
    /// call's cost is unknown — never that it was free.
    fn record_spend(&self, tokens: Option<u64>) {
        match tokens {
            Some(n) => {
                self.tokens.fetch_add(n, Ordering::Relaxed);
                self.metered_calls.fetch_add(1, Ordering::Relaxed);
            }
            None => {
                self.unmetered_calls.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Harness-side tokens this grader spent over its whole lifetime — verdict
    /// and support calls together. `None` when the figure would be a floor
    /// rather than the bill: no call reported usage, or at least one call's cost
    /// is unknown. This is what answers "what did grading cost" and "did the
    /// judge get dearer at a larger `MAX_TOKENS`".
    ///
    /// # Reconciliation with the per-question figures
    ///
    /// Every call this accumulator counts is made inside one question's
    /// grading, and each hands its own cost back on
    /// [`JudgeResult::grading_tokens`] or [`SupportGrade::grading_tokens`]. So
    /// within a single report this total and the sum of its questions' grading
    /// costs are the same number, down to the `None`-absorbing rule both apply.
    ///
    /// They diverge on exactly one axis: **this figure is cumulative over the
    /// grader's lifetime, and a repeated run (`--repetitions N`) shares one
    /// grader across all N passes.** Report 2 would therefore read report 1's
    /// spend as its own. `BenchmarkMeta::judge_token_total` is consequently
    /// filled from the per-question sum of the pass being reported, which is
    /// the authoritative per-report figure; this method is the lifetime total,
    /// and the two agree only when the runner made a single pass. It stays
    /// because it is the grader's own view of what it spent — the one number
    /// that survives a run whose questions were never collected.
    #[must_use]
    pub fn judge_token_total(&self) -> Option<u64> {
        if self.unmetered_calls.load(Ordering::Relaxed) > 0
            || self.metered_calls.load(Ordering::Relaxed) == 0
        {
            return None;
        }
        Some(self.tokens.load(Ordering::Relaxed))
    }

    /// Answer-supporting context recall: does the *retrieved context*
    /// contain enough to derive the gold answer? This grades retrieval,
    /// not synthesis — separate from [`Self::judge`].
    ///
    /// The returned [`SupportGrade`] carries `supported: None` on a failed call
    /// or unparseable reply (so the caller records the question as unjudged
    /// rather than guessing) and emits a warning once, matching
    /// `judge`'s fallback honesty. An empty retrieved set short-circuits to
    /// `Some(false)`: nothing was retrieved, so nothing can support the answer
    /// — no reason to spend a judge call.
    ///
    /// The grade carries its own cost in every one of those cases, including
    /// the ones with no usable verdict. A billed-but-unreadable reply still
    /// spent money, and dropping that spend here is what used to make the
    /// support judge — roughly half of grading — invisible per question.
    pub async fn judge_support(
        &self,
        question: &str,
        ground_truth: &str,
        retrieved: &[String],
    ) -> SupportGrade {
        if retrieved.is_empty() {
            return SupportGrade {
                supported: Some(false),
                reasoning: "no memories retrieved".to_owned(),
                // No call was made, so this is a known zero.
                grading_tokens: Some(0),
            };
        }
        let prompt = render_support_prompt(question, ground_truth, retrieved);
        // `complete_json`, not `complete`: this reply is parsed as a
        // `{supported, reasoning}` object exactly like the verdict above,
        // so it needs the same structured-output constraint. Asking for
        // free text and then parsing JSON out of it is what made the
        // support judge the first thing to fall back to the heuristic.
        match self
            .client
            .complete_json(&prompt, MAX_TOKENS, support_schema())
            .await
        {
            Ok(out) => {
                let tokens = out.usage.total();
                self.record_spend(tokens);
                match parse_support(&out.text) {
                    Some(v) => SupportGrade {
                        supported: Some(v.supported),
                        reasoning: v.reasoning,
                        grading_tokens: tokens,
                    },
                    None => {
                        self.warn_once("unparseable support reply");
                        SupportGrade {
                            supported: None,
                            reasoning: String::new(),
                            grading_tokens: tokens,
                        }
                    }
                }
            }
            Err(e) => {
                self.record_spend(None);
                self.warn_once(&e);
                SupportGrade {
                    supported: None,
                    reasoning: String::new(),
                    // Possibly billed, amount unknowable — not zero.
                    grading_tokens: None,
                }
            }
        }
    }

    /// Surface the first judge failure with its error classification.
    fn warn_once(&self, error_kind: &str) {
        if !self.warned.swap(true, Ordering::Relaxed) {
            warn!(
                error_kind,
                "LLM judge failed, resulting in a heuristic verdict or an unjudged support grade"
            );
        }
    }
}

/// Render the pinned verdict template with this question's data. Kept as
/// plain replacement (not `format!`) so the hashed template in
/// [`crate::bench::score::judge_prompt`] is the single source of the wording.
fn render_verdict_prompt(
    qtype: QuestionType,
    question: &str,
    ground_truth: &str,
    system_answer: &str,
) -> String {
    VERDICT_PROMPT_TEMPLATE
        .replace("{type_guidance}", verdict_type_guidance(qtype))
        .replace("{category}", qtype.tag())
        .replace("{question}", question)
        .replace("{ground_truth}", ground_truth)
        .replace("{system_answer}", system_answer)
        // The template's JSON example uses literal `{{`/`}}`; un-escape
        // them now that no `format!` will.
        .replace("{{", "{")
        .replace("}}", "}")
}

/// Render the pinned support template. The retrieved memories are
/// numbered so the judge can reference them and so an empty line can't
/// blur two memories together.
fn render_support_prompt(question: &str, ground_truth: &str, retrieved: &[String]) -> String {
    let numbered = retrieved
        .iter()
        .enumerate()
        .map(|(i, m)| format!("[{}] {}", i + 1, m))
        .collect::<Vec<_>>()
        .join("\n");
    SUPPORT_PROMPT_TEMPLATE
        .replace("{question}", question)
        .replace("{ground_truth}", ground_truth)
        .replace("{retrieved}", &numbered)
        .replace("{{", "{")
        .replace("}}", "}")
}

/// A parsed support verdict: did the retrieved context support the gold
/// answer? What the model SAID, with no notion of what saying it cost — the
/// cost belongs to the call, not the reply, and rides on the
/// [`SupportGrade`] built around this.
#[derive(Debug, Clone)]
pub struct SupportVerdict {
    /// Whether the gold answer is derivable from the retrieved memories.
    pub supported: bool,
    /// One-line rationale from the judge.
    pub reasoning: String,
}

#[derive(serde::Deserialize)]
struct VerdictReply {
    /// Binary verdict from the category-aware judge.
    correct: bool,
    #[serde(default)]
    reasoning: String,
}

#[derive(serde::Deserialize)]
struct SupportReply {
    supported: bool,
    #[serde(default)]
    reasoning: String,
}

/// Parse a `{supported, reasoning}` object out of the model's reply.
/// Mirrors [`parse_verdict`]: tolerate surrounding prose by extracting
/// the first `{ .. }` span. `None` if no usable object is found.
fn parse_support(reply: &str) -> Option<SupportVerdict> {
    let start = reply.find('{')?;
    let end = reply.rfind('}')?;
    if end < start {
        return None;
    }
    let parsed: SupportReply = serde_json::from_str(&reply[start..=end]).ok()?;
    Some(SupportVerdict {
        supported: parsed.supported,
        reasoning: parsed.reasoning,
    })
}

/// Parse a binary `{reasoning, correct}` verdict out of the model's reply.
/// Tolerates surrounding prose by extracting the outermost `{ .. }` span.
/// `None` if no usable verdict is found. This judge is binary, so it only
/// ever yields `Correct` / `Incorrect` — `Partial` is reachable only by
/// other grading paths.
///
/// `tokens` is what the call that produced `reply` cost; it is threaded in
/// rather than looked up because the caller has already read it once for the
/// run-level accumulator, and reading it twice is how the two figures drift.
fn parse_verdict(question_id: &str, reply: &str, tokens: Option<u64>) -> Option<JudgeResult> {
    let start = reply.find('{')?;
    let end = reply.rfind('}')?;
    if end < start {
        return None;
    }
    let json = &reply[start..=end];
    let parsed: VerdictReply = serde_json::from_str(json).ok()?;
    let verdict = if parsed.correct {
        Verdict::Correct
    } else {
        Verdict::Incorrect
    };
    Some(JudgeResult {
        question_id: question_id.to_owned(),
        verdict,
        score: verdict.score(),
        reasoning: parsed.reasoning,
        grading_tokens: tokens,
    })
}

/// Judge tests and shared HTTP fixtures for judge and synthesis tests.
#[cfg(test)]
pub mod tests {
    use super::*;

    use std::io::Write;
    use std::sync::Mutex;
    use std::time::Duration;

    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

    use crate::llm::ValidatedModel;

    const FAKE_KEY: &str = "scoring-key-sentinel";
    /// Marker embedded in test replies to check that response content stays out of logs.
    pub const REPLY_SENTINEL: &str = "scoring-reply-sentinel";

    struct WarningWriter(Arc<Mutex<Vec<u8>>>);

    impl Write for WarningWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            Write::write(&mut *self.0.lock().unwrap(), bytes)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Run a scoring callback against a loopback OpenAI-compatible endpoint
    /// that serves one response with the supplied HTTP status and body.
    ///
    /// Returns the callback result and captured logs after checking that the
    /// logs contain neither the test API key nor the reply marker.
    pub async fn with_scoring_reply<T, F>(
        status: &str,
        body: &str,
        score: impl FnOnce(ProviderBinding) -> F,
    ) -> (T, String)
    where
        F: std::future::Future<Output = T>,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/proxy/v1", listener.local_addr().unwrap());
        let binding = ProviderBinding::new(
            ValidatedModel::parse("gpt-6.2-sol").unwrap(),
            &base,
            FAKE_KEY,
        )
        .unwrap();
        let logs = Arc::new(Mutex::new(Vec::new()));
        let writer_logs = Arc::clone(&logs);
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_max_level(tracing::Level::WARN)
            .with_writer(move || WarningWriter(Arc::clone(&writer_logs)))
            .finish();
        let _guard = tracing::subscriber::set_default(subscriber);
        let serve = async {
            let (socket, _) = listener.accept().await.unwrap();
            let mut stream = BufReader::new(socket);
            let mut line = String::new();
            stream.read_line(&mut line).await.unwrap();
            assert_eq!(line, "POST /proxy/v1/chat/completions HTTP/1.1\r\n");
            let mut length = None;
            let mut has_expected_auth = false;
            loop {
                line.clear();
                assert_ne!(stream.read_line(&mut line).await.unwrap(), 0);
                if line == "\r\n" {
                    break;
                }
                let (name, value) = line.split_once(':').unwrap();
                if name.eq_ignore_ascii_case("content-length") {
                    length = Some(value.trim().parse::<usize>().unwrap());
                }
                if name.eq_ignore_ascii_case("authorization") {
                    has_expected_auth = value.trim().strip_prefix("Bearer ") == Some(FAKE_KEY);
                }
            }
            assert!(has_expected_auth);
            stream
                .read_exact(&mut vec![0; length.unwrap()])
                .await
                .unwrap();
            let response = format!(
                "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            stream
                .get_mut()
                .write_all(response.as_bytes())
                .await
                .unwrap();
        };
        let (result, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(score(binding), serve)
        })
        .await
        .unwrap();
        let logs = String::from_utf8(logs.lock().unwrap().clone()).unwrap();
        assert!(!logs.contains(REPLY_SENTINEL));
        assert!(!logs.contains(FAKE_KEY));
        (result, logs)
    }

    #[tokio::test]
    async fn malformed_scoring_reply_is_classified_and_preserves_usage() {
        assert!(LlmJudge::from_binding(None).unwrap().is_none());
        let body = serde_json::json!({
            "choices": [{"message": {"content": REPLY_SENTINEL}}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3},
        })
        .to_string();
        let ((verdict, fallbacks), logs) =
            with_scoring_reply("200 OK", &body, |binding| async move {
                let judge = LlmJudge::from_binding(Some(&binding)).unwrap().unwrap();
                let verdict = judge
                    .judge("q", QuestionType::SingleHop, "Where?", "Berlin", "Berlin")
                    .await;
                (verdict, judge.heuristic_fallback_count())
            })
            .await;
        assert_eq!(verdict.verdict, Verdict::Correct);
        assert_eq!(verdict.grading_tokens, Some(5));
        assert_eq!(fallbacks, 1);
        assert!(logs.contains("unparseable verdict reply"));

        let (support, logs) = with_scoring_reply("200 OK", &body, |binding| async move {
            let judge = LlmJudge::from_binding(Some(&binding)).unwrap().unwrap();
            judge
                .judge_support("Where?", "Berlin", &["Berlin".to_owned()])
                .await
        })
        .await;
        assert_eq!(support.supported, None);
        assert_eq!(support.grading_tokens, Some(5));
        assert!(logs.contains("unparseable support reply"));
    }

    #[tokio::test]
    async fn provider_rejection_leaves_scoring_usage_unknown() {
        let body = serde_json::json!({"error": REPLY_SENTINEL}).to_string();
        let ((verdict, fallbacks), logs) =
            with_scoring_reply("401 Unauthorized", &body, |binding| async move {
                let judge = LlmJudge::from_binding(Some(&binding)).unwrap().unwrap();
                let verdict = judge
                    .judge("q", QuestionType::SingleHop, "Where?", "Berlin", "Berlin")
                    .await;
                (verdict, judge.heuristic_fallback_count())
            })
            .await;
        assert_eq!(verdict.verdict, Verdict::Correct);
        assert_eq!(verdict.grading_tokens, None);
        assert_eq!(fallbacks, 1);
        assert!(logs.contains("HTTP 401"));

        let (support, logs) = with_scoring_reply("401 Unauthorized", &body, |binding| async move {
            let judge = LlmJudge::from_binding(Some(&binding)).unwrap().unwrap();
            judge
                .judge_support("Where?", "Berlin", &["Berlin".to_owned()])
                .await
        })
        .await;
        assert_eq!(support.supported, None);
        assert_eq!(support.grading_tokens, None);
        assert!(logs.contains("HTTP 401"));
    }

    // Each case runs in its own process so it can exercise the production
    // environment readers without changing the test harness environment.
    #[test]
    fn evaluator_model_configuration() {
        use std::process::Command;

        const CASE: &str = "BRAIN_EVAL_MODEL_TEST_CASE";
        const TEST: &str = "bench::score::llm_judge::tests::evaluator_model_configuration";
        if let Ok(case) = std::env::var(CASE) {
            check_evaluator_model_configuration(&case);
            return;
        }

        for (case, judge, synth) in [
            ("judge", "gpt-5-2025-08-07", "gpt-6.2-sol"),
            ("synth", "gpt-6.2-sol", "gpt-4o-mini"),
            ("missing-key", "gpt-6.2-sol", "claude-sonnet-4-6"),
        ] {
            let output = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", TEST, "--nocapture"])
                .env(CASE, case)
                .env("BRAIN_EVAL_JUDGE_MODEL", judge)
                .env("BRAIN_EVAL_SYNTH_MODEL", synth)
                .env_remove("BRAIN__LLM__API_KEY")
                .env_remove("BRAIN__LLM__MODEL")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{case}: {stdout}{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }

    fn check_evaluator_model_configuration(case: &str) {
        use std::path::Path;

        use crate::bench::core::benchmark::{Benchmark, EvalError};
        use crate::bench::core::instance::EvalInstance;
        use crate::bench::datasets::smoke::SmokeBenchmark;
        use crate::bench::synthesize::LlmSynthesizer;
        use crate::bench::{Judge, RunConfig};
        use crate::engine::EvalRunner;
        use crate::engine::PreparedDataset;
        use crate::llm::ModelPolicyError;

        if case == "missing-key" {
            assert!(matches!(Judge::from_env(), Ok(Judge::Heuristic)));
            assert!(matches!(LlmSynthesizer::from_env(), Ok(None)));
            return;
        }

        let result = if case == "judge" {
            Judge::from_env().map(|_| ())
        } else {
            LlmSynthesizer::from_env().map(|_| ())
        };
        assert!(matches!(result, Err(LlmClientConfigError::Model(_))));

        struct UnreachableBenchmark;

        impl Benchmark for UnreachableBenchmark {
            fn id(&self) -> &'static str {
                panic!("invalid scoring setup must precede dataset work");
            }

            fn display_name(&self) -> &'static str {
                unreachable!()
            }

            fn url(&self) -> &'static str {
                unreachable!()
            }

            fn load(&self, _: &Path) -> Result<Vec<EvalInstance>, EvalError> {
                unreachable!()
            }

            fn requires_datasets_dir(&self) -> bool {
                false
            }
        }

        fn assert_model_error(
            result: Result<crate::bench::report::shape::BenchmarkReport, EvalError>,
        ) {
            let Err(EvalError::ScoringConfiguration(error)) = result else {
                panic!("expected invalid model configuration");
            };
            assert!(matches!(
                error.as_ref(),
                LlmClientConfigError::Model(ModelPolicyError::InvalidModel)
            ));
        }

        let config = RunConfig::default_for("127.0.0.1:9090".parse().unwrap());
        let prepared = PreparedDataset::load(&SmokeBenchmark, &config).unwrap();
        let runner = EvalRunner::new(config, Vec::new);
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(async {
                assert_model_error(runner.run(&UnreachableBenchmark).await);
                assert_model_error(runner.run_prepared(&UnreachableBenchmark, &prepared).await);
            });
    }

    #[test]
    fn parses_clean_json() {
        let r =
            parse_verdict("q1", r#"{"reasoning":"matches","correct":true}"#, Some(120)).unwrap();
        assert_eq!(r.verdict, Verdict::Correct);
        assert_eq!(r.reasoning, "matches");
        assert_eq!(r.question_id, "q1");
    }

    #[test]
    fn parses_json_wrapped_in_prose() {
        let reply =
            "Here is my grade:\n{\"reasoning\": \"missing date\", \"correct\": false}\nThanks.";
        let r = parse_verdict("q2", reply, Some(7)).unwrap();
        assert_eq!(r.verdict, Verdict::Incorrect);
        assert!(r.score.abs() < f64::EPSILON);
    }

    #[test]
    fn incorrect_maps_to_zero() {
        let r = parse_verdict("q3", r#"{"reasoning":"wrong","correct":false}"#, None).unwrap();
        assert_eq!(r.verdict, Verdict::Incorrect);
        assert!(r.score.abs() < f64::EPSILON);
    }

    #[test]
    fn unknown_or_garbage_is_none() {
        assert!(parse_verdict("q", "no json here", Some(10)).is_none());
        // Missing the required `correct` boolean.
        assert!(parse_verdict("q", r#"{"reasoning":"maybe"}"#, Some(10)).is_none());
        // Wrong type for `correct`.
        assert!(parse_verdict("q", r#"{"correct":"maybe"}"#, Some(10)).is_none());
    }

    #[test]
    fn missing_reasoning_defaults_empty() {
        let r = parse_verdict("q", r#"{"correct":true}"#, Some(0)).unwrap();
        assert_eq!(r.verdict, Verdict::Correct);
        assert_eq!(r.reasoning, "");
    }

    /// What an LLM-graded question cost is what its verdict call cost, and it
    /// survives the parse rather than being recoverable only from the run
    /// total.
    #[test]
    fn a_graded_verdict_carries_the_calls_cost() {
        let r = parse_verdict("q-cost", r#"{"reasoning":"ok","correct":true}"#, Some(1234))
            .expect("parse");
        assert_eq!(r.grading_tokens, Some(1234));
    }

    /// A metered call that genuinely cost nothing stays distinguishable from a
    /// call whose cost could not be read — the whole point of the three states.
    #[test]
    fn an_unreadable_verdict_cost_is_not_zero() {
        let measured = parse_verdict("q", r#"{"reasoning":"ok","correct":true}"#, Some(0));
        let unknown = parse_verdict("q", r#"{"reasoning":"ok","correct":true}"#, None);
        assert_eq!(measured.expect("parse").grading_tokens, Some(0));
        assert_eq!(unknown.expect("parse").grading_tokens, None);
    }

    #[test]
    fn parses_support_yes() {
        let r = parse_support(r#"{"supported": true, "reasoning": "memory [2] states it"}"#)
            .expect("parse");
        assert!(r.supported);
        assert_eq!(r.reasoning, "memory [2] states it");
    }

    #[test]
    fn parses_support_no_wrapped_in_prose() {
        let reply = "Verdict:\n{\"supported\": false, \"reasoning\": \"fact absent\"}\nDone.";
        let r = parse_support(reply).expect("parse");
        assert!(!r.supported);
    }

    #[test]
    fn support_garbage_is_none() {
        assert!(parse_support("no json").is_none());
        assert!(parse_support(r#"{"supported":"maybe"}"#).is_none());
    }

    #[test]
    fn verdict_template_renders_without_leftover_braces() {
        let p = render_verdict_prompt(QuestionType::Temporal, "Q?", "A", "B");
        assert!(p.contains("Question: Q?"));
        assert!(!p.contains("{{"));
        assert!(!p.contains("{question}"));
        assert!(!p.contains("{type_guidance}"));
        // Temporal guidance is spliced in.
        assert!(p.contains("off-by-one"));
        // A default type leaves no guidance block behind.
        let plain = render_verdict_prompt(QuestionType::SingleHop, "Q?", "A", "B");
        assert!(!plain.contains("{type_guidance}"));
        assert!(!plain.contains("Type-specific"));
    }

    #[test]
    fn support_template_numbers_memories() {
        let p = render_support_prompt("Q?", "A", &["mem one".into(), "mem two".into()]);
        assert!(p.contains("[1] mem one"));
        assert!(p.contains("[2] mem two"));
        assert!(!p.contains("{retrieved}"));
    }
}
