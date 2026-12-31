//! Grading calls: the verdict and support judges and the spend they record.

use std::sync::atomic::Ordering;

use tracing::warn;

use super::reply::{parse_support, parse_verdict, render_support_prompt, render_verdict_prompt};
use super::{support_schema, verdict_schema, LlmJudge, MAX_TOKENS};
use crate::bench::core::outcome::{JudgeResult, SupportGrade};
use crate::bench::score::judge::judge_answer_heuristic;
use crate::domain::QuestionType;

impl LlmJudge {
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
