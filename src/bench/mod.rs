//! Surface (A): per-question dataset benchmarking.
//!
//! Drives a benchmark dataset through the cognitive ops loop
//! (ENCODE → RECALL) over [`crate::client`], judges answers against
//! ground truth, and produces a `BenchmarkReport`.
//!
//! | Module        | Question it answers                              |
//! |---------------|---------------------------------------------------|
//! | [`core`]      | What types does eval revolve around?             |
//! | [`datasets`]  | Which benchmarks do we know how to load? (DMR, LongMemEval-S, LoCoMo, smoke, plus the compiled-in lexical/paraphrase/supersession/rule-execution stress sets) |
//! | [`score`]     | How do we score answers? (heuristic + `live-llm` judge, retrieval/latency/context-recall metrics) |
//! | [`report`]    | What does the output look like?                  |
//! | `config`, `space_manifest`, `synthesize`, `runner` | How does a run happen? (config, per-space probing, answer synthesis, orchestration) |

pub mod capability;
pub mod config;
pub mod core;
pub mod datasets;
pub mod lanes;
/// Staged per-stage want-vs-got probe — a benchmark-runner variant that
/// instruments each write/read stage instead of only aggregating accuracy.
pub mod probe;
pub mod report;
pub mod runner;
pub mod score;
pub mod space_manifest;
pub mod synthesize;

mod grading {
    use super::core::instance::QuestionType;
    use super::core::outcome::{JudgeResult, SupportGrade};
    use super::score::judge::judge_answer_heuristic;

    /// The answer-grading strategy — the LLM-as-judge when a `live-llm` build
    /// has a provider key, else the always-available [`judge_answer_heuristic`].
    ///
    /// A **closed set** of two strategies with an `async` grade step: the
    /// idiomatic Rust shape for that is an enum (static dispatch, native
    /// `async fn`) rather than a `dyn` trait object, which `async fn` can't
    /// back without an extra dependency. The `#[cfg(feature = "live-llm")]`
    /// juggling is confined to the variant and [`Judge::from_env`], so callers
    /// (the dataset [`crate::bench::runner`] and the [`crate::bench::probe`]
    /// staged probe) grade uniformly and never see the feature flag.
    ///
    /// The strategy is shared only by the benchmark module's descendants.
    pub enum Judge {
        /// Deterministic substring + token-overlap grader. Always available.
        Heuristic,
        /// LLM-as-judge. Only present in a `live-llm` build with a provider key.
        #[cfg(feature = "live-llm")]
        Llm(super::score::llm_judge::LlmJudge),
    }

    impl Judge {
        /// Validate the configured model and select the available grader.
        pub fn from_env() -> Result<Self, crate::llm::LlmClientConfigError> {
            #[cfg(feature = "live-llm")]
            if let Some(llm) = super::score::llm_judge::LlmJudge::from_env()? {
                return Ok(Self::Llm(llm));
            }
            #[cfg(not(feature = "live-llm"))]
            crate::llm::model_from_env("BRAIN_EVAL_JUDGE_MODEL")?;
            Ok(Self::Heuristic)
        }

        /// Keep the grading strategy and initialize per-pass state.
        pub fn for_pass(&self) -> Self {
            match self {
                Self::Heuristic => Self::Heuristic,
                #[cfg(feature = "live-llm")]
                Self::Llm(judge) => Self::Llm(judge.for_pass()),
            }
        }

        /// `llm:<provider>:<model>@<version>` when the LLM judge is active, else
        /// `"heuristic"` — the judge that actually ran.
        pub fn describe(&self) -> String {
            match self {
                Self::Heuristic => "heuristic".to_string(),
                #[cfg(feature = "live-llm")]
                Self::Llm(j) => j.describe(),
            }
        }

        /// Explicit sampling temperature sent by the active judge.
        pub fn request_temperature(&self) -> Option<f64> {
            match self {
                Self::Heuristic => None,
                #[cfg(feature = "live-llm")]
                Self::Llm(judge) => judge.request_temperature(),
            }
        }

        /// Grade one answer against the gold.
        pub async fn grade(
            &self,
            question_id: &str,
            qtype: QuestionType,
            question: &str,
            ground_truth: &str,
            system_answer: &str,
        ) -> JudgeResult {
            self.grade_with_fallback(question_id, qtype, question, ground_truth, system_answer)
                .await
                .0
        }

        /// Grade the answer and carry fallback provenance into the run journal.
        pub async fn grade_with_fallback(
            &self,
            question_id: &str,
            qtype: QuestionType,
            question: &str,
            ground_truth: &str,
            system_answer: &str,
        ) -> (JudgeResult, bool) {
            match self {
                Self::Heuristic => {
                    let _ = question; // the heuristic scores against gold alone
                    (
                        judge_answer_heuristic(question_id, qtype, ground_truth, system_answer),
                        false,
                    )
                }
                #[cfg(feature = "live-llm")]
                Self::Llm(j) => {
                    j.judge_with_fallback(question_id, qtype, question, ground_truth, system_answer)
                        .await
                }
            }
        }

        /// Answer-supporting context recall: does the retrieved context fully
        /// support the gold answer? `None` for the heuristic — that verdict needs
        /// the LLM, so a heuristic run leaves it unjudged rather than guessing.
        ///
        /// # Why the whole grade comes back, not just the verdict
        ///
        /// This used to return `(Option<bool>, String)` and drop everything else
        /// `LlmJudge::judge_support` knew — including what the call spent. The
        /// support judge is roughly half of grading spend, so flattening it here
        /// made that half reportable only as part of a run-level total, and made
        /// "what did raising the judge's `max_tokens` cost, and on which
        /// questions" unanswerable. [`SupportGrade`] carries the verdict, its
        /// rationale and its cost together, so no caller has to choose.
        pub async fn grade_support(
            &self,
            question: &str,
            ground_truth: &str,
            retrieved: &[String],
        ) -> SupportGrade {
            match self {
                Self::Heuristic => {
                    let _ = (question, ground_truth, retrieved);
                    SupportGrade::not_graded()
                }
                #[cfg(feature = "live-llm")]
                Self::Llm(j) => j.judge_support(question, ground_truth, retrieved).await,
            }
        }
    }
}

use grading::Judge;

pub use config::{ReporterKind, RunConfig};
pub use runner::{datasets_dir, DatasetsDir, EvalRunner, DATASETS_DIR_VAR};
pub use synthesize::synthesize_answer;
