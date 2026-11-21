//! `BenchmarkReport` — the assembled output of a single benchmark run.
//!
//! `EvalRunner::run` returns one of these and hands it to the configured
//! reporters. The shape is deliberately stable and `serde`-able so the
//! JSON sidecar is easy for CI to consume.

use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::bench::config::{EvalArm, IngestWaitMode, PipelineCodeProvenance, RepeatScope};
use crate::bench::core::outcome::QuestionResult;
use crate::bench::report::category::{aggregate_categories, CategoryMetrics};
use crate::bench::report::run_report::{DrainBarrierStats, ExtractionHealth};
use crate::bench::score::judge_prompt::{
    judge_prompt_sha256, JUDGE_PROMPT_VERSION, JUDGE_TEMPERATURE,
};
use crate::bench::score::metrics::EvalMetrics;
use crate::bench::score::metrics::SignalMetric;
use crate::bench::score::stats::{StabilityReport, StageLatencyStats};

/// Full report — metadata + metrics + competitor table + per-question
/// results.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    /// Metadata about the run itself (date, benchmark id, judge type).
    pub meta: BenchmarkMeta,
    /// Aggregated metrics.
    pub metrics: EvalMetrics,
    /// Accuracy and coverage grouped by the dataset's native category.
    /// `None` means the benchmark does not tag questions with categories.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_category: Option<Vec<CategoryMetrics>>,
    /// Questions whose dataset row had no native category tag.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub uncategorized_count: usize,
    /// Optional comparison table of published competitor scores.
    /// Empty when we don't have public numbers for the benchmark.
    pub competitors: Vec<CompetitorRow>,
    /// One row per question — the full per-question detail for the
    /// JSON sidecar.
    pub per_question: Vec<QuestionResult>,
    /// Aggregate results for the retrieval control arms that ran.
    #[serde(default)]
    pub arms: Vec<ArmReport>,
    /// Repeat-and-agree details for every published figure.
    #[serde(default)]
    pub stability: Option<StabilityReport>,
    /// Per-encode server stage timing and terminal health.
    #[serde(default)]
    pub write_stage_latency: Vec<StageLatencyStats>,
    /// The protocol fields needed to judge whether this run is comparable.
    pub comparability: Comparability,
    /// Whether the write path was proven settled before any read ran.
    ///
    /// Promoted here from [`crate::bench::report::run_report::WriteReport`]
    /// because it bounds what every accuracy figure in this struct means: a
    /// read issued while extraction was still draining saw part of the
    /// corpus, so the accuracy is a floor rather than a measurement. A
    /// summary that omits it leaves the one caveat that matters in a sidecar
    /// file nobody opens.
    ///
    /// `None` means no wait was attempted: a run that did no ingest, or one
    /// configured with no metrics address to scrape.
    ///
    /// `Some` does not imply the counters inside were observed — but the type
    /// now says which. The two counters are `Option`, `None` until a scrape
    /// succeeds, and `verdict` names the reason the wait ended, so a
    /// configured-but-unreachable endpoint reads as `NeverScraped` with no
    /// counters rather than as `flushed: false` beside two zeros. Read the
    /// verdict, not the numbers: an absent count and a count of zero were
    /// indistinguishable until that field existed, and prose in the text
    /// report was the only thing separating them.
    ///
    /// `verdict` is itself `Option` for one reason: artifacts written before
    /// it existed deserialise with it absent, and that must read as "not
    /// recorded" rather than fail the parse.
    pub drain: Option<DrainBarrierStats>,
    /// What the extractor tiers did with the ingested corpus.
    ///
    /// Promoted for the same reason as [`Self::drain`]: `dropped` and
    /// `tier_failed` say how much of the corpus never became retrievable
    /// graph, which caps recall independently of the read path. `None` on a
    /// read-only run.
    pub extraction: Option<ExtractionHealth>,
}

impl BenchmarkReport {
    /// Bundle the pieces into a report. No I/O.
    #[must_use]
    pub fn build(
        meta: BenchmarkMeta,
        metrics: EvalMetrics,
        competitors: Vec<CompetitorRow>,
        per_question: Vec<QuestionResult>,
        arms: Vec<ArmReport>,
    ) -> Self {
        let mut comparability = Comparability::from_meta(&meta);
        if meta.task_completeness.ingest_failed_conversations > 0 {
            comparability.verdict = format!(
                "{}; not publishable: {} conversation(s) failed ingest",
                comparability.verdict, meta.task_completeness.ingest_failed_conversations
            );
        }
        if meta.task_completeness.incomplete_derivation > 0 {
            comparability.verdict = format!(
                "{}; not clean: {} fresh memor{} lack successful HyPE derivation",
                comparability.verdict,
                meta.task_completeness.incomplete_derivation,
                if meta.task_completeness.incomplete_derivation == 1 {
                    "y"
                } else {
                    "ies"
                }
            );
        }
        let per_category =
            aggregate_categories(&per_question, &meta.question_counts.by_dataset_category);
        let uncategorized_count = if per_category.is_some() {
            per_question
                .iter()
                .filter(|result| result.dataset_category.is_none())
                .count()
        } else {
            0
        };
        Self {
            meta,
            metrics,
            per_category,
            uncategorized_count,
            competitors,
            per_question,
            arms,
            stability: None,
            write_stage_latency: Vec::new(),
            comparability,
            // Both are filled by the runner after `build`, from the values it
            // already collected for the run-report sidecar.
            drain: None,
            extraction: None,
        }
    }

    /// Whether the report contains a figure that must not be quoted.
    #[must_use]
    pub fn is_unstable(&self) -> bool {
        self.stability
            .as_ref()
            .is_some_and(StabilityReport::is_unstable)
    }

    /// Whether this run's protocol permits its figures being set beside
    /// another run's.
    ///
    /// The decision form of [`Comparability::verdict`], which states the same
    /// conditions as prose for a reader. A renderer deciding whether to warn
    /// reads this; what it prints is the verdict.
    ///
    /// Answered from [`Self::meta`] rather than from [`Self::comparability`]:
    /// two of the conditions — the question cap and the count of answers that
    /// fell back to the heuristic judge — are recorded only on the metadata,
    /// so the comparability block cannot reach the same verdict it carries.
    #[must_use]
    pub fn is_cross_comparable(&self) -> bool {
        is_cross_comparable(ComparabilityInputs::from_meta(&self.meta))
    }

    /// Whether this run may be published and set beside another.
    ///
    /// [`TaskCompleteness::meets_publication_bar`] answers only "did every
    /// task run": it is derived from the question ids, before the runner
    /// assigns [`Self::drain`], so it cannot see the write path. An unsettled
    /// drain is the other half of the bar. A barrier that found the
    /// write-path queues non-empty for its whole cap is evidence about the
    /// reads even though it ran after them — queue depth only falls once
    /// writing stops, so the queues were non-empty while the questions were
    /// being answered, and every accuracy figure is a floor. A floor is not
    /// comparable with a measurement.
    ///
    /// Both July 2026 ingest runs were in that state and cleared the old
    /// bar, while the read-only runs taken off that corpus carry no drain at
    /// all — which is why the unsettled ingest left no trace in the figures
    /// people quoted.
    #[must_use]
    pub fn meets_publication_bar(&self) -> bool {
        self.meta.task_completeness.meets_publication_bar && self.drain_settled()
    }

    /// `false` only when a drain verdict exists and says the write path was
    /// not settled.
    ///
    /// A run that did no ingest carries `None` and is not charged for a write
    /// it never made; what bounds such a run is the corpus manifest's own
    /// caveats ([`BenchmarkMeta::corpus_caveats`]), not this flag.
    #[must_use]
    pub fn drain_settled(&self) -> bool {
        self.drain.as_ref().is_none_or(|drain| drain.flushed)
    }
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

/// Aggregate score and per-capability brackets for one retrieval arm.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmReport {
    /// Arm identity (`measured`, `none`, `oracle`, or `shuffled`).
    pub arm: EvalArm,
    /// The ordinary aggregate metrics for this arm.
    pub metrics: EvalMetrics,
    /// Per-capability floor/measured/ceiling presentation data.
    #[serde(default)]
    pub brackets: Vec<CapabilityBracket>,
}

/// The score bracket for one capability axis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapabilityBracket {
    /// Which of the seven memory axes this bracket describes.
    pub capability: crate::bench::capability::Capability,
    /// The metric used for all values in this bracket.
    pub metric: Option<CapabilityBracketMetric>,
    /// The no-memory score: what the run achieves when retrieval returns nothing, and thus the dataset-contamination reading. `None` when that arm did not run or the metric was unavailable; it must never be treated as zero.
    pub floor: Option<f64>,
    /// The real score from live retrieval.
    pub measured: Option<f64>,
    /// The oracle-arm score, where retrieval is handed the gold evidence; it bounds what better retrieval could ever buy on this axis. `None` when that arm did not run.
    pub ceiling: Option<f64>,
    /// Where `measured` sits between `floor` and `ceiling`, as a fraction. `None` when either bound is missing because the fraction is undefined without both.
    pub position: Option<f64>,
    /// Whether the measured score failed to clear the no-memory floor, meaning memory contributed nothing on this axis. This is the report's most important single signal.
    pub at_or_below_floor: bool,
}

/// Metric used to compare the control arms on a capability axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityBracketMetric {
    /// Accuracy from judged answers.
    Accuracy,
    /// Lexical retrieval Recall@1 from the ranked memories.
    RetrievalRecallAt1,
}

/// Whether the measured score has failed to clear the no-memory floor.
#[must_use]
pub const fn measured_at_or_below_floor(measured: f64, floor: f64) -> bool {
    measured <= floor
}

#[cfg(test)]
mod bracket_tests {
    use super::{measured_at_or_below_floor, BenchmarkMeta, Comparability};

    #[test]
    fn measured_at_or_below_floor_is_flagged() {
        assert!(measured_at_or_below_floor(0.4, 0.4));
        assert!(measured_at_or_below_floor(0.2, 0.4));
        assert!(!measured_at_or_below_floor(0.5, 0.4));
    }

    #[test]
    fn comparability_records_the_applied_top_k() {
        let meta =
            BenchmarkMeta::new("test", "Test", "", "heuristic", 0).with_repeat_and_top_k(1, 100);
        assert_eq!(Comparability::from_meta(&meta).top_k, 100);
    }
}

/// Run metadata. Stable shape; downstream dashboards parse this.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkMeta {
    /// Stable id: `"dmr"`, `"longmemeval-s"`, etc.
    pub benchmark_id: String,
    /// Display name for reports.
    pub benchmark_name: String,
    /// Paper / dataset URL.
    pub benchmark_url: String,
    /// Retrieval metric carrying the benchmark's primary signal.
    #[serde(default = "default_signal_metric")]
    pub signal_metric: SignalMetric,
    /// `"heuristic"` or `"llm:<provider>:<model>@<prompt-version>"`.
    pub judge_type: String,
    /// The judge model that actually graded the run (e.g.
    /// `"anthropic:claude-haiku-4-5"`), or `"heuristic"` on a heuristic
    /// run. Pulled out of `judge_type` so dashboards don't have to parse.
    pub judge_model: String,
    /// Judge prompt version — bumped on any wording change.
    pub judge_prompt_version: String,
    /// Hex sha256 of the rendered judge templates. Recorded so a silent
    /// prompt edit (even one that forgets to bump the version) is
    /// detectable by hash mismatch across runs.
    pub judge_prompt_sha256: String,
    /// Judge sampling temperature (0 = deterministic). Recorded so a run
    /// can't quietly turn up sampling and claim the same methodology.
    pub judge_temperature: f64,
    /// How many questions the LLM judge silently graded with the heuristic
    /// fallback (failed call / unparseable reply). Non-zero means the run
    /// is NOT fully LLM-judged even when `judge_type` says `llm:...`.
    #[serde(default)]
    pub judge_heuristic_fallbacks: usize,
    /// Provider-reported tokens the judge spent grading this run — verdict
    /// and support calls together.
    ///
    /// Run-level, not per question, and not divisible into one: neither
    /// grading entry point hands its usage back to the caller, so the only
    /// honest granularity is the whole run. `None` when the figure would be a
    /// floor rather than the bill — no call reported usage, or at least one
    /// call's cost is unknown — which is the rule
    /// `LlmJudge::judge_token_total` applies at the source. The runner fills
    /// it from there.
    ///
    /// Harness spend, not store spend: it never belongs in the token figures
    /// under [`crate::bench::score::metrics::TokenStats`], which are what
    /// Brain itself cost.
    #[serde(default)]
    pub judge_token_total: Option<u64>,
    /// What the corpus this run read was built by, when the run did not build
    /// it — `SpaceManifest::reuse_caveats`, carried here so a read-only run
    /// states the caveats of an ingest it never performed.
    ///
    /// Empty on a run that did its own ingest (its own `drain` and
    /// `extraction` bound it instead) and on one with no manifest. The runner
    /// fills it; until it does, a read-only report simply says nothing here,
    /// which is the same gap, not a claim.
    #[serde(default)]
    pub corpus_caveats: Vec<String>,
    /// Run start time, as Unix nanos. Reports format this for humans.
    pub run_started_unix_nanos: u128,
    /// How many instances were loaded.
    pub instance_count: usize,
    /// Question-count cap, if any.
    #[serde(default)]
    pub max_questions: Option<usize>,
    /// Build identifier reported by the measured Brain server handshake.
    #[serde(default = "default_server_version")]
    pub server_version: String,
    /// brain-eval's own crate version, kept separate from the measured server.
    #[serde(default = "default_brain_eval_version")]
    pub brain_eval_version: String,
    /// Number of instances loaded before filters and caps, when known.
    #[serde(default)]
    pub full_instance_count: Option<usize>,
    /// How many conversations the runner drove at once
    /// (`BRAIN_EVAL_CONCURRENCY`; `1` is strictly sequential).
    ///
    /// Recorded for the same reason as the judge temperature: it changes
    /// what the numbers MEAN. The read/write latencies in this report are
    /// measured under exactly this much concurrent load, so a run at 16 and
    /// a run at 1 are not comparable on latency even though they are
    /// directly comparable on accuracy — the former includes whatever
    /// queueing the client induced. Without it in the meta, a faster report
    /// is indistinguishable from a more aggressive one.
    #[serde(default = "default_meta_concurrency")]
    pub concurrency: usize,
    /// ENCODE completion policy used by benchmark ingest.
    #[serde(default = "default_ingest_wait")]
    pub ingest_wait: IngestWaitMode,
    /// Scope used for repeated stability observations.
    #[serde(default)]
    pub repeat_scope: RepeatScope,
    /// Number of stability repetitions requested for this run.
    #[serde(default = "default_meta_repetitions")]
    pub repetitions: usize,
    /// RECALL result cap used as top-k.
    #[serde(default)]
    pub top_k: u32,
    /// Whether the run skipped answer judging and measured retrieval only.
    #[serde(default)]
    pub retrieval_only: bool,
    /// Whether the binary was built with debug assertions.
    #[serde(default = "default_build_profile")]
    pub build_profile: String,
    /// Exact dataset files or deterministic generated-corpus bytes evaluated.
    #[serde(default)]
    pub dataset_bundles: Vec<DatasetBundle>,
    /// Counts needed to compare coverage and category composition.
    #[serde(default)]
    pub question_counts: QuestionCounts,
    /// Repository identity and working-tree reproducibility state.
    #[serde(default)]
    pub pipeline_code: PipelineCodeProvenance,
    /// Context-window contract observed by the answer path.
    #[serde(default)]
    pub context_budget: ContextBudget,
    /// Request-level contract violations, including returned sets over top-k.
    #[serde(default)]
    pub contract_errors: ContractEvidence,
    /// Failed, missing, and duplicated task counts.
    #[serde(default)]
    pub task_completeness: TaskCompleteness,
}

/// Hash and byte size for one loaded dataset bundle.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DatasetBundle {
    /// Dataset-relative or generated-corpus label.
    pub path: String,
    /// Exact byte length hashed.
    pub size_bytes: u64,
    /// SHA-256 over the bytes used to define the corpus.
    pub sha256: String,
}

/// Total and grouped question counts from the loader.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct QuestionCounts {
    /// Total loaded instances before execution filtering.
    pub total_instances: usize,
    /// Counts by normalized question type.
    pub by_question_type: std::collections::BTreeMap<String, usize>,
    /// Dataset-native category counts, when available.
    pub by_dataset_category: std::collections::BTreeMap<String, usize>,
}

/// The answer context budget and whether candidate trimming occurred.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextBudget {
    /// Input tokens available after output and safety reservations.
    pub input_tokens: u32,
    /// Number of requests whose candidates were trimmed.
    pub requests_trimmed: usize,
    /// Number of retrieved candidates dropped by trimming.
    pub candidates_dropped: usize,
    /// Explicitly says whether this harness performs candidate trimming.
    pub trimming_applied: bool,
}

impl Default for ContextBudget {
    fn default() -> Self {
        Self {
            input_tokens: crate::bench::config::ANSWER_INPUT_BUDGET_TOKENS,
            requests_trimmed: 0,
            candidates_dropped: 0,
            trimming_applied: false,
        }
    }
}

/// Evidence for request contract validation.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ContractEvidence {
    /// Requests returning more memories than the configured top-k.
    pub top_k_violations: usize,
    /// All contract errors, including top-k violations.
    pub total_errors: usize,
}

/// Whether the run completed the fixed task set.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TaskCompleteness {
    /// Tasks that failed during ingest or retrieval.
    pub failed: usize,
    /// Expected tasks with no result record.
    pub missing: usize,
    /// Tasks represented more than once.
    pub duplicated: usize,
    /// Conversations whose ENCODE phase failed before any read could be judged.
    #[serde(default)]
    pub ingest_failed_conversations: usize,
    /// Fresh memories whose HyPE derivation did not complete successfully.
    /// This is incomplete benchmark derivation, not a task execution failure.
    #[serde(default)]
    pub incomplete_derivation: usize,
    /// Fresh memories with an explicitly failed HyPE derivation.
    #[serde(default)]
    pub incomplete_derivation_failed: usize,
    /// Fresh memories whose HyPE derivation timed out after remaining live.
    #[serde(default)]
    pub incomplete_derivation_timed_out: usize,
    /// Fresh memories whose HyPE completion was never observed.
    #[serde(default)]
    pub incomplete_derivation_unobserved: usize,
    /// First ingest failure detail, when one was recorded.
    #[serde(default)]
    pub ingest_failure_cause: Option<String>,
    /// False when a task, ingest, or genuinely incomplete derivation blocks publication.
    pub meets_publication_bar: bool,
}

/// Check the response contract without truncating the returned rank list.
#[must_use]
pub fn top_k_violation(returned: usize, top_k: u32) -> bool {
    returned > top_k as usize
}

/// Derive task completeness from the expected ids and recorded results.
#[must_use]
pub fn task_completeness(expected: &[String], results: &[QuestionResult]) -> TaskCompleteness {
    let mut seen = std::collections::BTreeMap::<&str, usize>::new();
    let mut failed = 0;
    for result in results {
        *seen.entry(result.question_id.as_str()).or_insert(0) += 1;
        if result.ingestion_failed || result.retrieval_failed {
            failed += 1;
        }
    }
    let missing = expected
        .iter()
        .filter(|id| !seen.contains_key(id.as_str()))
        .count();
    let duplicated = seen.values().filter(|count| **count > 1).count();
    TaskCompleteness {
        failed,
        missing,
        duplicated,
        ingest_failed_conversations: 0,
        incomplete_derivation: 0,
        incomplete_derivation_failed: 0,
        incomplete_derivation_timed_out: 0,
        incomplete_derivation_unobserved: 0,
        ingest_failure_cause: None,
        meets_publication_bar: failed == 0
            && missing == 0
            && duplicated == 0
            && results.len() == expected.len(),
    }
}

#[cfg(test)]
mod comparability_evidence_tests {
    use super::{task_completeness, top_k_violation};
    use crate::bench::core::instance::QuestionType;
    use crate::bench::core::outcome::{AnswerKind, QuestionResult, Verdict};

    fn result(id: &str, failed: bool) -> QuestionResult {
        QuestionResult {
            question_id: id.to_owned(),
            dataset_category: None,
            question_type: QuestionType::SingleHop,
            question: String::new(),
            ground_truth: String::new(),
            system_answer: String::new(),
            answer_kind: AnswerKind::None,
            verdict: Verdict::NotJudged,
            score: 0.0,
            write_latency_ms: 0,
            read_latency_ms: 0,
            tokens_write: 0,
            tokens_read: 0,
            synth_tokens: None,
            memories_retrieved: 0,
            retrieved_memory_contents: Vec::new(),
            judge_reasoning: String::new(),
            context_supported: None,
            context_support_reasoning: String::new(),
            ingestion_failed: failed,
            retrieval_failed: false,
            write_attempted: 0,
            write_stored: 0,
            write_deduplicated: 0,
        }
    }

    #[test]
    fn oversized_returned_set_is_a_contract_error() {
        assert!(top_k_violation(101, 100));
    }

    #[test]
    fn failed_task_removes_publication_bar() {
        let evidence = task_completeness(&["q1".into()], &[result("q1", true)]);
        assert_eq!(evidence.failed, 1);
        assert!(!evidence.meets_publication_bar);
    }
}

/// Older reports predate the field; they were all strictly sequential.
fn default_meta_concurrency() -> usize {
    1
}

fn default_ingest_wait() -> IngestWaitMode {
    IngestWaitMode::Derived
}

fn default_meta_repetitions() -> usize {
    1
}

fn default_build_profile() -> String {
    "release".to_owned()
}

fn default_server_version() -> String {
    "unknown (server build was not recorded)".to_owned()
}

fn default_brain_eval_version() -> String {
    env!("CARGO_PKG_VERSION").to_owned()
}

fn default_signal_metric() -> SignalMetric {
    SignalMetric::ContextRecall
}

impl BenchmarkMeta {
    /// Build a fresh meta block. `run_started_unix_nanos` is filled
    /// from the wall clock; pass `instance_count` from the loaded
    /// dataset.
    #[must_use]
    pub fn new(
        benchmark_id: &str,
        benchmark_name: &str,
        benchmark_url: &str,
        judge_type: &str,
        instance_count: usize,
    ) -> Self {
        let run_started_unix_nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        // `judge_type` is `"heuristic"` or `"llm:<provider>:<model>@<ver>"`.
        // The model is the middle: strip the `llm:` prefix and the
        // `@<ver>` suffix; a heuristic run reports `"heuristic"`.
        let judge_model = judge_type.strip_prefix("llm:").map_or_else(
            || judge_type.to_owned(),
            |rest| rest.split('@').next().unwrap_or(rest).to_owned(),
        );
        Self {
            benchmark_id: benchmark_id.to_owned(),
            benchmark_name: benchmark_name.to_owned(),
            benchmark_url: benchmark_url.to_owned(),
            signal_metric: SignalMetric::ContextRecall,
            judge_type: judge_type.to_owned(),
            judge_model,
            judge_prompt_version: JUDGE_PROMPT_VERSION.to_owned(),
            judge_prompt_sha256: judge_prompt_sha256(),
            judge_temperature: JUDGE_TEMPERATURE,
            judge_heuristic_fallbacks: 0,
            judge_token_total: None,
            corpus_caveats: Vec::new(),
            run_started_unix_nanos,
            instance_count,
            max_questions: None,
            server_version: "unknown (server handshake did not provide a build identifier)"
                .to_owned(),
            brain_eval_version: env!("CARGO_PKG_VERSION").to_owned(),
            full_instance_count: None,
            // Defaults to sequential; the runner stamps the real value via
            // `with_concurrency` once its config is known.
            concurrency: 1,
            ingest_wait: IngestWaitMode::Derived,
            repeat_scope: RepeatScope::Read,
            repetitions: 1,
            top_k: 0,
            retrieval_only: false,
            build_profile: if cfg!(debug_assertions) {
                "debug".to_owned()
            } else {
                "release".to_owned()
            },
            dataset_bundles: Vec::new(),
            question_counts: QuestionCounts::default(),
            pipeline_code: PipelineCodeProvenance::default(),
            context_budget: ContextBudget::default(),
            contract_errors: ContractEvidence::default(),
            task_completeness: TaskCompleteness::default(),
        }
    }

    /// Stamp the concurrency this run actually used.
    #[must_use]
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = concurrency;
        self
    }

    /// Record the full loaded benchmark size before run filters and caps.
    #[must_use]
    pub fn with_full_instance_count(mut self, count: usize) -> Self {
        self.full_instance_count = Some(count);
        self
    }

    /// Record the configured question-count cap.
    #[must_use]
    pub fn with_max_questions(mut self, max_questions: Option<usize>) -> Self {
        self.max_questions = max_questions;
        self
    }

    /// Record the server build identifier from the live handshake.
    #[must_use]
    pub fn with_server_version(mut self, version: Option<String>) -> Self {
        if let Some(version) = version {
            if !version.trim().is_empty() {
                self.server_version = version;
            }
        }
        self
    }

    /// Record the configured repetition and retrieval cap values.
    #[must_use]
    pub fn with_repeat_and_top_k(mut self, repetitions: usize, top_k: u32) -> Self {
        self.repetitions = repetitions;
        self.top_k = top_k;
        self
    }

    /// Record the benchmark-declared retrieval signal.
    #[must_use]
    pub fn with_signal_metric(mut self, signal_metric: SignalMetric) -> Self {
        self.signal_metric = signal_metric;
        self
    }

    /// Record that the run measured retrieval without answer judging.
    #[must_use]
    pub fn with_retrieval_only(mut self, retrieval_only: bool) -> Self {
        self.retrieval_only = retrieval_only;
        self
    }
}

/// The protocol and execution fields required to compare two runs.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Comparability {
    /// Dataset / benchmark identifier.
    pub dataset_id: String,
    /// Number of evaluated instances.
    pub instance_count: usize,
    /// Full loaded benchmark size, when the loader supplied it.
    pub full_instance_count: Option<usize>,
    /// Evaluated fraction of the full benchmark, when known.
    pub coverage_fraction: Option<f64>,
    /// Judge protocol and model.
    pub judge_type: String,
    /// Whether answer judging was skipped.
    pub retrieval_only: bool,
    /// Judge model, or the heuristic label.
    pub judge_model: String,
    /// `debug` or `release`.
    pub build_profile: String,
    /// ENCODE completion policy.
    pub ingest_wait: IngestWaitMode,
    /// Concurrent conversations in flight.
    pub concurrency: usize,
    /// RECALL cap used as top-k.
    pub top_k: u32,
    /// Retrieval metric declared as the benchmark's primary signal.
    #[serde(default = "default_signal_metric")]
    pub signal_metric: SignalMetric,
    /// Repeat scope.
    pub repeat_scope: RepeatScope,
    /// Number of times the run was repeated under this scope.
    pub repetitions: usize,
    /// Plain-language comparability verdict.
    pub verdict: String,
    /// Plain-language limit on what can be compared with the public leaderboard.
    pub leaderboard_limit: String,
    /// Known protocol mismatches with external leaderboard runs.
    #[serde(default)]
    pub compliance_notes: Vec<String>,
}

impl Comparability {
    /// Build the comparable-run block from the stable metadata.
    #[must_use]
    pub fn from_meta(meta: &BenchmarkMeta) -> Self {
        let coverage_fraction = meta
            .full_instance_count
            .filter(|full| *full > 0)
            .map(|full| meta.instance_count as f64 / full as f64);
        let inputs = ComparabilityInputs::from_meta(meta);
        let comparable = is_cross_comparable(inputs);
        let verdict = comparability_verdict(comparable, inputs);
        Self {
            dataset_id: meta.benchmark_id.clone(),
            instance_count: meta.instance_count,
            full_instance_count: meta.full_instance_count,
            coverage_fraction,
            judge_type: meta.judge_type.clone(),
            retrieval_only: meta.retrieval_only,
            judge_model: meta.judge_model.clone(),
            build_profile: meta.build_profile.clone(),
            ingest_wait: meta.ingest_wait,
            concurrency: meta.concurrency,
            top_k: meta.top_k,
            signal_metric: meta.signal_metric,
            repeat_scope: meta.repeat_scope,
            repetitions: meta.repetitions,
            verdict,
            leaderboard_limit: "The leaderboard's Overall weighting, denominator rules, judge settings, rubric, and capability derivation are undisclosed. Per-dataset metrics can be compared only under a stated protocol; overall and per-capability figures here are our aggregation, not a leaderboard-comparable score.".to_owned(),
            compliance_notes: vec!["Open-source leaderboard runs mandate text-embedding-v4; this stack uses local bge-small-en-v1.5 embeddings.".to_owned()],
        }
    }
}

#[derive(Clone, Copy)]
struct ComparabilityInputs<'a> {
    judge_type: &'a str,
    judge_heuristic_fallbacks: usize,
    retrieval_only: bool,
    build_profile: &'a str,
    ingest_wait: IngestWaitMode,
    max_questions: Option<usize>,
    repeat_scope: RepeatScope,
    repetitions: usize,
}

impl<'a> ComparabilityInputs<'a> {
    /// The protocol conditions of a run, read off its metadata. Every
    /// condition the comparability gate weighs is recorded there.
    fn from_meta(meta: &'a BenchmarkMeta) -> Self {
        Self {
            judge_type: &meta.judge_type,
            judge_heuristic_fallbacks: meta.judge_heuristic_fallbacks,
            retrieval_only: meta.retrieval_only,
            build_profile: &meta.build_profile,
            ingest_wait: meta.ingest_wait,
            max_questions: meta.max_questions,
            repeat_scope: meta.repeat_scope,
            repetitions: meta.repetitions,
        }
    }
}

fn is_cross_comparable(input: ComparabilityInputs<'_>) -> bool {
    !input.retrieval_only
        && input.judge_type.starts_with("llm:")
        && input.judge_heuristic_fallbacks == 0
        && input.build_profile == "release"
        && input.ingest_wait == IngestWaitMode::Derived
        && input.max_questions.is_none()
        && input.repeat_scope == RepeatScope::Full
        // The scope is what the operator ASKED for; the count is what was
        // run. `BRAIN_EVAL_REPEAT_SCOPE=full BRAIN_EVAL_REPETITIONS=1`
        // satisfies the scope and produces no stability block at all, so
        // without this the verdict claimed "full repeat scope" over a single
        // unrepeated observation.
        && input.repetitions > 1
}

fn comparability_verdict(comparable: bool, input: ComparabilityInputs<'_>) -> String {
    if comparable {
        return "cross-comparable: LLM judge, release build, derived ingest, uncapped benchmark, and full repeat scope".to_owned();
    }

    let mut reasons = Vec::new();
    if input.retrieval_only {
        reasons.push("retrieval-only");
    }
    if input.judge_type == "heuristic" || input.judge_heuristic_fallbacks > 0 {
        reasons.push("heuristic judge");
    }
    if input.max_questions.is_some() {
        reasons.push("question-capped");
    }
    if input.build_profile != "release" {
        reasons.push("debug build");
    }
    if input.ingest_wait != IngestWaitMode::Derived {
        reasons.push("ack ingest");
    }
    if input.repeat_scope != RepeatScope::Full {
        reasons.push("read-scope");
    }
    if input.repeat_scope == RepeatScope::Full && input.repetitions < 2 {
        reasons.push("unrepeated");
    }
    format!(
        "canary: {}; not cross-comparable and must not be quoted against published numbers",
        reasons.join(", ")
    )
}

#[cfg(test)]
mod comparability_tests {
    use super::{
        comparability_verdict, is_cross_comparable, BenchmarkMeta, BenchmarkReport,
        ComparabilityInputs,
    };
    use crate::bench::config::{IngestWaitMode, RepeatScope};
    use crate::bench::score::metrics::compute_full_metrics;

    fn comparable() -> ComparabilityInputs<'static> {
        ComparabilityInputs {
            judge_type: "llm:openai:model@v1",
            judge_heuristic_fallbacks: 0,
            retrieval_only: false,
            build_profile: "release",
            ingest_wait: IngestWaitMode::Derived,
            max_questions: None,
            repeat_scope: RepeatScope::Full,
            repetitions: 3,
        }
    }

    #[test]
    fn comparable_baseline_passes() {
        assert!(is_cross_comparable(comparable()));
    }

    /// Full scope is a request, not evidence. One repetition under it bounds
    /// nothing, and the run carries no stability block to check.
    #[test]
    fn full_scope_with_one_repetition_is_a_canary() {
        let mut input = comparable();
        input.repetitions = 1;
        assert!(!is_cross_comparable(input));
        let verdict = comparability_verdict(false, {
            let mut input = comparable();
            input.repetitions = 1;
            input
        });
        assert!(verdict.contains("unrepeated"), "{verdict}");
        assert!(!verdict.contains("read-scope"), "{verdict}");
    }

    #[test]
    fn heuristic_judge_is_a_canary() {
        let mut input = comparable();
        input.judge_type = "heuristic";
        assert!(!is_cross_comparable(input));
    }

    #[test]
    fn retrieval_only_is_a_canary() {
        let mut input = comparable();
        input.retrieval_only = true;
        assert!(!is_cross_comparable(input));
    }

    #[test]
    fn capped_questions_are_a_canary() {
        let mut input = comparable();
        input.max_questions = Some(10);
        assert!(!is_cross_comparable(input));
    }

    #[test]
    fn read_scope_is_a_canary() {
        let mut input = comparable();
        input.repeat_scope = RepeatScope::Read;
        assert!(!is_cross_comparable(input));
    }

    #[test]
    fn debug_build_is_a_canary() {
        let mut input = comparable();
        input.build_profile = "debug";
        assert!(!is_cross_comparable(input));
    }

    #[test]
    fn ack_ingest_is_a_canary() {
        let mut input = comparable();
        input.ingest_wait = IngestWaitMode::Ack;
        assert!(!is_cross_comparable(input));
    }

    /// The report-level gate has to read the metadata: the question cap is
    /// recorded only there, so a comparability block alone cannot reach the
    /// verdict it carries.
    #[test]
    fn report_level_gate_sees_a_question_cap() {
        let mut meta = BenchmarkMeta::new("test", "Test", "", "llm:openai:model@v1", 1);
        meta.build_profile = "release".to_owned();
        meta.repeat_scope = RepeatScope::Full;
        meta.repetitions = 3;
        let report = BenchmarkReport::build(
            meta.clone(),
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        assert!(report.is_cross_comparable());
        assert!(report.comparability.verdict.starts_with("cross-comparable"));

        meta.max_questions = Some(10);
        let capped = BenchmarkReport::build(
            meta,
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        assert!(!capped.is_cross_comparable());
        assert!(
            capped.comparability.verdict.contains("question-capped"),
            "{}",
            capped.comparability.verdict
        );
    }

    #[test]
    fn canary_verdict_names_only_the_conditions_present() {
        let mut input = comparable();
        input.retrieval_only = true;
        input.max_questions = Some(10);
        input.build_profile = "debug";

        let verdict = comparability_verdict(false, input);

        assert_eq!(
            verdict,
            "canary: retrieval-only, question-capped, debug build; not cross-comparable and must not be quoted against published numbers"
        );
        assert!(!verdict.contains("heuristic"));
        assert!(!verdict.contains("ack ingest"));
        assert!(!verdict.contains("read-scope"));
    }
}

/// One published competitor row. Honest field: cite where the number
/// came from so anyone reading the report can verify (and we can call
/// out misleading methodology on the spot).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompetitorRow {
    /// Competitor system name (e.g. `"mem0"`, `"Zep"`, `"OpenAI Memory"`).
    pub system: String,
    /// Reported accuracy on this benchmark.
    pub accuracy: f64,
    /// Source — paper, blog, repo URL.
    pub source: String,
    /// Free-text note. Use this to flag methodology issues (e.g.
    /// "excluded adversarial questions from the denominator").
    pub note: String,
}
