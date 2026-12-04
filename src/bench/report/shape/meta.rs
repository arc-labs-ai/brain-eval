//! Run metadata: what was run, under which judge and protocol, over which
//! dataset bytes, and within which context budget.

use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::bench::config::{IngestWaitMode, PipelineCodeProvenance, RepeatScope};
use crate::bench::score::judge_prompt::{
    judge_prompt_sha256, JUDGE_PROMPT_VERSION, JUDGE_TEMPERATURE,
};
use crate::bench::score::metrics::SignalMetric;

use super::completeness::{ContractEvidence, TaskCompleteness};
use super::repetition::RepetitionEvidence;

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

pub fn default_signal_metric() -> SignalMetric {
    SignalMetric::ContextRecall
}

impl BenchmarkMeta {
    /// Record the observed count and all-run publication evidence together.
    #[must_use]
    pub fn with_repetition_evidence(mut self, evidence: RepetitionEvidence) -> Self {
        self.repetitions = evidence.repetitions();
        self.task_completeness = self.task_completeness.with_repetition_evidence(evidence);
        self
    }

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

    /// Record the ingest completion protocol used for the run.
    #[must_use]
    pub fn with_ingest_wait(mut self, ingest_wait: IngestWaitMode) -> Self {
        self.ingest_wait = ingest_wait;
        self
    }

    /// Record the corpus inputs and the pipeline provenance that interprets them.
    #[must_use]
    pub fn with_corpus_provenance(
        mut self,
        pipeline_code: PipelineCodeProvenance,
        question_counts: QuestionCounts,
        dataset_bundles: Vec<DatasetBundle>,
    ) -> Self {
        self.pipeline_code = pipeline_code;
        self.question_counts = question_counts;
        self.dataset_bundles = dataset_bundles;
        self
    }

    /// Retain the evidence caveats of a corpus ingested by another run.
    #[must_use]
    pub fn with_corpus_caveats(mut self, caveats: Vec<String>) -> Self {
        self.corpus_caveats = caveats;
        self
    }

    /// Record grading spend, retaining unknown versus measured-zero semantics.
    #[must_use]
    pub fn with_grading_tokens(mut self, tokens: Option<u64>) -> Self {
        self.judge_token_total = tokens;
        self
    }

    /// Record contract and complete task evidence derived by their owners.
    #[must_use]
    pub fn with_execution_evidence(
        mut self,
        contract: ContractEvidence,
        completeness: TaskCompleteness,
    ) -> Self {
        self.contract_errors = contract;
        self.with_task_completeness(completeness)
    }

    /// Retain complete task evidence without accepting independent gate flags.
    #[must_use]
    pub fn with_task_completeness(mut self, completeness: TaskCompleteness) -> Self {
        self.task_completeness = completeness;
        self
    }

    /// Record the repetition count selected by the completed summary.
    #[must_use]
    pub fn with_repetition_count(mut self, repetitions: usize) -> Self {
        self.repetitions = repetitions;
        self
    }

    /// Record the variance source the repetition protocol exercises.
    #[must_use]
    pub fn with_repeat_scope(mut self, repeat_scope: RepeatScope) -> Self {
        self.repeat_scope = repeat_scope;
        self
    }

    /// Build repeated protocol fixtures without foreign metadata field writes.
    /// Record fallback observations in protocol refusal fixtures.
    #[cfg(test)]
    #[must_use]
    pub fn with_judge_fallback_fixture(mut self, count: usize) -> Self {
        self.judge_heuristic_fallbacks = count;
        self
    }

    /// Build a release-protocol fixture with the requested scope/count and complete empty tasks.
    #[cfg(test)]
    #[must_use]
    pub fn repetition_fixture(mut self, scope: RepeatScope, repetitions: usize) -> Self {
        self = self
            .with_repeat_scope(scope)
            .with_repetition_count(repetitions);
        self.build_profile = "release".to_owned();
        self.task_completeness = super::completeness::task_completeness(&[], &[]);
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
