//! Run metadata: what was run, under which judge and protocol, over which
//! dataset bytes, and within which context budget.

use serde::{Deserialize, Serialize};

use crate::bench::config::{IngestWaitMode, PipelineCodeProvenance, RepeatScope};
use crate::bench::score::metrics::SignalMetric;

#[cfg(test)]
use super::completeness;
use super::completeness::{ContractEvidence, TaskCompleteness};
use super::repetition::RepetitionEvidence;

mod recording;

const UNOBSERVED_SERVER_BUILD: &str =
    "unknown (server handshake did not provide a build identifier)";
const UNRECORDED_SERVER_BUILD: &str = "unknown (server build was not recorded)";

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
    /// Explicit judge sampling temperature, if recorded.
    #[serde(default)]
    pub judge_temperature: Option<f64>,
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
    /// Current memories the run's existing space held before anything was
    /// ingested. A run that scored a space holding memories it did not
    /// write is not comparable to a fresh-corpus run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preexisting_memories: Option<u64>,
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

/// Attach observations only within the validated report finalizer.
pub fn finalize_repetitions(
    mut meta: BenchmarkMeta,
    evidence: RepetitionEvidence,
) -> BenchmarkMeta {
    meta.repetitions = evidence.repetitions();
    meta.task_completeness =
        super::completeness::finalize_repetitions(meta.task_completeness, evidence);
    meta
}

/// Record a task value after the raw report boundary has checked both values.
pub fn record_task_completeness(
    mut meta: BenchmarkMeta,
    completeness: TaskCompleteness,
) -> BenchmarkMeta {
    meta.task_completeness = completeness;
    meta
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
    UNRECORDED_SERVER_BUILD.to_owned()
}

fn default_brain_eval_version() -> String {
    env!("CARGO_PKG_VERSION").to_owned()
}

pub fn default_signal_metric() -> SignalMetric {
    SignalMetric::ContextRecall
}

#[cfg(test)]
mod finalized_update_tests;
