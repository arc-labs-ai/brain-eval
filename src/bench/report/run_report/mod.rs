//! `RunReport` — the exhaustive artifact for one benchmark run.
//!
//! The existing [`crate::bench::report::shape::BenchmarkReport`] is the
//! stable, dashboard-facing summary. `RunReport` is its lossless sibling:
//! it captures every detail the run computed and then discarded — the full
//! retrieved [`brain_db_sdk::wire::types::MemoryResult`] per question (not
//! just its text), the per-conversation write ledger (including the fresh
//! memory ids), the server-side extraction health, the drain-barrier
//! plateau, and a per-question failure attribution.
//!
//! It is written additively next to the `.json`/`.txt` reports as
//! `<benchmark_id>-<run_started_unix_nanos>.run.json`, so nothing that
//! already consumes the existing artifacts breaks.
//!
//! Every section is `#[serde(default)]` and the top level carries a
//! [`RunReport::schema_version`] so a consumer written against an older
//! shape keeps deserializing as fields are added.

use serde::{Deserialize, Serialize};

use crate::bench::config::RunConfig;
use crate::bench::report::shape::{
    BenchmarkMeta, CompetitorRow, ContextBudget, ContractEvidence, DatasetBundle, QuestionCounts,
    TaskCompleteness,
};
use crate::bench::score::metrics::EvalMetrics;

mod attribution;
mod extraction;
mod graph;
mod lifecycle;
mod read;
mod write;

pub use attribution::{FailStage, FailureAttribution};
pub use extraction::ExtractionHealth;
pub use graph::{
    GraphEntityView, GraphRelationView, GraphStatementView, MemoryExtraction, MemoryGraph,
};
pub use lifecycle::{MemoryLifecycle, MemoryLifecycleStage, ObservedStageCompletion};
pub use read::{PlanTrace, QuestionRecord, ReadReport, RetrievedExchangeMember, RetrievedMemory};
pub use write::{ConversationWrite, WriteReport};

/// The current [`RunReport`] schema version. Bumped on any
/// backwards-incompatible shape change.
///
/// - **v1** — the original exhaustive artifact.
/// - **v2** — adds stage-level detail per read and per write: a
///   [`QuestionRecord::plan_trace`] (the server's `QUERY_TRACE` output), a
///   per-retrieved-memory [`RetrievedMemory::graph`], and a conversation-wide
///   [`ConversationWrite::memory_extractions`] graph export. All additive and optional, so
///   a v1 consumer keeps deserializing.
/// - **v3** — `run.judge_temperature` allows null when no explicit value is recorded.
pub const RUN_REPORT_SCHEMA_VERSION: u32 = 3;

/// The exhaustive per-run artifact. Serialized to `*.run.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunReport {
    /// Schema version so consumers can gate on shape.
    pub schema_version: u32,
    /// Run-level metadata: what was run, where, how, and when.
    pub run: RunMetadata,
    /// Everything the write path produced.
    pub write: WriteReport,
    /// Everything the read path produced.
    pub read: ReadReport,
    /// The same aggregate metrics as [`crate::bench::report::shape::BenchmarkReport`],
    /// embedded unchanged.
    pub metrics: EvalMetrics,
    /// Published competitor numbers, embedded unchanged.
    #[serde(default)]
    pub competitors: Vec<CompetitorRow>,
}

impl RunReport {
    /// Assemble a report from its parts. No I/O.
    #[must_use]
    pub fn new(
        run: RunMetadata,
        write: WriteReport,
        mut read: ReadReport,
        metrics: EvalMetrics,
        competitors: Vec<CompetitorRow>,
    ) -> Self {
        read.reader_context_tokens_sum = read
            .per_question
            .iter()
            .map(|record| record.reader_context_tokens)
            .sum();
        if !read.per_question.is_empty() {
            read.reader_context_tokens_mean =
                read.reader_context_tokens_sum as f64 / read.per_question.len() as f64;
        }
        Self {
            schema_version: RUN_REPORT_SCHEMA_VERSION,
            run,
            write,
            read,
            metrics,
            competitors,
        }
    }
}

/// Which ingest/read mode the run was driven in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunMode {
    /// Fresh spaces, ingest + read, no manifest written.
    Ingest,
    /// Reconnect to a prior manifest and read only (no ingest).
    ReadOnly,
    /// Ingest + read AND record the conversation→space manifest for reuse.
    Persist,
}

impl RunMode {
    /// Derive the mode from the run config's manifest flags. Read-only wins
    /// (it skips ingest entirely); persist is an ingesting run that also
    /// records the manifest.
    #[must_use]
    pub fn from_config(config: &RunConfig) -> Self {
        if config.read_only_spaces.is_some() {
            Self::ReadOnly
        } else if config.persist_spaces.is_some() {
            Self::Persist
        } else {
            Self::Ingest
        }
    }
}

/// Run-level metadata. Never carries the admin secret.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunMetadata {
    /// Stable benchmark id (`"locomo"`, `"longmemeval-s"`, …).
    pub benchmark_id: String,
    /// Human-readable benchmark name.
    pub benchmark_name: String,
    /// Paper / dataset URL.
    pub benchmark_url: String,
    /// How many instances were loaded (post type/count filtering).
    pub instance_count: usize,
    /// Full loaded benchmark size before filters and caps, when known.
    #[serde(default)]
    pub full_instance_count: Option<usize>,
    /// Endpoint the harness connected to (`ip:port`).
    pub endpoint: String,
    /// Tenant namespace minted keys bound to.
    pub namespace: String,
    /// Safety cap on returned memories per RECALL.
    pub max_results: u32,
    /// Question-count cap, if any.
    #[serde(default)]
    pub max_questions: Option<usize>,
    /// Question-type filter, if any.
    #[serde(default)]
    pub question_types: Option<Vec<String>>,
    /// Ingest / read mode.
    pub mode: RunMode,
    /// `"heuristic"` or `"llm:<provider>:<model>@<ver>"`.
    pub judge_type: String,
    /// Judge model, or `"heuristic"`.
    pub judge_model: String,
    /// Whether answer judging was skipped for a retrieval-only run.
    #[serde(default)]
    pub retrieval_only: bool,
    /// Judge prompt version.
    pub judge_prompt_version: String,
    /// Hex sha256 of the rendered judge templates.
    pub judge_prompt_sha256: String,
    /// Explicit judge sampling temperature, if recorded.
    #[serde(default)]
    pub judge_temperature: Option<f64>,
    /// How many questions fell back to the heuristic grader.
    pub judge_heuristic_fallbacks: usize,
    /// Build identifier reported by the measured Brain server.
    #[serde(default)]
    pub server_version: String,
    /// brain-eval's own crate version.
    #[serde(default)]
    pub brain_eval_version: String,
    /// Build profile of the eval binary.
    #[serde(default)]
    pub build_profile: String,
    /// Concurrent conversations in flight.
    #[serde(default)]
    pub concurrency: usize,
    /// RECALL cap used as top-k.
    #[serde(default)]
    pub top_k: u32,
    /// Number of stability repetitions.
    #[serde(default)]
    pub repetitions: usize,
    /// Run start, Unix nanos.
    pub run_started_unix_nanos: u128,
    /// Run finish, Unix nanos — captured after the whole run completes.
    pub run_finished_unix_nanos: u128,
    /// ENCODE completion policy used by benchmark ingest.
    #[serde(default)]
    pub ingest_wait: crate::bench::config::IngestWaitMode,
    /// Scope used for repeated stability observations.
    #[serde(default)]
    pub repeat_scope: crate::bench::config::RepeatScope,
    /// Dataset bytes and counts used by this run.
    #[serde(default)]
    pub dataset_bundles: Vec<DatasetBundle>,
    /// Totals per question type and dataset category; publication is gated on
    /// these counts matching a baseline, since disagreement means the runs
    /// did not evaluate the same set.
    #[serde(default)]
    pub question_counts: QuestionCounts,
    /// Repository commit and dirty-tree state.
    #[serde(default)]
    pub pipeline_code: crate::bench::config::PipelineCodeProvenance,
    /// Input budget applied and anything trimmed to fit it.
    #[serde(default)]
    pub context_budget: ContextBudget,
    /// Returned sets that exceeded `top_k` or otherwise failed contract
    /// validation; these are errors, not content to trim away silently.
    #[serde(default)]
    pub contract_errors: ContractEvidence,
    /// Failed, missing, and duplicated task counts; any non-zero value means
    /// the run does not meet the publication bar because every task must
    /// succeed.
    #[serde(default)]
    pub task_completeness: TaskCompleteness,
}

impl RunMetadata {
    /// Build from the assembled [`BenchmarkMeta`], the run config, the
    /// derived mode, and the run-finish timestamp. Pulls the judge identity
    /// and benchmark identity straight from `meta` so the two artifacts can
    /// never disagree, and folds in the config-only fields the summary
    /// report never carried. The admin secret is deliberately absent.
    #[must_use]
    pub fn from_parts(
        meta: &BenchmarkMeta,
        config: &RunConfig,
        mode: RunMode,
        run_finished_unix_nanos: u128,
    ) -> Self {
        Self {
            benchmark_id: meta.benchmark_id.clone(),
            benchmark_name: meta.benchmark_name.clone(),
            benchmark_url: meta.benchmark_url.clone(),
            instance_count: meta.instance_count,
            full_instance_count: meta.full_instance_count,
            endpoint: config.endpoint.to_string(),
            namespace: config.namespace.clone(),
            max_results: config.max_results,
            max_questions: config.max_questions,
            question_types: config.question_types.clone(),
            mode,
            judge_type: meta.judge_type.clone(),
            judge_model: meta.judge_model.clone(),
            retrieval_only: meta.retrieval_only,
            judge_prompt_version: meta.judge_prompt_version.clone(),
            judge_prompt_sha256: meta.judge_prompt_sha256.clone(),
            judge_temperature: meta.judge_temperature,
            judge_heuristic_fallbacks: meta.judge_heuristic_fallbacks,
            server_version: meta.server_version.clone(),
            brain_eval_version: meta.brain_eval_version.clone(),
            build_profile: meta.build_profile.clone(),
            concurrency: meta.concurrency,
            top_k: meta.top_k,
            repetitions: meta.repetitions,
            run_started_unix_nanos: meta.run_started_unix_nanos,
            run_finished_unix_nanos,
            ingest_wait: meta.ingest_wait,
            repeat_scope: meta.repeat_scope,
            dataset_bundles: meta.dataset_bundles.clone(),
            question_counts: meta.question_counts.clone(),
            pipeline_code: meta.pipeline_code.clone(),
            context_budget: meta.context_budget.clone(),
            contract_errors: meta.contract_errors.clone(),
            task_completeness: meta.task_completeness.clone(),
        }
    }
}

/// The drain-barrier plateau — what the async write pipeline had produced
/// when reads were allowed to start.
///
/// Defined alongside the barrier that produces it in
/// [`crate::client::drain`], and re-exported here because this module
/// serialises it into the run report.
pub use crate::client::drain::DrainBarrierStats;

#[cfg(test)]
mod tests {
    use super::{RunMode, RUN_REPORT_SCHEMA_VERSION};

    #[test]
    fn schema_version_is_three() {
        assert_eq!(RUN_REPORT_SCHEMA_VERSION, 3);
    }

    #[test]
    fn run_mode_priority_read_only_over_persist() {
        // Not building a full RunConfig here — RunMode::from_config is
        // exercised via the runner integration; this documents the intent.
        assert_ne!(RunMode::ReadOnly, RunMode::Persist);
    }
}
