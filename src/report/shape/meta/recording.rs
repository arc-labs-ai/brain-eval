//! Constructors and raw-run recorders of the run metadata.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::bench::config::{IngestWaitMode, PipelineCodeProvenance, RepeatScope};
use crate::bench::score::judge_prompt::{judge_prompt_sha256, JUDGE_PROMPT_VERSION};
use crate::bench::score::metrics::SignalMetric;

use super::super::assembly::{self, AssemblyRefusal};
use super::super::completeness::{ContractEvidence, TaskCompleteness};
use super::{
    BenchmarkMeta, ContextBudget, DatasetBundle, QuestionCounts, UNOBSERVED_SERVER_BUILD,
    UNRECORDED_SERVER_BUILD,
};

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
        Self::new_with_judge_temperature(
            benchmark_id,
            benchmark_name,
            benchmark_url,
            judge_type,
            instance_count,
            None,
        )
    }

    /// Build fresh metadata with the active judge's explicit sampling temperature.
    #[must_use]
    pub fn new_with_judge_temperature(
        benchmark_id: &str,
        benchmark_name: &str,
        benchmark_url: &str,
        judge_type: &str,
        instance_count: usize,
        judge_temperature: Option<f64>,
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
            judge_temperature,
            judge_heuristic_fallbacks: 0,
            judge_token_total: None,
            corpus_caveats: Vec::new(),
            preexisting_memories: None,
            run_started_unix_nanos,
            instance_count,
            max_questions: None,
            server_version: UNOBSERVED_SERVER_BUILD.to_owned(),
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
    pub fn with_concurrency(mut self, concurrency: usize) -> Result<Self, AssemblyRefusal<Self>> {
        self = assembly::raw(
            self,
            |meta| meta.task_completeness.repetition_evidence().is_some(),
            false,
        )?;
        self.concurrency = concurrency;
        Ok(self)
    }

    /// Record the full loaded benchmark size before run filters and caps.
    pub fn with_full_instance_count(mut self, count: usize) -> Result<Self, AssemblyRefusal<Self>> {
        self = assembly::raw(
            self,
            |meta| meta.task_completeness.repetition_evidence().is_some(),
            false,
        )?;
        self.full_instance_count = Some(count);
        Ok(self)
    }

    /// Record the configured question-count cap.
    pub fn with_max_questions(
        mut self,
        max_questions: Option<usize>,
    ) -> Result<Self, AssemblyRefusal<Self>> {
        self = assembly::raw(
            self,
            |meta| meta.task_completeness.repetition_evidence().is_some(),
            false,
        )?;
        self.max_questions = max_questions;
        Ok(self)
    }

    /// A build actually observed by a handshake; absent records remain unknown.
    pub fn observed_server_version(&self) -> Option<&str> {
        let version = self.server_version.as_str();
        if version.trim().is_empty()
            || version == UNOBSERVED_SERVER_BUILD
            || version == UNRECORDED_SERVER_BUILD
        {
            None
        } else {
            Some(version)
        }
    }

    /// Record the server build identifier from the live handshake.
    pub fn with_server_version(
        mut self,
        version: Option<String>,
    ) -> Result<Self, AssemblyRefusal<Self>> {
        self = assembly::raw(
            self,
            |meta| meta.task_completeness.repetition_evidence().is_some(),
            false,
        )?;
        if let Some(version) = version {
            if !version.trim().is_empty() {
                self.server_version = version;
            }
        }
        Ok(self)
    }

    /// Record the configured repetition and retrieval cap values.
    pub fn with_repeat_and_top_k(
        mut self,
        repetitions: usize,
        top_k: u32,
    ) -> Result<Self, AssemblyRefusal<Self>> {
        self = assembly::raw(
            self,
            |meta| meta.task_completeness.repetition_evidence().is_some(),
            false,
        )?;
        self.repetitions = repetitions;
        self.top_k = top_k;
        Ok(self)
    }

    /// Record the ingest completion protocol used for the run.
    pub fn with_ingest_wait(
        mut self,
        ingest_wait: IngestWaitMode,
    ) -> Result<Self, AssemblyRefusal<Self>> {
        self = assembly::raw(
            self,
            |meta| meta.task_completeness.repetition_evidence().is_some(),
            false,
        )?;
        self.ingest_wait = ingest_wait;
        Ok(self)
    }

    /// Record the corpus inputs and the pipeline provenance that interprets them.
    pub fn with_corpus_provenance(
        mut self,
        pipeline_code: PipelineCodeProvenance,
        question_counts: QuestionCounts,
        dataset_bundles: Vec<DatasetBundle>,
    ) -> Result<Self, AssemblyRefusal<Self>> {
        self = assembly::raw(
            self,
            |meta| meta.task_completeness.repetition_evidence().is_some(),
            false,
        )?;
        self.pipeline_code = pipeline_code;
        self.question_counts = question_counts;
        self.dataset_bundles = dataset_bundles;
        Ok(self)
    }

    /// Retain the evidence caveats of a corpus ingested by another run.
    pub fn with_corpus_caveats(
        mut self,
        caveats: Vec<String>,
    ) -> Result<Self, AssemblyRefusal<Self>> {
        self = assembly::raw(
            self,
            |meta| meta.task_completeness.repetition_evidence().is_some(),
            false,
        )?;
        self.corpus_caveats = caveats;
        Ok(self)
    }

    /// Record how many current memories the existing space held before
    /// ingest.
    pub fn with_preexisting_memories(mut self, held: u64) -> Result<Self, AssemblyRefusal<Self>> {
        self = assembly::raw(
            self,
            |meta| meta.task_completeness.repetition_evidence().is_some(),
            false,
        )?;
        self.preexisting_memories = Some(held);
        Ok(self)
    }

    /// Record grading spend, retaining unknown versus measured-zero semantics.
    pub fn with_grading_tokens(
        mut self,
        tokens: Option<u64>,
    ) -> Result<Self, AssemblyRefusal<Self>> {
        self = assembly::raw(
            self,
            |meta| meta.task_completeness.repetition_evidence().is_some(),
            false,
        )?;
        self.judge_token_total = tokens;
        Ok(self)
    }

    /// Record contract and complete task evidence derived by their owners.
    pub fn with_execution_evidence(
        mut self,
        contract: ContractEvidence,
        completeness: TaskCompleteness,
    ) -> Result<Self, AssemblyRefusal<Self>> {
        let (raw, completeness) = assembly::raw_with_task(
            self,
            |meta| meta.task_completeness.repetition_evidence().is_some(),
            completeness,
        )?;
        self = raw;
        self.contract_errors = contract;
        self.task_completeness = completeness;
        Ok(self)
    }

    /// Retain complete task evidence without accepting independent gate flags.
    pub fn with_task_completeness(
        mut self,
        completeness: TaskCompleteness,
    ) -> Result<Self, AssemblyRefusal<Self>> {
        let (raw, completeness) = assembly::raw_with_task(
            self,
            |meta| meta.task_completeness.repetition_evidence().is_some(),
            completeness,
        )?;
        self = raw;
        self.task_completeness = completeness;
        Ok(self)
    }

    /// Record the repetition count selected by the completed summary.
    pub fn with_repetition_count(
        mut self,
        repetitions: usize,
    ) -> Result<Self, AssemblyRefusal<Self>> {
        self = assembly::raw(
            self,
            |meta| meta.task_completeness.repetition_evidence().is_some(),
            false,
        )?;
        self.repetitions = repetitions;
        Ok(self)
    }

    /// Record the variance source the repetition protocol exercises.
    pub fn with_repeat_scope(
        mut self,
        repeat_scope: RepeatScope,
    ) -> Result<Self, AssemblyRefusal<Self>> {
        self = assembly::raw(
            self,
            |meta| meta.task_completeness.repetition_evidence().is_some(),
            false,
        )?;
        self.repeat_scope = repeat_scope;
        Ok(self)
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
            .expect("raw scope fixture")
            .with_repetition_count(repetitions)
            .expect("raw count fixture");
        self.build_profile = "release".to_owned();
        self.task_completeness = super::completeness::task_completeness(&[], &[]);
        self
    }

    /// Record the benchmark-declared retrieval signal.
    pub fn with_signal_metric(
        mut self,
        signal_metric: SignalMetric,
    ) -> Result<Self, AssemblyRefusal<Self>> {
        self = assembly::raw(
            self,
            |meta| meta.task_completeness.repetition_evidence().is_some(),
            false,
        )?;
        self.signal_metric = signal_metric;
        Ok(self)
    }

    /// Record that the run measured retrieval without answer judging.
    pub fn with_retrieval_only(
        mut self,
        retrieval_only: bool,
    ) -> Result<Self, AssemblyRefusal<Self>> {
        self = assembly::raw(
            self,
            |meta| meta.task_completeness.repetition_evidence().is_some(),
            false,
        )?;
        self.retrieval_only = retrieval_only;
        Ok(self)
    }
}
