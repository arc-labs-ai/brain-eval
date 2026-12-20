//! The evaluation engine: drives a benchmark end-to-end and produces a
//! [`BenchmarkReport`].
//!
//! For each selected conversation a pass opens the space its target names,
//! ingests the conversation's sessions in order, waits until the writes
//! settle, then recalls with each question as the cue, synthesises an
//! answer from the top-K hits and judges it against the ground truth.
//! Instances sharing a non-empty `conversation_id` are ingested once per
//! conversation and queried multiple times — the LongMemEval / LoCoMo
//! shape. The phases of a pass live in [`pass`].

mod access;
mod assemble;
mod capture;
mod datasets_dir;
mod guards;
mod ingest;
mod latency;
mod manifest_publication;
mod measured;
mod observed;
mod pass;
mod prepared;
mod pressure;
mod progress;
mod provision;
mod read;
mod repeat;
mod scheduler;
mod scoring;
mod sizing;
pub mod target;

pub use capture::capture_conversation_graph;
pub use datasets_dir::{datasets_dir, DatasetsDir, DATASETS_DIR_VAR};
pub use latency::LatencyPass;
pub use prepared::PreparedDataset;
pub use scheduler::{PoolConfig, PoolLimits};
pub use sizing::execution_policies;

use std::sync::Arc;

use self::access::RunAccess;
use self::manifest_publication::ManifestPublisher;
use self::pass::RunPass;
use self::scoring::Scoring;
use self::target::TargetSource;
use crate::bench::config::{DelegatedRunConfig, IngestWaitMode, RunConfig};
use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::EvalInstance;
use crate::bench::core::outcome::{JudgeResult, SupportGrade};
use crate::bench::report::baselines::CompetitorBaselines;
use crate::bench::report::run_report::RunReport;
use crate::bench::report::shape::BenchmarkReport;
use crate::bench::synthesize::SynthOutput;
use crate::client::harness::{CheckedService, RecallOutcome};
use crate::config::Redactor;
use crate::llm::{LlmClientConfigError, ProviderBinding};
use crate::run::{Event, Journal, Phase};

/// Drives a benchmark to completion and produces a [`BenchmarkReport`].
pub struct EvalRunner {
    config: RunConfig,
    competitor_fn: CompetitorBaselines,
    scoring: Result<Scoring, Arc<LlmClientConfigError>>,
    manifest_publisher: ManifestPublisher,
    access: RunAccess,
    journal: Option<Journal>,
    pools: Option<PoolLimits>,
}

impl EvalRunner {
    /// New runner with explicit config and competitor table.
    #[must_use]
    pub fn new(config: RunConfig, competitor_fn: CompetitorBaselines) -> Self {
        let scoring = if config.retrieval_only || config.verify_memory_list {
            Ok(Scoring::heuristic())
        } else {
            Scoring::from_env().map_err(Arc::new)
        };
        Self {
            config,
            competitor_fn,
            scoring,
            access: RunAccess::Direct,
            journal: None,
            pools: None,
            manifest_publisher: ManifestPublisher::new(),
        }
    }

    /// Bind a run to its checked service, the spaces its target names and
    /// its resolved evaluator settings.
    ///
    /// # Errors
    /// Refuses a configured namespace the service does not act in, and
    /// scoring the build cannot run.
    pub fn new_delegated(
        config: DelegatedRunConfig,
        competitor_fn: CompetitorBaselines,
        (service, target): (CheckedService, TargetSource),
        judge: Option<&ProviderBinding>,
        synth: Option<&ProviderBinding>,
        metrics_url: Option<reqwest::Url>,
    ) -> Result<Self, EvalError> {
        let config = config.into_run_config();
        if config.namespace != service.namespace() {
            return Err(EvalError::Pipeline(
                "configured namespace differs from checked service namespace".into(),
            ));
        }
        let scoring = Scoring::from_bindings(judge, synth)
            .map_err(|error| EvalError::ScoringConfiguration(Arc::new(error)))?;
        Ok(Self {
            config,
            competitor_fn,
            scoring: Ok(scoring),
            manifest_publisher: ManifestPublisher::new(),
            journal: None,
            pools: None,
            access: RunAccess::Delegated {
                service,
                target: Arc::new(target),
                metrics_url: metrics_url.map(Arc::new),
            },
        })
    }

    /// Attach the durable observation channel to this run and each repetition.
    #[must_use]
    pub fn with_journal(mut self, journal: Journal) -> Self {
        if let Ok(scoring) = &mut self.scoring {
            scoring.observe_retries(&journal);
        }
        self.journal = Some(journal);
        self
    }

    /// Configure the independent admission pools for the delegated run.
    #[must_use]
    pub fn with_pools(mut self, pools: PoolLimits) -> Self {
        if let Ok(scoring) = &mut self.scoring {
            scoring.limit_provider(&pools);
        }
        self.pools = Some(pools);
        self
    }

    async fn phase(&self, phase: Phase) -> Result<(), EvalError> {
        if let Some(journal) = &self.journal {
            journal.record(Event::PhaseChanged { phase }).await?;
        }
        Ok(())
    }

    /// The runner of one pass with `config`; `target` replaces the run's
    /// target for that pass.
    fn for_pass(&self, config: RunConfig, scoring: &Scoring, target: Option<TargetSource>) -> Self {
        let access = match (&self.access, target) {
            (
                RunAccess::Delegated {
                    service,
                    metrics_url,
                    ..
                },
                Some(target),
            ) => RunAccess::Delegated {
                service: service.clone(),
                target: Arc::new(target),
                metrics_url: metrics_url.clone(),
            },
            (access, _) => access.clone(),
        };
        Self {
            config,
            competitor_fn: self.competitor_fn,
            scoring: Ok(scoring.for_pass()),
            manifest_publisher: self.manifest_publisher.clone(),
            access,
            journal: self.journal.clone(),
            pools: self.pools,
        }
    }

    /// The target of a pass that ingests the corpus and records it at
    /// `manifest`.
    fn recording(&self, manifest: &std::path::Path) -> Option<TargetSource> {
        match &self.access {
            RunAccess::Delegated { target, .. } => target.recording(manifest.to_owned()),
            RunAccess::Direct => None,
        }
    }

    /// The target of a pass that reads the corpus recorded at `manifest`.
    fn replaying(&self, manifest: &std::path::Path) -> Option<TargetSource> {
        self.access
            .delegated()
            .then(|| TargetSource::replaying(manifest.to_owned()))
    }

    /// The redactor of the run's journal.
    fn redactor(&self) -> Redactor {
        self.journal
            .as_ref()
            .map(|journal| journal.redactor().clone())
            .unwrap_or_default()
    }

    fn scoring(&self) -> Result<&Scoring, EvalError> {
        self.scoring
            .as_ref()
            .map_err(|error| EvalError::ScoringConfiguration(Arc::clone(error)))
    }

    /// Check the stored scoring setup result before preparing a dataset.
    ///
    /// # Errors
    /// The scoring configuration error.
    pub fn check_scoring_configuration(&self) -> Result<(), EvalError> {
        self.scoring().map(|_| ())
    }

    /// Read helpers run only after `run_once` has checked scoring.
    fn active_scoring(&self) -> &Scoring {
        self.scoring
            .as_ref()
            .expect("run_once requires configured scoring")
    }

    /// Compose an answer from a RECALL outcome.
    async fn synth_answer(&self, instance: &EvalInstance, outcome: &RecallOutcome) -> SynthOutput {
        let cap = self.config.max_results as usize;
        self.active_scoring()
            .synth_answer(instance, outcome, cap)
            .await
    }

    /// Score one answer.
    async fn judge_answer(
        &self,
        instance: &EvalInstance,
        system_answer: &str,
    ) -> (JudgeResult, bool) {
        self.active_scoring()
            .judge_answer(instance, system_answer)
            .await
    }

    /// Answer-supporting context recall — see [`crate::bench::Judge::grade_support`].
    async fn judge_support(&self, instance: &EvalInstance, retrieved: &[String]) -> SupportGrade {
        self.active_scoring()
            .judge_support(instance, retrieved)
            .await
    }

    async fn run_once<'run>(
        &'run self,
        benchmark: &'run dyn Benchmark,
        dataset: &'run PreparedDataset,
        ingest_wait: IngestWaitMode,
        repetition: usize,
        repetitions: usize,
    ) -> Result<(BenchmarkReport, RunReport), EvalError> {
        RunPass::plan(
            self,
            benchmark,
            dataset,
            ingest_wait,
            (repetition, repetitions),
        )?
        .provision()
        .await?
        .execute()
        .await?
        .score()
        .await
    }
}
