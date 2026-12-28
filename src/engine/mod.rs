//! The evaluation engine: drives a benchmark end-to-end and produces a
//! [`BenchmarkReport`].
//!
//! For each selected conversation a pass opens the space its target names,
//! ingests the conversation's sessions in order, waits until the writes
//! settle, then recalls with each question as the cue, synthesises an
//! answer from the delivered evidence page and judges it against the ground truth.
//! Instances sharing a non-empty `conversation_id` are ingested once per
//! conversation and queried multiple times — the LongMemEval / LoCoMo
//! shape. The phases of a pass live in the private `pass` module.

mod access;
mod assemble;
mod capture;
mod ingest;
mod inputs;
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
mod settings;
mod sizing;
pub mod target;

pub use capture::capture_conversation_graph;
pub use inputs::{checked_service, RunInputs};
pub use latency::LatencyPass;
pub use prepared::{compiled_bundle, PreparedDataset};
pub use scheduler::{machine_parallelism, PoolConfig, PoolLimits};
pub use settings::RunSettings;
pub use sizing::execution_policies;

use std::sync::Arc;

use self::access::RunAccess;
use self::manifest_publication::ManifestPublisher;
use self::pass::RunPass;
use self::scoring::Scoring;
use self::target::{release_spaces, CreatedSpaces, DeleteRetry, SpaceRelease, TargetSource};
use crate::bench::config::IngestWaitMode;
use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::EvalInstance;
use crate::bench::core::outcome::{JudgeResult, SupportGrade};
use crate::bench::synthesize::SynthOutput;
use crate::client::harness::{CheckedService, RecallOutcome};
use crate::config::Redactor;
use crate::report::baselines::CompetitorBaselines;
use crate::report::run_report::RunReport;
use crate::report::shape::BenchmarkReport;
use crate::run::{Event, Journal, Phase};

/// Drives a benchmark to completion and produces a [`BenchmarkReport`].
pub struct EvalRunner {
    config: RunSettings,
    competitor_fn: CompetitorBaselines,
    scoring: Scoring,
    manifest_publisher: ManifestPublisher,
    access: RunAccess,
    journal: Option<Journal>,
    pools: Option<PoolLimits>,
    created: CreatedSpaces,
}

impl EvalRunner {
    /// Bind a run's inputs to the checked service it acts through.
    ///
    /// # Errors
    /// Refuses a configured namespace the service does not act in, and
    /// scoring the build cannot run.
    pub fn new(inputs: &RunInputs, service: CheckedService) -> Result<Self, EvalError> {
        let config = inputs.settings().clone();
        if config.namespace() != service.namespace() {
            return Err(EvalError::Pipeline(
                "configured namespace differs from checked service namespace".into(),
            ));
        }
        let scoring = Scoring::from_bindings(inputs.judge(), inputs.synth())
            .map_err(|error| EvalError::ScoringConfiguration(Arc::new(error)))?;
        Ok(Self {
            config,
            competitor_fn: inputs.competitors(),
            scoring,
            manifest_publisher: ManifestPublisher::new(),
            journal: None,
            pools: None,
            created: CreatedSpaces::default(),
            access: RunAccess::new(
                service,
                inputs.target().clone(),
                inputs.metrics_url().cloned(),
            ),
        })
    }

    /// Attach the durable observation channel to this run and each repetition.
    #[must_use]
    pub fn with_journal(mut self, journal: Journal) -> Self {
        self.scoring.observe_retries(&journal);
        self.journal = Some(journal);
        self
    }

    /// Configure the independent admission pools for the delegated run.
    #[must_use]
    pub fn with_pools(mut self, pools: PoolLimits) -> Self {
        self.scoring.limit_provider(&pools);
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
    fn for_pass(&self, config: RunSettings, target: Option<TargetSource>) -> Self {
        Self {
            config,
            competitor_fn: self.competitor_fn,
            scoring: self.scoring.for_pass(),
            manifest_publisher: self.manifest_publisher.clone(),
            access: target.map_or_else(
                || self.access.clone(),
                |target| self.access.with_target(target),
            ),
            journal: self.journal.clone(),
            pools: self.pools,
            created: self.created.clone(),
        }
    }

    /// Delete every space the run created, each through the route that
    /// created it, retrying a deletion the server does not answer. A space
    /// left in place is named with why and stays recorded in the journal.
    pub async fn release_spaces(&self) -> SpaceRelease {
        release_spaces(
            self.access.target(),
            self.access.service(),
            self.created.take(),
            self.journal.as_ref(),
            DeleteRetry::RUN_END,
        )
        .await
    }

    /// The target of a pass that ingests the corpus and records it at
    /// `manifest`.
    fn recording(&self, manifest: &std::path::Path) -> Option<TargetSource> {
        self.access.target().recording(manifest.to_owned())
    }

    /// The target of a pass that reads the corpus recorded at `manifest`.
    fn replaying(manifest: &std::path::Path) -> TargetSource {
        TargetSource::replaying(manifest.to_owned())
    }

    /// The redactor of the run's journal.
    fn redactor(&self) -> Redactor {
        self.journal
            .as_ref()
            .map(|journal| journal.redactor().clone())
            .unwrap_or_default()
    }

    /// Compose an answer from a RECALL outcome.
    async fn synth_answer(&self, instance: &EvalInstance, outcome: &RecallOutcome) -> SynthOutput {
        self.scoring
            .synth_answer(instance, outcome, outcome.memories.len())
            .await
    }

    /// Score one answer.
    async fn judge_answer(
        &self,
        instance: &EvalInstance,
        system_answer: &str,
    ) -> (JudgeResult, bool) {
        self.scoring.judge_answer(instance, system_answer).await
    }

    /// Answer-supporting context recall — see [`crate::bench::Judge::grade_support`].
    async fn judge_support(&self, instance: &EvalInstance, retrieved: &[String]) -> SupportGrade {
        self.scoring.judge_support(instance, retrieved).await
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
