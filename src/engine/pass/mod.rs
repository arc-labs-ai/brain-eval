//! One pass of a run, as phases whose order the types enforce.
//!
//! A [`RunPass`] is planned (the report's protocol and the corpus
//! identity), provisioned (the target verified and every conversation
//! given its space), executed (every conversation written, settled and
//! read) and scored (metrics and reports). Each phase consumes the one
//! before it, so no pass writes before its spaces are chosen and none is
//! scored before every conversation is read.
//!
//! Within execution, conversations move through their own phases,
//! pipelined so one conversation reads while another still writes: a
//! [`ConversationPlan`] is ingested into an [`Ingested`] conversation,
//! which settles into a [`Settled`] one. Only a settled conversation can be
//! read.

mod direct;
mod executed;
mod ingested;
mod ledger;
mod planned;
mod provisioned;
mod read;
mod scored;
mod settled;
mod written;

pub use ingested::{IngestOutcome, Ingested};
pub use ledger::CorpusLedger;
pub use planned::Planned;
pub use provisioned::{ConversationPlan, PlannedSpace, Provisioned};
pub use settled::{Settled, Settlement};
pub use written::WriteLedger;

use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use tokio::sync::Semaphore;

use super::latency::sample_questions;
use super::pressure::WriteAdmission;
use super::progress::LiveProgress;
use super::scheduler::{PoolConfig, Scheduler};
use super::{EvalRunner, PreparedDataset};
use crate::bench::config::EvalArm;
use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::EvalInstance;
use crate::bench::report::run_report::QuestionRecord;
use crate::domain::TurnCap;
use crate::run::{Phase, SpaceJournal};

/// One pass of a run in phase `S`.
pub struct RunPass<'run, S> {
    run: PassRun<'run>,
    state: S,
}

impl<'run, S> RunPass<'run, S> {
    /// The pass context and the phase's state.
    pub fn into_parts(self) -> (PassRun<'run>, S) {
        (self.run, self.state)
    }
}

/// What every phase of a pass reads: the runner, the benchmark, the
/// prepared section, and which pass of how many this is.
#[derive(Clone, Copy)]
pub struct PassRun<'run> {
    runner: &'run EvalRunner,
    benchmark: &'run dyn Benchmark,
    dataset: &'run PreparedDataset,
    pass: NonZeroUsize,
    repetitions: usize,
}

impl<'run> PassRun<'run> {
    fn new(
        runner: &'run EvalRunner,
        benchmark: &'run dyn Benchmark,
        dataset: &'run PreparedDataset,
        (repetition, repetitions): (usize, usize),
    ) -> Self {
        Self {
            runner,
            benchmark,
            dataset,
            pass: NonZeroUsize::new(repetition).expect("repetitions start at one"),
            repetitions,
        }
    }

    /// The runner driving the pass.
    pub const fn runner(&self) -> &'run EvalRunner {
        self.runner
    }

    /// The benchmark being scored.
    pub const fn benchmark(&self) -> &'run dyn Benchmark {
        self.benchmark
    }

    /// The prepared dataset section.
    pub const fn dataset(&self) -> &'run PreparedDataset {
        self.dataset
    }

    /// Which pass this is, counted from one.
    pub const fn pass(&self) -> NonZeroUsize {
        self.pass
    }

    /// Passes in the run.
    pub const fn repetitions(&self) -> usize {
        self.repetitions
    }

    /// Conversations in flight at once: one when question errors stop the
    /// run, else the configured fallback bounded by the selection.
    pub fn concurrency(&self) -> usize {
        let config = &self.runner.config;
        if config.question_error_limit.is_some() {
            1
        } else {
            self.dataset.concurrency(config.concurrency)
        }
    }
}

/// A report assembly refusal as a run error.
pub fn assembly_refused(error: impl std::fmt::Display) -> EvalError {
    EvalError::Pipeline(format!("raw report assembly refused: {error}"))
}

/// What the conversations of a provisioned pass share while they are
/// written, settled and read: the admission pools, the live progress, the
/// question error budget and the pass-wide flags.
pub struct PassWork<'run> {
    run: PassRun<'run>,
    scheduler: Scheduler,
    admission: WriteAdmission,
    latency_targets: BTreeSet<usize>,
    progress: LiveProgress,
    question_errors: AtomicUsize,
    /// The first conversation's first acknowledged write admits the rest.
    first_ack: Semaphore,
    settling_started: AtomicBool,
    reading_started: AtomicBool,
    read_only: bool,
    foreign_spaces: bool,
    full_trace: bool,
    progress_arm: Option<EvalArm>,
    turns: TurnCap,
}

impl<'run> PassWork<'run> {
    /// The shared state of `run`'s conversations.
    pub fn new(
        run: PassRun<'run>,
        progress: LiveProgress,
        (read_only, foreign_spaces): (bool, bool),
        (full_trace, progress_arm): (bool, Option<EvalArm>),
    ) -> Self {
        let runner = run.runner();
        let config = &runner.config;
        let limits = runner.pools.unwrap_or_else(|| {
            PoolConfig::default().resolve(
                NonZeroUsize::new(run.concurrency()).unwrap_or(NonZeroUsize::MIN),
                None,
            )
        });
        let scheduler = Scheduler::new(limits, config.question_error_limit.is_some());
        let admission = WriteAdmission::new(scheduler.writes());
        let latency_targets = if runner.journal.is_some() && !config.verify_memory_list {
            sample_questions(run.dataset().instances().len(), limits.latency_samples()).collect()
        } else {
            BTreeSet::new()
        };
        let first_ack = Semaphore::new(0);
        if !runner.access.delegated() || read_only {
            first_ack.close();
        }
        let turns = runner.access.turn_cap();
        Self {
            run,
            scheduler,
            admission,
            latency_targets,
            progress,
            question_errors: AtomicUsize::new(0),
            first_ack,
            settling_started: AtomicBool::new(false),
            reading_started: AtomicBool::new(false),
            read_only,
            foreign_spaces,
            full_trace,
            progress_arm,
            turns,
        }
    }

    /// The runner driving the pass.
    pub const fn runner(&self) -> &'run EvalRunner {
        self.run.runner
    }

    /// The pass's ordinal among the run's repetitions.
    pub const fn pass(&self) -> NonZeroUsize {
        self.run.pass
    }

    /// The selected questions, in source order.
    pub fn instances(&self) -> &'run [EvalInstance] {
        self.run.dataset.instances()
    }

    /// The journal of one conversation's space in this pass.
    pub fn journal(&self, conversation: &str) -> Option<SpaceJournal> {
        self.runner()
            .journal
            .as_ref()
            .map(|journal| journal.space(self.run.pass, conversation))
    }

    /// Whether the run acts through the service delegation.
    pub const fn delegated(&self) -> bool {
        self.runner().access.delegated()
    }

    /// The pass's admission pools.
    pub const fn scheduler(&self) -> &Scheduler {
        &self.scheduler
    }

    /// The write admission the metrics sampler throttles.
    pub const fn admission(&self) -> &WriteAdmission {
        &self.admission
    }

    /// The live progress files.
    pub const fn progress(&self) -> &LiveProgress {
        &self.progress
    }

    /// Whether `question` is sampled for the serial latency pass.
    pub fn samples_latency(&self, question: usize) -> bool {
        self.latency_targets.contains(&question)
    }

    /// Whether the pass reads spaces without writing them.
    pub const fn read_only(&self) -> bool {
        self.read_only
    }

    /// Whether every read captures the full stage trace.
    pub const fn full_trace(&self) -> bool {
        self.full_trace
    }

    /// The arm whose rows the live progress follows.
    pub const fn progress_arm(&self) -> Option<EvalArm> {
        self.progress_arm
    }

    /// Count a finished question against the question error budget.
    ///
    /// # Errors
    /// Stops the run once the budget is spent.
    pub fn record_question_error(&self, record: &QuestionRecord) -> Result<(), EvalError> {
        if let Some(limit) = self.runner().config.question_error_limit {
            if (record.result.ingestion_failed || record.result.retrieval_failed)
                && self.question_errors.fetch_add(1, Ordering::Relaxed) + 1 >= limit.get()
            {
                return Err(EvalError::Pipeline(format!(
                    "stopped after {limit} question errors; see the live progress and logs"
                )));
            }
        }
        Ok(())
    }

    /// Record the start of reading, once per pass.
    ///
    /// # Errors
    /// A journal write failure.
    pub async fn reading(&self) -> Result<(), EvalError> {
        if self.runner().journal.is_some() && !self.reading_started.swap(true, Ordering::Relaxed) {
            self.runner().phase(Phase::Reading).await?;
        }
        Ok(())
    }
}
