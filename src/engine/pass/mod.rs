//! One pass of a run, as phases whose order the types enforce.
//!
//! A [`RunPass`] is planned (the report's protocol and the corpus
//! identity), then provisioned (the target verified and every conversation
//! given its space). Each phase consumes the one before it, so no pass can
//! write before its spaces are chosen.

mod direct;
mod ledger;
mod planned;
mod provisioned;

pub use ledger::CorpusLedger;
pub use planned::Planned;
pub use provisioned::{ConversationPlan, PlannedSpace, Provisioned};

use std::num::NonZeroUsize;

use super::{EvalRunner, PreparedDataset};
use crate::bench::core::benchmark::{Benchmark, EvalError};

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
