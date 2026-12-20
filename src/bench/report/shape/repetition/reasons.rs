//! Typed refusals of a repeated series and of one contributing run.

use serde::{Deserialize, Serialize};

use crate::bench::score::metrics::SignalMetric;
use crate::client::drain::DrainVerdict;

use super::super::comparability::ProtocolBlockReason;

/// Construction refuses an empty or incompatible measurement series.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RepeatedReportError {
    /// No raw run was supplied.
    #[error("repeated report requires at least one run")]
    Empty,
    /// The tolerance cannot describe a finite nonnegative spread.
    #[error("repeated report tolerance must be finite and nonnegative")]
    InvalidTolerance,
    /// A run declares a different corpus or measurement protocol.
    #[error("repetition {run_index} has incompatible {field}")]
    IncompatibleRun {
        /// One-based index in the supplied series.
        run_index: usize,
        /// Declared identity component that differs.
        field: &'static str,
    },
    /// A finalized series cannot count as one raw observation.
    #[error("repetition {run_index} is already a finalized series")]
    AlreadyRepeated {
        /// One-based index of the already finalized report.
        run_index: usize,
    },
}

/// Evidence from one raw run that prevents publication of the series.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RepetitionBlockReason {
    /// At least one task failed during execution.
    FailedTasks {
        /// Number of affected tasks.
        count: usize,
    },
    /// The fixed task set has missing result records.
    MissingTasks {
        /// Number of affected tasks.
        count: usize,
    },
    /// A task has more than one result record.
    DuplicatedTasks {
        /// Number of affected tasks.
        count: usize,
    },
    /// At least one conversation failed ENCODE.
    FailedIngest {
        /// Number of conversations whose ingest failed.
        conversations: usize,
        /// Original ingest failure detail, when recorded.
        cause: Option<String>,
    },
    /// Fresh memories lack successful extraction.
    IncompleteDerivation {
        /// Memories with an explicitly failed derivation.
        failed: usize,
        /// Memories whose successful derivation was never observed.
        unobserved: usize,
        /// Live timeouts recorded separately from blocking incomplete work.
        timed_out: usize,
    },
    /// Recorded observations do not prove task completeness.
    UnknownCompleteness,
    /// The write path was not observed settled.
    UnsettledDrain {
        /// Recorded drain conclusion; absence remains unrecorded.
        verdict: Option<DrainVerdict>,
    },
    /// A contributing run fails a protocol comparison condition.
    Protocol {
        /// Typed protocol condition that failed.
        reason: ProtocolBlockReason,
    },
    /// The declared selected-question identity was unavailable or invalid.
    UnobservedQuestionSelection,
    /// Available result rows do not establish the declared selected population.
    IncompleteQuestionPopulation,
    /// No contributing handshake supplied this run's server build identity.
    UnobservedBuild,
    /// The declared signal has no measured population.
    MissingSignal {
        /// Signal metric declared by the benchmark.
        metric: SignalMetric,
    },
    /// The declared signal is not a finite measurement.
    NonfiniteSignal {
        /// Signal metric declared by the benchmark.
        metric: SignalMetric,
    },
}

impl std::fmt::Display for RepetitionBlockReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FailedTasks { count } => write!(f, "{count} failed task(s)"),
            Self::MissingTasks { count } => write!(f, "{count} missing task(s)"),
            Self::DuplicatedTasks { count } => write!(f, "{count} duplicated task(s)"),
            Self::FailedIngest { conversations, cause } => {
                write!(f, "{conversations} conversation(s) failed ingest")?;
                if let Some(cause) = cause { write!(f, ": {cause}")?; }
                Ok(())
            }
            Self::IncompleteDerivation { failed, unobserved, timed_out } => write!(f,
                "incomplete extraction: {failed} failed, {unobserved} unobserved ({timed_out} live timeouts recorded separately)"),
            Self::UnknownCompleteness => f.write_str("task completeness not proven"),
            Self::UnsettledDrain { verdict } => write!(f, "write path not settled: {}",
                verdict.map_or("verdict not recorded", DrainVerdict::as_str)),
            Self::Protocol { reason } => f.write_str(reason.description()),
            Self::UnobservedQuestionSelection => f.write_str("selected question population was not observed"),
            Self::IncompleteQuestionPopulation => f.write_str("result question population is incomplete or inconsistent"),
            Self::UnobservedBuild => f.write_str("server build was not observed"),
            Self::MissingSignal { .. } => f.write_str("declared measured signal missing"),
            Self::NonfiniteSignal { .. } => f.write_str("declared measured signal nonfinite"),
        }
    }
}
