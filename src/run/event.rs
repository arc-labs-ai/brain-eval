use std::fmt;
use std::num::NonZeroUsize;

use serde::{Deserialize, Serialize};

use crate::bench::core::outcome::Verdict;

/// A pass through the dataset and its conversation (one Brain space).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SpaceKey {
    pass: NonZeroUsize,
    name: std::sync::Arc<str>,
}

impl SpaceKey {
    /// Identify a conversation within one pass.
    pub fn new(pass: NonZeroUsize, name: String) -> Self {
        Self {
            pass,
            name: name.into(),
        }
    }
}

impl fmt::Display for SpaceKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.pass, self.name.escape_debug())
    }
}

/// A space a run created, and the route that deletes it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "route", rename_all = "snake_case")]
pub enum CreatedSpace {
    /// Created through the service delegation; deleted through it.
    Delegated {
        /// The delegated selector.
        selector: String,
    },
    /// Created by the dashboard gateway; deleted through it.
    Product {
        /// The gateway space name.
        slug: String,
        /// The delegated selector the gateway returned.
        selector: String,
    },
}

impl CreatedSpace {
    /// The delegated selector of the space.
    #[must_use]
    pub fn selector(&self) -> &str {
        match self {
            Self::Delegated { selector } | Self::Product { selector, .. } => selector,
        }
    }
}

/// Work whose completion can be recovered from the journal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
    /// Create or reopen the space.
    Provision,
    /// All write receipts for a space can be recovered from disk.
    Ingest,
    /// One source turn. Session and turn ordinals refer to the selected input.
    Write {
        /// Source session ordinal.
        session: usize,
        /// Source turn ordinal.
        turn: usize,
    },
    /// Wait for visible space state.
    Settle,
    /// Read one question, identified by its selected dataset ordinal.
    Read(usize),
    /// Produce the answer.
    Answer(usize),
    /// Judge the answer and context.
    Judge(usize),
    /// Record the question outcome, including an ungraded retrieval-only read.
    FinishQuestion(usize),
    /// Aggregate a space's results.
    Score,
}

/// Durable state of a unit. An absent unit has no recorded execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitState {
    /// Execution has begun.
    Running,
    /// Brain acknowledged an ENCODE and assigned this write position.
    Acknowledged(u64),
    /// The unit's work finished.
    Done,
    /// Execution failed with a classified cause.
    Failed(Failure),
}

/// Stages of the current runner.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// The run has a durable identity and is preparing its inputs.
    #[default]
    Preparing,
    /// Open spaces and submit writes, or check replay access.
    Provisioning,
    /// Ingest the selected corpus.
    Writing,
    /// Observe settlement.
    Settling,
    /// Read, synthesize and grade.
    Reading,
    /// Measure recall on the settled corpus at concurrency one.
    MeasuringLatency,
    /// Aggregate scores.
    Scoring,
    /// Publish report artifacts.
    Publishing,
    /// Reports and verification finished.
    Completed,
    /// Run failed.
    Failed,
    /// Operator interrupted execution.
    Interrupted,
}

impl Phase {
    /// Whether the journal can receive no more work events.
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Interrupted)
    }
}

impl fmt::Display for Phase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let value = match self {
            Self::Preparing => "preparing",
            Self::Provisioning => "provisioning",
            Self::Writing => "writing",
            Self::Settling => "settling",
            Self::Reading => "reading",
            Self::MeasuringLatency => "measuring latency",
            Self::Scoring => "scoring",
            Self::Publishing => "publishing",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Interrupted => "interrupted",
        };
        f.write_str(value)
    }
}

/// Stable, credential-free failure labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Failure {
    /// Space access or creation failed.
    Provision,
    /// Brain refused an ENCODE.
    Write,
    /// Brain reported a permanent provider failure.
    PermanentProviderFailure,
    /// Brain exhausted extraction retries.
    RetryExhausted,
    /// Brain could not publish derived data.
    PublicationFailed,
    /// Brain rejected invalid extraction input.
    InvalidData,
    /// Space status did not confirm successful settlement.
    Settlement,
    /// Retrieval failed.
    Recall,
    /// The CLI could not finish the run.
    Run,
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Provision => "provision",
            Self::Write => "write",
            Self::PermanentProviderFailure => "permanent_provider_failure",
            Self::RetryExhausted => "retry_exhausted",
            Self::PublicationFailed => "publication_failed",
            Self::InvalidData => "invalid_data",
            Self::Settlement => "settlement",
            Self::Recall => "recall",
            Self::Run => "run",
        };
        f.write_str(label)
    }
}

/// One observed or scheduled operation in the run. Payloads carry IDs and
/// measurements only. Provider responses and question content belong to reports.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
#[allow(missing_docs)]
pub enum Event {
    PhaseChanged {
        phase: Phase,
    },
    RunResumed,
    SpaceSelected {
        space: SpaceKey,
        questions: usize,
        writes: usize,
    },
    UnitStarted {
        space: SpaceKey,
        unit: Unit,
    },
    UnitDone {
        space: SpaceKey,
        unit: Unit,
    },
    UnitFailed {
        space: SpaceKey,
        unit: Unit,
        cause: Failure,
    },
    WriteWindowOpened {
        space: SpaceKey,
        capacity: usize,
    },
    WriteAcked {
        space: SpaceKey,
        session: usize,
        turn: usize,
        lsn: u64,
    },
    /// The space status settled through the write; its lifecycle terminal
    /// was never observed.
    WriteSettledUnobserved {
        space: SpaceKey,
        session: usize,
        turn: usize,
        memory_id: String,
    },
    MemorySettled {
        space: SpaceKey,
        session: usize,
        turn: usize,
        lag_ms: u64,
    },
    ExtractionFailed {
        space: SpaceKey,
        session: usize,
        turn: usize,
        cause: Failure,
    },
    SpaceSettled {
        space: SpaceKey,
    },
    DiagnosticSpaceDrained {
        space: SpaceKey,
    },
    RecallDone {
        space: SpaceKey,
        question: usize,
        latency_ms: u64,
    },
    QuestionJudged {
        space: SpaceKey,
        question: usize,
        category: String,
        verdict: Verdict,
    },
    QuestionFailed {
        space: SpaceKey,
        question: usize,
        category: String,
        verdict: Verdict,
        cause: Failure,
    },
    ProviderThrottled,
    ProviderRetried,
    BrainMetrics {
        extraction_queue: u64,
        llm_in_flight: u64,
    },
    RunFailed {
        unit: Option<(SpaceKey, Unit)>,
        cause: Failure,
    },
    /// The run created this space; it stays the run's until deleted.
    SpaceCreated {
        space: SpaceKey,
        created: CreatedSpace,
    },
    /// A space the run created was deleted. Recorded after the run ended
    /// too, by `cleanup`.
    SpaceDeleted {
        selector: String,
    },
}
