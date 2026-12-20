//! The run's discrete mode selections: output format, ENCODE completion
//! policy, retrieval arm and stability repetition scope.

use serde::{Deserialize, Serialize};

/// Output format selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReporterKind {
    /// Machine-readable JSON.
    Json,
    /// ASCII-table text summary.
    Text,
    /// Self-contained HTML page (all CSS inlined, no external requests).
    Html,
}

/// Completion policy for benchmark ENCODE requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum IngestWaitMode {
    /// Wait for embedding and index insertion before acknowledging the write.
    Derived,
    /// Return after the durable write acknowledgement, before derivation.
    #[default]
    Ack,
}

impl IngestWaitMode {
    /// Stable identifier recorded in benchmark reports.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Derived => "derived",
            Self::Ack => "ack",
        }
    }
}

/// Retrieval control arm used to bracket the measured system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalArm {
    /// The normal benchmark retrieval path.
    Measured,
    /// No retrieved memories; establishes the no-memory floor.
    None,
    /// Gold-evidence retrieval; establishes the answer-model ceiling.
    Oracle,
    /// Retrieval of another instance's evidence; proves the metric responds
    /// to irrelevant context rather than rewarding answer-model priors.
    Shuffled,
}

impl EvalArm {
    /// Return the arm's stable string identifier, used in report JSON and accepted by `run.arms`.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::None => "none",
            Self::Oracle => "oracle",
            Self::Shuffled => "shuffled",
        }
    }
}

/// Whether repeated stability observations reuse one corpus or rebuild it.
///
/// The distinction is the whole value of the figure, not a performance knob.
/// [`Self::Read`] holds the corpus fixed and varies only retrieval and
/// scoring, so it bounds READ variance; [`Self::Full`] re-ingests per
/// repetition, so it also bounds the corpus the extractors happened to build.
/// On LoCoMo the read-only spread alone is 0.045 accuracy, which is already
/// wider than most retrieval changes worth making — so a `Read`-scope band is
/// useful, but it is a floor on the real spread and must never be quoted as
/// reproducibility. Only [`Self::Full`] bounds that.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RepeatScope {
    /// Repeat reads over one ingested corpus.
    #[default]
    Read,
    /// Repeat ingest and reads, including corpus-building variance.
    Full,
}

impl RepeatScope {
    /// Stable identifier recorded in benchmark reports.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Full => "full",
        }
    }

    /// Heading that identifies exactly what the stability gate bounds.
    ///
    /// The per-figure verdict wording lives with the report assembly, in
    /// the nonempty first-plus-rest implementation behind
    /// [`crate::bench::report::build_stability_report`]. There was a
    /// second copy of it here that no renderer called and whose Read/stable
    /// arm read "stable — read repetitions only" where the live one reads "do
    /// not quote as reproducible": two verdicts for one state, one of them
    /// quotable. Keep one.
    #[must_use]
    pub const fn stability_heading(self) -> &'static str {
        match self {
            Self::Read => "Stability gate (read repetitions over a single ingest)",
            Self::Full => "Stability gate (full ingest and read repetitions)",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RepeatScope;

    #[test]
    fn repeat_scope_heading_states_what_is_covered() {
        assert!(RepeatScope::Read
            .stability_heading()
            .contains("single ingest"));
        assert!(RepeatScope::Full
            .stability_heading()
            .contains("full ingest"));
    }
}
