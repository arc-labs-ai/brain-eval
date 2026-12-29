//! What a run captures beside its scores.

use std::fmt;
use std::str::FromStr;

use super::scoring::ScoringMode;
use super::target::RunTarget;

/// Why a trace set was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TraceError {
    /// A name is not `write`, `stages` or `full`.
    #[error("accepts write, stages and full")]
    Name,
    /// A scored run that ingests needs terminal stage evidence for every
    /// write it scores against.
    #[error("scored runs that ingest require terminal stage evidence")]
    StagesRequired,
}

impl TraceError {
    /// The setting the refusal is reported against.
    #[must_use]
    pub const fn setting(&self) -> &'static str {
        "trace"
    }
}

/// One kind of capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trace {
    /// Per-write request and outcome records.
    Write,
    /// Subscription to write stage events up to their terminal stage.
    Stages,
    /// Full per-question recall and answer payloads.
    Full,
}

impl Trace {
    const ALL: [Self; 3] = [Self::Write, Self::Stages, Self::Full];

    /// Stable identifier used in configuration and plans.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Write => "write",
            Self::Stages => "stages",
            Self::Full => "full",
        }
    }

    const fn bit(self) -> u8 {
        match self {
            Self::Write => 1,
            Self::Stages => 2,
            Self::Full => 4,
        }
    }
}

impl FromStr for Trace {
    type Err = TraceError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|trace| trace.id() == text)
            .ok_or(TraceError::Name)
    }
}

/// The captures a run performs, valid for its target and scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceSet(u8);

impl TraceSet {
    /// The given captures.
    ///
    /// # Errors
    /// Refuses a set without [`Trace::Stages`] when the run ingests and is
    /// fully scored.
    pub fn new(
        traces: impl IntoIterator<Item = Trace>,
        target: &RunTarget,
        scoring: &ScoringMode,
    ) -> Result<Self, TraceError> {
        let set = Self(traces.into_iter().fold(0, |bits, trace| bits | trace.bit()));
        if !set.contains(Trace::Stages)
            && target.ingest().is_some()
            && matches!(scoring, ScoringMode::Full(_))
        {
            return Err(TraceError::StagesRequired);
        }
        Ok(set)
    }

    /// Whether the capture is on.
    #[must_use]
    pub const fn contains(self, trace: Trace) -> bool {
        self.0 & trace.bit() != 0
    }

    /// The captures on, in `write, stages, full` order.
    pub fn iter(self) -> impl Iterator<Item = Trace> {
        Trace::ALL
            .into_iter()
            .filter(move |trace| self.contains(*trace))
    }
}

impl fmt::Display for TraceSet {
    /// Comma-separated ids, as accepted on input.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (at, trace) in self.iter().enumerate() {
            if at > 0 {
                f.write_str(",")?;
            }
            f.write_str(trace.id())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
