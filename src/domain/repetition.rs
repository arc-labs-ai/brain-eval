//! How many times a run observes its result, over what, and how much spread
//! the stability gate tolerates.

use std::fmt;
use std::num::NonZeroU16;
use std::str::FromStr;

use super::target::RunTarget;

/// The most repetitions one run performs.
pub const MAX_REPETITIONS: u16 = 1_000;

/// Why a repetition policy was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RepetitionError {
    /// The count is zero or above [`MAX_REPETITIONS`].
    #[error("requires between 1 and {MAX_REPETITIONS} repetitions")]
    Count,
    /// The scope is neither `read` nor `full`.
    #[error("requires read or full")]
    Scope,
    /// The tolerance is negative or not finite.
    #[error("requires a nonnegative finite number")]
    Tolerance,
    /// A target the run does not create is observed once.
    #[error("requires repetitions = 1 for an existing or recorded target")]
    SharedTarget,
    /// Full-scope repetitions rebuild the corpus, which a recorded manifest
    /// pins to one ingest.
    #[error("cannot be used with more than one full-scope repetition")]
    ManifestRebuilt {
        /// The manifest setting refused.
        setting: &'static str,
    },
}

impl RepetitionError {
    /// The setting the refusal is reported against.
    #[must_use]
    pub const fn setting(&self) -> &'static str {
        match self {
            Self::Count => "repeat.count",
            Self::Scope => "repeat.scope",
            Self::Tolerance => "repeat.tolerance",
            Self::SharedTarget => "target",
            Self::ManifestRebuilt { setting } => setting,
        }
    }
}

/// What a repetition repeats.
///
/// [`Self::Read`] holds the corpus fixed and bounds retrieval and scoring
/// variance only, so its band is a floor on the real spread and is never
/// quoted as reproducibility; [`Self::Full`] re-ingests per repetition and
/// also bounds corpus-building variance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RepeatScope {
    /// Repeat reads over one ingested corpus.
    #[default]
    Read,
    /// Repeat ingest and reads.
    Full,
}

impl RepeatScope {
    /// Stable identifier recorded in reports.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Full => "full",
        }
    }
}

impl FromStr for RepeatScope {
    type Err = RepetitionError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text {
            "read" => Ok(Self::Read),
            "full" => Ok(Self::Full),
            _ => Err(RepetitionError::Scope),
        }
    }
}

impl fmt::Display for RepeatScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// The accuracy spread across repetitions the stability gate accepts.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Tolerance(f64);

impl Tolerance {
    /// A nonnegative finite spread.
    ///
    /// # Errors
    /// Refuses a negative or non-finite value.
    pub fn new(spread: f64) -> Result<Self, RepetitionError> {
        if !spread.is_finite() || spread < 0.0 {
            return Err(RepetitionError::Tolerance);
        }
        Ok(Self(spread))
    }

    /// The spread.
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }
}

/// A run's repetition policy, valid for its target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Repetition {
    count: NonZeroU16,
    scope: RepeatScope,
    tolerance: Tolerance,
}

impl Repetition {
    /// One observation.
    #[must_use]
    pub const fn once() -> Self {
        Self {
            count: NonZeroU16::MIN,
            scope: RepeatScope::Read,
            tolerance: Tolerance(0.0),
        }
    }

    /// `count` observations of `scope` against `target`.
    ///
    /// # Errors
    /// Refuses a count outside `1..=MAX_REPETITIONS`, more than one
    /// observation of an existing or recorded target, and more than one
    /// full-scope observation of a corpus recorded to or replayed from a
    /// manifest.
    pub fn new(
        count: u16,
        scope: RepeatScope,
        tolerance: Tolerance,
        target: &RunTarget,
    ) -> Result<Self, RepetitionError> {
        let count = NonZeroU16::new(count)
            .filter(|count| count.get() <= MAX_REPETITIONS)
            .ok_or(RepetitionError::Count)?;
        if count.get() > 1 {
            match target {
                RunTarget::Existing(_) | RunTarget::Recorded(_) => {
                    return Err(RepetitionError::SharedTarget)
                }
                RunTarget::Fresh(fresh)
                    if fresh.record().is_some() && scope == RepeatScope::Full =>
                {
                    return Err(RepetitionError::ManifestRebuilt {
                        setting: "target.record",
                    })
                }
                RunTarget::Replay(_) if scope == RepeatScope::Full => {
                    return Err(RepetitionError::ManifestRebuilt { setting: "target" })
                }
                RunTarget::Fresh(_) | RunTarget::Replay(_) => {}
            }
        }
        Ok(Self {
            count,
            scope,
            tolerance,
        })
    }

    /// How many observations.
    #[must_use]
    pub const fn count(&self) -> NonZeroU16 {
        self.count
    }

    /// What each observation repeats.
    #[must_use]
    pub const fn scope(&self) -> RepeatScope {
        self.scope
    }

    /// The spread the stability gate accepts.
    #[must_use]
    pub const fn tolerance(&self) -> Tolerance {
        self.tolerance
    }
}

#[cfg(test)]
mod tests;
