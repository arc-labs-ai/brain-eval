//! Why a wait stopped waiting, and what each verdict proves.

use serde::{Deserialize, Serialize};

#[cfg(doc)]
use super::{DrainBarrierStats, DrainLimits, DrainOutcome, DRAIN_HYPE_QUIET_POLLS};

/// Why a wait stopped waiting.
///
/// Distinguishes measured settlement, a failed wait, and absent observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DrainVerdict {
    /// Proved: every background stage that every write in this run declared
    /// outstanding at ENCODE reported a completion on SUBSCRIBE, matched by
    /// the `memory_id` of the write that declared it, and no HyPE question
    /// vector was written for [`DrainLimits::hype_quiet_polls`].
    ///
    /// This proves the declared work for THOSE writes finished. It does not
    /// prove the server is idle, and it says nothing about work no write
    /// declared — the HyPE refresh sweep in particular, which is bounded
    /// here only by the same quiescence window every other settled verdict
    /// uses ([`DRAIN_HYPE_QUIET_POLLS`]: a bound, not a proof).
    ///
    /// Reached without consulting the queue-depth gauge, so a server-wide
    /// queue that still holds work no write in this run declared does not
    /// refuse it.
    StagesCompleted,
    /// Proved: every write-path worker reported an empty queue for
    /// [`DrainLimits::stable_polls`] consecutive polls, and no HyPE
    /// question vector was written for [`DrainLimits::hype_quiet_polls`].
    QueuesEmpty,
    /// Inferred: the server published no queue-depth gauge (or stopped
    /// publishing one), and the progress counters did not move for
    /// [`DrainLimits::plateau_window`]. "Nothing happened lately, so
    /// probably nothing will" — weaker than [`Self::QueuesEmpty`], which is
    /// why [`DrainOutcome::proved`] excludes it.
    CounterPlateau,
    /// Gave up: the server went quiet — the queues emptied, or the counters
    /// stopped moving — while a background stage a write in this run
    /// declared outstanding had still not reported a completion, or the
    /// completion stream had ended before the declared stages could be
    /// reconciled.
    ///
    /// This is the settlement the barrier used to claim. A quiet server with
    /// an unreported declared stage is that work having been dropped rather
    /// than done, so the run's reads were taken over a graph that was never
    /// finished being built.
    ///
    /// Replaces [`Self::QueuesEmpty`] or [`Self::CounterPlateau`] only. It
    /// never displaces a give-up, which names something the ledger cannot.
    StagesUnreported,
    /// An accepted Ack declared a stage whose completion was unconfirmed when reads started.
    DeclaredStagesUnconfirmedAtRead,
    /// Gave up: the gauge was readable and the queues still held work at the
    /// cap. The honest reading of a run that continues past this is that its
    /// reads raced extraction.
    QueuesNotEmpty,
    /// Gave up: the queues were empty but the HyPE refresh sweep was still
    /// regenerating question vectors at the cap. The corpus was not static,
    /// so a read taken here and a read taken later are not measurements of
    /// the same store — see [`DRAIN_HYPE_QUIET_POLLS`].
    HypeStillRefreshing,
    /// Gave up: no gauge was ever published and the counters were still
    /// moving at the cap — the pipeline was demonstrably still working.
    CountersStillMoving,
    /// Gave up: the gauge was published and then vanished (a server restart
    /// mid-wait), and the counter fallback did not converge either. The
    /// corpus itself is suspect, not just the barrier.
    GaugeLost,
    /// Gave up: not one scrape succeeded, so nothing about the pipeline was
    /// observed. Reported separately because the cause is almost always a
    /// wrong metrics address rather than a slow server, and because the zero
    /// counters that accompany it are an absence of data, not a measurement.
    NeverScraped,
    /// The run had no configured endpoint or could not complete observation.
    Unobserved,
}

impl DrainVerdict {
    /// Whether the pipeline was observed settled, proved or inferred. This
    /// is what [`DrainBarrierStats::flushed`] carries.
    #[must_use]
    pub const fn settled(self) -> bool {
        matches!(
            self,
            Self::StagesCompleted | Self::QueuesEmpty | Self::CounterPlateau
        )
    }

    /// Whether settlement was PROVED — from the completion events the run's
    /// own writes declared, or from the scheduler's own queue depth — rather
    /// than inferred from counters standing still.
    #[must_use]
    pub const fn proved(self) -> bool {
        matches!(self, Self::StagesCompleted | Self::QueuesEmpty)
    }

    /// One clause naming what was observed, for a message or a report line.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StagesCompleted => {
                "every background stage this run's writes declared reported a completion, \
                 and the HyPE refresh sweep wrote nothing for the quiescence window"
            }
            Self::StagesUnreported => {
                "the server went quiet while a background stage this run's writes declared \
                 had still not reported a completion, so the declared derivation cannot be \
                 shown to have finished"
            }
            Self::DeclaredStagesUnconfirmedAtRead => {
                "write-path completion was unattested when reads started because declared Ack \
                 stages remained unconfirmed"
            }
            Self::QueuesEmpty => "every write-path queue was empty",
            Self::CounterPlateau => "the progress counters stopped moving (no queue-depth gauge)",
            Self::QueuesNotEmpty => "the write-path queues still held work",
            Self::HypeStillRefreshing => {
                "the queues were empty but the HyPE refresh sweep was still regenerating \
                 question vectors, so the corpus was still changing under the read path"
            }
            Self::CountersStillMoving => "the progress counters were still moving",
            Self::GaugeLost => "the queue-depth gauge stopped being published mid-wait",
            Self::Unobserved => "write-path settlement was unobserved",
            Self::NeverScraped => "the metrics endpoint never answered a single scrape",
        }
    }
}
