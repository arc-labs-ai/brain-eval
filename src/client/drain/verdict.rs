//! What a wait concludes, what it records, and the envelope it concludes
//! within.

use std::time::Duration;

use serde::{Deserialize, Serialize};

mod outcome;
mod reason;

pub use outcome::{DrainNotSettled, DrainOutcome};
pub use reason::DrainVerdict;

/// The drain-barrier record — what the async write pipeline had produced
/// when reads were allowed to start.
///
/// This is the whole of what a run report keeps of a wait: `engine`
/// stores [`DrainOutcome::stats`] and discards the rest. So everything a
/// reporter needs in order to say WHY the barrier gave up has to be in here,
/// which is why [`Self::verdict`] travels alongside [`Self::flushed`] and
/// why the two counters are optional rather than zero-initialised.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrainBarrierStats {
    /// `brain_extractor_items_written_total` when the wait ended (all item
    /// kinds). For resolved metrics, `None` denotes an absent or invalid counter.
    ///
    /// All kinds: this is the whole metric family, while
    /// `ExtractionHealth` filters on `item_kind=` and reports three of them.
    /// The family also carries `Mention` and `HyPe`, which is why the two
    /// read 5315 against 675 entity + statement + relation rows on the same
    /// LoCoMo run in `reports/conv26-final`. They are not comparable
    /// figures, however adjacent a report prints them.
    pub extractor_items_written: Option<u64>,
    /// `brain_statement_embed_rows_embedded_total` when the wait ended.
    ///
    /// Sampled alongside [`Self::extractor_items_written`]. Each resolved
    /// counter is reported only when its own measurement is available.
    pub statement_rows_embedded: Option<u64>,
    /// `true` if the pipeline was observed settled; `false` if the wait
    /// stopped for any other reason — which one is [`Self::verdict`],
    /// because this field alone cannot distinguish "the queues were still
    /// full" from "the metrics endpoint never answered".
    pub flushed: bool,
    /// Why the wait ended. Mirrors [`DrainOutcome::verdict`], and
    /// [`Self::flushed`] is `verdict.settled()`.
    pub verdict: DrainVerdict,
}

impl DrainBarrierStats {
    /// Record an Ack completion gap at the read boundary without scrape counters.
    #[must_use]
    pub fn declared_stages_unconfirmed_at_read() -> Self {
        Self {
            extractor_items_written: None,
            statement_rows_embedded: None,
            flushed: false,
            verdict: DrainVerdict::DeclaredStagesUnconfirmedAtRead,
        }
    }
}

#[cfg(test)]
impl DrainBarrierStats {
    /// A record of `verdict` with no counters read.
    #[must_use]
    pub fn verdict_only(verdict: DrainVerdict) -> Self {
        Self {
            extractor_items_written: None,
            statement_rows_embedded: None,
            flushed: verdict.settled(),
            verdict,
        }
    }
}

/// Poll cadence. The barrier reads a queue depth, so it can afford to look
/// often and finish the moment the queues are empty.
pub const DRAIN_INTERVAL: Duration = Duration::from_millis(250);

/// Consecutive all-empty observations required before declaring the pipeline
/// settled.
///
/// One zero is not enough: there is a window between ENCODE acking and the
/// extractor dequeuing where every queue is legitimately empty and the work
/// has not started. Four polls (1 s) span that handoff.
pub const DRAIN_STABLE_POLLS: u32 = 4;

/// Floor before any verdict, so the workers have demonstrably picked up.
pub const DRAIN_MIN_WAIT: Duration = Duration::from_secs(1);

/// Hard cap. Reaching it is reported as [`DrainVerdict::QueuesNotEmpty`]
/// (`flushed: false`) so a report can never silently claim a settled read it
/// did not get.
pub const DRAIN_MAX_WAIT: Duration = Duration::from_secs(600);

/// Consecutive polls with no HyPE write required before a settled verdict.
///
/// An empty worker queue is not quiescence. The extractor's
/// `run_hype_refresh_sweep` revisits already-encoded memories round-robin
/// on its one-second cycle and regenerates a memory's question vectors
/// whenever its neighbourhood changed — tombstoning the old points and
/// inserting new ones, inside a cycle that leaves no queue depth behind.
/// The semantic lane scores a memory as `max(direct cosine, best HyPE
/// cosine)`, so a regenerated question moves a memory's score and its lane
/// membership: three read-only runs over one "static" LoCoMo corpus drifted
/// monotonically, 0.6281 → 0.6482 → 0.6734, with 74 cases of the same
/// memory and question reporting a different cosine.
///
/// brain folds HyPE writes into `items_written_total` so that this barrier
/// waits for HyPE as well as for the queues.
///
/// Forty polls is 10 s at [`DRAIN_INTERVAL`], ten of the sweep's cycles. It
/// is a bound, not a proof: a full round-robin pass is not observable from
/// outside, so what would settle this exactly is a server-side counter of
/// completed sweep passes (or a gauge for "the last full pass regenerated
/// nothing"), which the server does not expose today.
pub const DRAIN_HYPE_QUIET_POLLS: u32 = 40;

/// The timing envelope of one wait.
///
/// Separate from the constants so a test can exercise the give-up paths
/// without waiting out [`DRAIN_MAX_WAIT`]. Those paths are the ones that
/// decide whether a run's numbers mean anything, so they have to be
/// reachable in a unit test.
#[derive(Debug, Clone, Copy)]
pub struct DrainLimits {
    /// Delay between scrapes.
    pub interval: Duration,
    /// Consecutive empty-queue observations required to declare settled.
    pub stable_polls: u32,
    /// Minimum wait before any settled verdict.
    pub min_wait: Duration,
    /// Hard cap on the whole wait.
    pub max_wait: Duration,
    /// Consecutive polls without a HyPE write required before settling —
    /// see [`DRAIN_HYPE_QUIET_POLLS`].
    pub hype_quiet_polls: u32,
}

impl DrainLimits {
    /// The production envelope, from the `DRAIN_*` constants.
    pub const DEFAULT: Self = Self {
        interval: DRAIN_INTERVAL,
        stable_polls: DRAIN_STABLE_POLLS,
        min_wait: DRAIN_MIN_WAIT,
        max_wait: DRAIN_MAX_WAIT,
        hype_quiet_polls: DRAIN_HYPE_QUIET_POLLS,
    };
}

impl Default for DrainLimits {
    fn default() -> Self {
        Self::DEFAULT
    }
}
