//! What a wait concludes, what it records, and the envelope it concludes
//! within.

use std::time::Duration;

use serde::{Deserialize, Serialize};

mod outcome;
mod reason;

pub use outcome::{DrainNotSettled, DrainOutcome};
pub use reason::DrainVerdict;

/// The drain-barrier plateau — what the async write pipeline had produced
/// when reads were allowed to start.
///
/// This is the whole of what a run report keeps of a wait: `engine`
/// stores [`DrainOutcome::stats`] and discards the rest. So everything a
/// reporter needs in order to say WHY the barrier gave up has to be in here,
/// which is why [`Self::verdict`] travels alongside [`Self::flushed`] and
/// why the two counters are optional rather than zero-initialised.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DrainBarrierStats {
    /// `brain_extractor_items_written_total` at the plateau (all item
    /// kinds). For resolved metrics, `None` denotes an absent or invalid counter.
    ///
    /// All kinds: this is the whole metric family, while
    /// `ExtractionHealth` filters on `item_kind=` and reports three of them.
    /// The family also carries `Mention` and `HyPe`, which is why the two
    /// read 5315 against 675 entity + statement + relation rows on the same
    /// LoCoMo run in `reports/conv26-final`. They are not comparable
    /// figures, however adjacent a report prints them.
    pub extractor_items_written: Option<u64>,
    /// `brain_statement_embed_rows_embedded_total` at the plateau.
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
    ///
    /// `None` only in an artifact written before this field existed: every
    /// return path in [`drain_write_path_with`] sets it. Reports and corpus
    /// manifests in `reports/` are read back by later runs, so the absence
    /// has to deserialise as "not recorded" rather than as a parse error.
    ///
    /// [`drain_write_path_with`]: super::drain_write_path_with
    pub verdict: Option<DrainVerdict>,
}

impl DrainBarrierStats {
    /// Record an Ack completion gap at the read boundary without scrape counters.
    #[must_use]
    pub fn declared_stages_unconfirmed_at_read() -> Self {
        Self {
            verdict: Some(DrainVerdict::DeclaredStagesUnconfirmedAtRead),
            ..Self::default()
        }
    }
}

/// Poll cadence. The barrier now reads a queue depth rather than guessing
/// from a counter plateau, so it can afford to look often and finish the
/// moment the queues are empty.
pub const DRAIN_INTERVAL: Duration = Duration::from_millis(250);

/// Consecutive all-empty observations required before declaring the pipeline
/// settled.
///
/// One zero is not enough: there is a window between ENCODE acking and the
/// extractor dequeuing where every queue is legitimately empty and the work
/// has not started. Four polls (1 s) spans that handoff while costing a
/// fraction of the old 60 s plateau.
pub const DRAIN_STABLE_POLLS: u32 = 4;

/// Floor before any verdict, so the workers have demonstrably picked up.
pub const DRAIN_MIN_WAIT: Duration = Duration::from_secs(1);

/// Hard cap. Reaching it is reported as [`DrainVerdict::QueuesNotEmpty`]
/// (`flushed: false`) so a report can never silently claim a settled read it
/// did not get.
pub const DRAIN_MAX_WAIT: Duration = Duration::from_secs(600);

/// How long the counter-plateau fallback needs to see no movement. Only
/// reached on a server that publishes no queue-depth gauge.
pub const DRAIN_PLATEAU_WINDOW: Duration = Duration::from_secs(60);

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
/// brain's own metric documentation records the contract this restores —
/// HyPE writes were folded into `items_written_total` *so that* this
/// barrier, which then watched that counter plateau, would also wait for
/// HyPE. Switching the barrier to queue depth silently dropped it.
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
    /// How long counters must not move for the no-gauge fallback to accept.
    pub plateau_window: Duration,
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
        plateau_window: DRAIN_PLATEAU_WINDOW,
        hype_quiet_polls: DRAIN_HYPE_QUIET_POLLS,
    };
}

/// Consecutive no-movement polls the plateau fallback needs. At least
/// one, so a degenerate window cannot make the fallback accept the first
/// reading it sees; unreachable for a zero interval, because a wait that
/// does not advance time cannot infer anything from time passing.
pub fn plateau_polls(limits: &DrainLimits) -> u32 {
    let interval = limits.interval.as_secs_f64();
    if interval <= 0.0 {
        return u32::MAX;
    }
    ((limits.plateau_window.as_secs_f64() / interval) as u32).max(1)
}

impl Default for DrainLimits {
    fn default() -> Self {
        Self::DEFAULT
    }
}
