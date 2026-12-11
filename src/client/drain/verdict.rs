//! What a wait concludes, what it records, and the envelope it concludes
//! within.

use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::gauges::busy_label;

/// The drain-barrier plateau — what the async write pipeline had produced
/// when reads were allowed to start.
///
/// This is the whole of what a run report keeps of a wait: `bench::runner`
/// stores [`DrainOutcome::stats`] and discards the rest. So everything a
/// reporter needs in order to say WHY the barrier gave up has to be in here,
/// which is why [`Self::verdict`] travels alongside [`Self::flushed`] and
/// why the two counters are optional rather than zero-initialised.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DrainBarrierStats {
    /// The entire `brain_extractor_items_written_total` family at the plateau.
    /// `ExtractionHealth` filters by `item_kind`, so its figures describe
    /// different populations. For resolved metrics, `None` denotes an absent
    /// or invalid counter.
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
}

impl DrainLimits {
    /// The production envelope, from the `DRAIN_*` constants.
    pub const DEFAULT: Self = Self {
        interval: DRAIN_INTERVAL,
        stable_polls: DRAIN_STABLE_POLLS,
        min_wait: DRAIN_MIN_WAIT,
        max_wait: DRAIN_MAX_WAIT,
        plateau_window: DRAIN_PLATEAU_WINDOW,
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

/// Why a wait stopped waiting.
///
/// Distinguishes measured settlement, a failed wait, and absent observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DrainVerdict {
    /// Proved: each stage this run's writes declared at ENCODE reported a
    /// completion on SUBSCRIBE, matched by memory ID.
    StagesCompleted,
    /// Proved: every write-path worker reported an empty queue for
    /// [`DrainLimits::stable_polls`] consecutive polls.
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
    /// Replaces [`Self::QueuesEmpty`] or [`Self::CounterPlateau`] only. It
    /// never displaces a give-up, which names something the ledger cannot.
    StagesUnreported,
    /// An accepted Ack declared a stage whose completion was unconfirmed when reads started.
    DeclaredStagesUnconfirmedAtRead,
    /// Gave up: the gauge was readable and the queues still held work at the
    /// cap. The honest reading of a run that continues past this is that its
    /// reads raced extraction.
    QueuesNotEmpty,
    /// Gave up: the published queue-depth gauge omitted an expected worker.
    ExpectedWorkerMissing,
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
                "every background stage this run's writes declared reported a completion"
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
            Self::ExpectedWorkerMissing => {
                "the queue-depth gauge was published without a write-path worker this barrier waits on"
            }
            Self::CountersStillMoving => "the progress counters were still moving",
            Self::GaugeLost => "the queue-depth gauge stopped being published mid-wait",
            Self::Unobserved => "write-path settlement was unobserved",
            Self::NeverScraped => "the metrics endpoint never answered a single scrape",
        }
    }
}

/// The full result of a wait: what the pipeline had produced, whether it
/// settled, why the wait ended, and how long it took.
#[derive(Debug, Clone)]
pub struct DrainOutcome {
    /// The counters at the moment the wait ended, as the report records them.
    pub stats: DrainBarrierStats,
    /// Why the wait ended.
    pub verdict: DrainVerdict,
    /// Wall time spent waiting. A give-up at the cap costs the full
    /// [`DrainLimits::max_wait`] — 600 s of the ~2100 s LoCoMo runs in
    /// `reports/` — so a caller that ignores the verdict is also paying for
    /// it.
    pub waited_ms: u64,
    /// Queued write-path work at the final observation, when the gauge was
    /// readable. The number that makes a give-up actionable.
    pub pending_at_end: Option<f64>,
    /// The workers that still had work queued at the final observation.
    /// Empty when the queues were empty or the gauge was unreadable.
    pub busy_workers: Vec<(&'static str, f64)>,
}

impl DrainOutcome {
    /// Record the final verdict and its drain evidence.
    pub fn new(
        verdict: DrainVerdict,
        counters: (Option<u64>, Option<u64>),
        waited_ms: u64,
        pending_at_end: Option<f64>,
        busy_workers: Vec<(&'static str, f64)>,
    ) -> Self {
        Self {
            stats: DrainBarrierStats {
                extractor_items_written: counters.0,
                statement_rows_embedded: counters.1,
                flushed: verdict.settled(),
                verdict: Some(verdict),
            },
            verdict,
            waited_ms,
            pending_at_end,
            busy_workers,
        }
    }

    /// Record unavailable settlement with unknown terminal counters.
    pub fn unobserved(waited: Duration) -> Self {
        Self::new(
            DrainVerdict::Unobserved,
            (None, None),
            waited.as_millis() as u64,
            None,
            Vec::new(),
        )
    }

    /// Whether the pipeline was observed settled.
    #[must_use]
    pub const fn settled(&self) -> bool {
        self.verdict.settled()
    }

    /// Whether settlement was proved from the queue depth rather than
    /// inferred from a counter plateau.
    #[must_use]
    pub const fn proved(&self) -> bool {
        self.verdict.proved()
    }

    /// Refuse to continue unless the pipeline settled.
    ///
    /// For callers that read AFTER this wait. A read issued past an
    /// unsettled pipeline does not measure retrieval, it measures a race,
    /// and the resulting number is indistinguishable from a real one — so
    /// the only safe default at a gating call site is to stop.
    ///
    /// # Errors
    ///
    /// [`DrainNotSettled`] naming the verdict, the wait, and the queue depth
    /// at the end.
    pub fn require_settled(&self) -> Result<(), DrainNotSettled> {
        if self.settled() {
            return Ok(());
        }
        Err(DrainNotSettled {
            verdict: self.verdict,
            waited_ms: self.waited_ms,
            pending_at_end: self.pending_at_end,
            busy_workers: self.busy_workers.clone(),
        })
    }
}

/// A wait that ended without the pipeline settling.
#[derive(Debug, Clone, PartialEq)]
pub struct DrainNotSettled {
    /// Why the wait ended.
    pub verdict: DrainVerdict,
    /// Wall time spent before giving up.
    pub waited_ms: u64,
    /// Queued write-path work at the final observation, if readable.
    pub pending_at_end: Option<f64>,
    /// Which workers still had work queued, so the reader does not have to
    /// guess whether extraction or the derived-edge stage was the laggard.
    pub busy_workers: Vec<(&'static str, f64)>,
}

impl std::fmt::Display for DrainNotSettled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "write pipeline did not settle after {} ms: {}",
            self.waited_ms,
            self.verdict.as_str()
        )?;
        if let Some(pending) = self.pending_at_end {
            write!(f, " ({pending} item(s) still queued")?;
            if !self.busy_workers.is_empty() {
                write!(f, " on {}", busy_label(&self.busy_workers))?;
            }
            write!(f, ")")?;
        }
        write!(
            f,
            ". A read past this point races extraction, so its accuracy is not a measurement"
        )
    }
}

impl std::error::Error for DrainNotSettled {}
