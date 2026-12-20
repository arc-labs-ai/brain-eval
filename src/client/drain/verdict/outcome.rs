//! The full result of a wait, and the refusal a gating caller raises from it.

use std::time::Duration;

use super::super::gauges::busy_label;
#[cfg(doc)]
use super::DrainLimits;
use super::{DrainBarrierStats, DrainVerdict};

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
    /// `brain_extractor_items_written_total{item_kind="hype"}` at the final
    /// observation. Recorded because a corpus whose question vectors are
    /// still being regenerated is not the same corpus a later read sees,
    /// and this is the only external evidence of that.
    pub hype_written: u64,
}

impl DrainOutcome {
    /// Record the final verdict and its drain evidence.
    pub fn new(
        verdict: DrainVerdict,
        counters: (Option<u64>, Option<u64>),
        waited_ms: u64,
        pending_at_end: Option<f64>,
        busy_workers: Vec<(&'static str, f64)>,
        hype_written: u64,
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
            hype_written,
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
            0,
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
