//! Soak harness — sustained mixed workload over a long window.
//!
//! Drives a steady encode/recall mix against a running server for a set
//! duration, sampling at intervals to catch slow degradation:
//!
//! - **errors** — any failed op fails the run.
//! - **recall drift** — known-answer recall@1 must stay at/above a floor.
//! - **latency drift** — per-window op p99 must not balloon over the run
//!   (a worst-vs-best ratio guard); catches an index/allocator that slows
//!   as it ages.
//! - **memory leak** — process RSS (scraped from the server's `/metrics`,
//!   when a `metrics_endpoint` is configured) must not grow beyond a
//!   tolerance across the run (spec resource target: ≤ ~10% over 48 h).
//!
//! The full gate is a 48 h run on reference hardware
//! ([`SoakConfig::reference_48h`]); the same harness runs for seconds on a
//! dev box as a smoke ([`SoakConfig::smoke`]). The trend guards only engage
//! once there are enough samples, and the smoke's tolerances are
//! deliberately loose — the smoke proves the harness + sampling work, not
//! the absolute numbers.
//!
//! Disk growth is not asserted here: it is observed at scale by the
//! storage-footprint gate ([`crate::blackbox::system::storage_footprint`]) via the
//! `brain_wal_size_bytes` / `brain_metadata_size_bytes` gauges.

use std::net::SocketAddr;
use std::time::Duration;

mod report;
mod run;
#[cfg(test)]
mod tests;

pub use report::{SoakReport, SoakSample};
pub use run::run_soak;

/// Trend guards (latency drift, RSS leak) need at least this many samples
/// before they engage — fewer points is too noisy to judge a trend.
const MIN_TREND_SAMPLES: usize = 3;

/// What to run.
#[derive(Debug, Clone)]
pub struct SoakConfig {
    /// Total wall-clock duration of the soak.
    pub duration: Duration,
    /// How often to record a sample (and run a small recall-drift probe).
    pub sample_every: Duration,
    /// Encode/recall ops per work batch between samples.
    pub batch: usize,
    /// `top_k` for recall ops.
    pub top_k: u32,
    /// Minimum acceptable known-answer recall@1 at every sample.
    pub recall_floor: f64,
    /// Server metrics endpoint (`host:metrics_port`) to scrape RSS from. If
    /// `None`, RSS isn't sampled and the leak guard is skipped.
    pub metrics_endpoint: Option<SocketAddr>,
    /// Max allowed RSS growth ratio over the run (max/min). 1.10 ≈ the
    /// spec's "≤ 10% over the run" leak target.
    pub max_rss_growth: f64,
    /// Max allowed per-window p99 latency drift ratio over the run
    /// (worst/best).
    pub max_latency_drift: f64,
}

impl SoakConfig {
    /// A few-second dev-box smoke of the harness. The recall floor and trend
    /// tolerances are deliberately lenient: a cold first sample on an
    /// emulated box is noisy, and the smoke only proves the harness runs. A
    /// reference-hardware soak sets strict values on its own config.
    #[must_use]
    pub fn smoke() -> Self {
        Self {
            duration: Duration::from_secs(5),
            sample_every: Duration::from_secs(1),
            batch: 20,
            top_k: 10,
            recall_floor: 0.5,
            metrics_endpoint: None,
            max_rss_growth: 2.0,
            max_latency_drift: 8.0,
        }
    }

    /// The 48 h reference-hardware soak — the full stability/resource gate.
    ///
    /// Every threshold carries its spec meaning here, where the smoke's do
    /// not: recall@1 holds the committed 0.97 floor at every sample,
    /// per-window p99 may not double over the run, and RSS may not grow past
    /// 10% (the resource target of ≤ ~10% over 48 h). Sampling every 5
    /// minutes yields 576 samples, far past the trend guards' minimum.
    ///
    /// The leak guard needs a metrics plane to scrape: without
    /// [`with_metrics`](Self::with_metrics) RSS is never sampled and
    /// `max_rss_growth` gates nothing.
    #[must_use]
    pub fn reference_48h() -> Self {
        Self {
            duration: Duration::from_secs(48 * 60 * 60),
            sample_every: Duration::from_secs(5 * 60),
            batch: 100,
            top_k: 10,
            recall_floor: 0.97,
            metrics_endpoint: None,
            max_rss_growth: 1.10,
            max_latency_drift: 2.0,
        }
    }

    /// Point the leak guard at a server's metrics plane.
    #[must_use]
    pub fn with_metrics(mut self, endpoint: SocketAddr) -> Self {
        self.metrics_endpoint = Some(endpoint);
        self
    }
}
