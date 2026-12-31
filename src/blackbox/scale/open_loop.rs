//! Open-loop recall and encode latency during frame reclaim.

use std::net::{Ipv4Addr, SocketAddr};
use std::time::Duration;

use brain_db_sdk::BrainError;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::client::auth::MintError;
use crate::client::metrics::DEFAULT_METRICS_PORT;

mod reclaim;
mod report;
mod run;
mod schedule;
#[cfg(test)]
mod tests;

use report::PhaseReport;
pub use run::{prepare_reclaim_corpus, run_reclaim_latency};
use schedule::Connections;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const SECOND: Duration = Duration::from_secs(1);

/// Load rates are in requests per second. A zero encode rate disables writes.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct OpenLoopConfig {
    /// Recall requests per second.
    pub recall_rate: u32,
    /// Encode requests per second.
    pub encode_rate: u32,
    /// Maximum combined number of outstanding SDK requests.
    pub max_in_flight: usize,
    /// Warmup duration.
    pub warmup: Duration,
    /// Baseline duration.
    pub baseline: Duration,
    /// Reclaim duration.
    pub reclaim: Duration,
    /// Cooldown duration.
    pub cooldown: Duration,
    /// Interval between reclaim triggers when the admin endpoint responds on schedule.
    /// Also the late-start limit for the reclaim phase's opening metrics snapshot.
    pub reclaim_every: Duration,
    /// Prometheus metrics listener.
    pub metrics_endpoint: SocketAddr,
    /// Timeout for a metrics scrape.
    pub metrics_timeout: Duration,
    /// Maximum reclaim recall p99 divided by baseline recall p99.
    pub max_p99_ratio: f64,
}

impl Default for OpenLoopConfig {
    fn default() -> Self {
        Self {
            recall_rate: 100,
            encode_rate: 0,
            max_in_flight: 64,
            warmup: Duration::from_secs(60),
            baseline: Duration::from_secs(120),
            reclaim: Duration::from_secs(120),
            cooldown: Duration::from_secs(60),
            reclaim_every: SECOND,
            metrics_endpoint: SocketAddr::from((Ipv4Addr::LOCALHOST, DEFAULT_METRICS_PORT)),
            metrics_timeout: Duration::from_secs(30),
            max_p99_ratio: 1.2,
        }
    }
}

/// Setup or configuration failure. Errors in timed operations are counted in the report.
#[derive(Debug, thiserror::Error)]
pub enum OpenLoopError {
    /// Invalid benchmark parameters.
    #[error("{0}")]
    Config(&'static str),
    /// A test-space key could not be minted.
    #[error("could not mint a benchmark key: {0}")]
    Mint(#[from] MintError),
    /// A setup, preparation, or teardown SDK operation failed.
    #[error("benchmark SDK operation failed: {0}")]
    Sdk(#[from] BrainError),
    /// A phase boundary could not establish valid reclaim counters.
    #[error("metrics at {boundary}: {reason}")]
    Metrics {
        /// Boundary where the measurement failed.
        boundary: &'static str,
        /// Scrape or counter failure.
        reason: String,
    },
}

/// Time window to which scheduled load is attributed.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Discarded warmup load.
    Warmup,
    /// Baseline load before reclaim triggers.
    Baseline,
    /// Load while reclaim is triggered.
    Reclaim,
    /// Load after reclaim triggers stop.
    Cooldown,
}

const PHASES: [Phase; 4] = [
    Phase::Warmup,
    Phase::Baseline,
    Phase::Reclaim,
    Phase::Cooldown,
];

const MEASURED_PHASES: [Phase; 3] = [Phase::Baseline, Phase::Reclaim, Phase::Cooldown];

impl Phase {
    const fn index(self) -> usize {
        self as usize
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Warmup => "warmup",
            Self::Baseline => "baseline",
            Self::Reclaim => "reclaim",
            Self::Cooldown => "cooldown",
        }
    }
}

/// Result of the reclaim recall p99 acceptance checks.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Reclaim ran and recall p99 stayed within the configured limit.
    Pass {
        /// Reclaim recall p99 divided by baseline recall p99.
        ratio: f64,
    },
    /// An acceptance check failed.
    Fail {
        /// First failed check.
        reason: FailReason,
    },
}

impl Verdict {
    /// Whether all acceptance checks passed.
    #[must_use]
    pub fn is_pass(&self) -> bool {
        matches!(self, Self::Pass { .. })
    }

    fn evaluate([baseline, reclaim, _]: &[PhaseReport; 3], config: &OpenLoopConfig) -> Self {
        let limit = config.max_p99_ratio;
        let limit_ms = config.reclaim_every.as_secs_f64() * 1_000.0;
        let reason = if config.encode_rate > 0 {
            FailReason::EncodeStreamOn
        } else if baseline.reclaim.cycles > 0 || baseline.reclaim.processed > 0 {
            FailReason::ReclaimInBaseline {
                cycles: baseline.reclaim.cycles,
                processed: baseline.reclaim.processed,
            }
        } else if reclaim.opening_snapshot_ms > limit_ms {
            FailReason::ReclaimStartedLate {
                opening_snapshot_ms: reclaim.opening_snapshot_ms,
                limit_ms,
            }
        } else if reclaim.reclaim.processed == 0 {
            FailReason::NoReclaimWork
        } else if reclaim.reclaim.errors > 0 {
            FailReason::ReclaimErrors {
                errors: reclaim.reclaim.errors,
            }
        } else if let Some(phase) = [baseline, reclaim]
            .into_iter()
            .find(|p| p.recall.errors > 0)
        {
            FailReason::RecallErrors { phase: phase.phase }
        } else if let Some(phase) = [baseline, reclaim]
            .into_iter()
            .find(|p| p.recall.count == 0)
        {
            FailReason::NoSamples { phase: phase.phase }
        } else {
            let ratio = reclaim.recall.p99_ms / baseline.recall.p99_ms;
            if ratio <= limit {
                return Self::Pass { ratio };
            }
            FailReason::P99Exceeded { ratio, limit }
        };
        Self::Fail { reason }
    }
}

/// Reason the measurement failed the acceptance checks.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize, thiserror::Error)]
#[serde(rename_all = "snake_case")]
pub enum FailReason {
    /// Encode is enabled during the measurement.
    #[error("the verdict requires --encode-rate 0")]
    EncodeStreamOn,
    /// Reclaim ran during the baseline.
    #[error("frame reclaim ran in baseline (cycles={cycles} processed={processed})")]
    ReclaimInBaseline {
        /// Baseline cycles.
        cycles: u64,
        /// Baseline spaces processed.
        processed: u64,
    },
    /// The opening snapshot took longer than the trigger interval.
    #[error(
        "frame reclaim triggers started {opening_snapshot_ms:.0} ms after the reclaim phase began (limit {limit_ms:.0} ms)"
    )]
    ReclaimStartedLate {
        /// Time spent taking the opening snapshot.
        opening_snapshot_ms: f64,
        /// Configured trigger interval in milliseconds.
        limit_ms: f64,
    },
    /// Reclaim processed no spaces during the reclaim phase.
    #[error("no frame reclaim work in the reclaim phase")]
    NoReclaimWork,
    /// Reclaim reported errors.
    #[error("frame reclaim reported {errors} errors in the reclaim phase")]
    ReclaimErrors {
        /// Worker errors during reclaim.
        errors: u64,
    },
    /// A measured recall failed.
    #[error("recall errors in {}", phase.label())]
    RecallErrors {
        /// Phase with recall errors.
        phase: Phase,
    },
    /// A required phase recorded no recall samples.
    #[error("no recall samples in {}", phase.label())]
    NoSamples {
        /// Phase without recall samples.
        phase: Phase,
    },
    /// Reclaim recall p99 exceeded the configured ratio.
    #[error("recall p99 ratio {ratio:.3} exceeds limit {limit:.3}")]
    P99Exceeded {
        /// Measured ratio.
        ratio: f64,
        /// Configured maximum.
        limit: f64,
    },
}

/// Measured phases and the configuration used to produce them.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct OpenLoopReport {
    config: OpenLoopConfig,
    recall_space: Uuid,
    encode_space: Option<Uuid>,
    #[serde(flatten)]
    connections: Connections,
    phases: [PhaseReport; 3],
    verdict: Verdict,
}

impl OpenLoopReport {
    fn new(
        config: OpenLoopConfig,
        recall_space: Uuid,
        encode_space: Option<Uuid>,
        connections: Connections,
        phases: [PhaseReport; 3],
    ) -> Self {
        let verdict = Verdict::evaluate(&phases, &config);
        Self {
            config,
            recall_space,
            encode_space,
            connections,
            phases,
            verdict,
        }
    }

    /// Computed result of the acceptance checks.
    #[must_use]
    pub fn verdict(&self) -> &Verdict {
        &self.verdict
    }
}
