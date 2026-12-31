//! Flags of server qualification: `system acceptance`, `system soak` and
//! `system reclaim-latency`.

use std::net::SocketAddr;
use std::num::NonZeroU64;
use std::time::Duration;

use clap::Subcommand;
use uuid::Uuid;

use crate::blackbox::scale::OpenLoopConfig;

/// The Brain data-plane address the diagnostics and qualification verbs
/// dial when none is given.
pub const DEFAULT_ENDPOINT: &str = "127.0.0.1:9090";

/// One qualification suite.
#[derive(Debug, Subcommand)]
pub enum SystemCommand {
    /// The v1.0 acceptance suite; correctness gates must pass everywhere.
    Acceptance(AcceptanceArgs),
    /// Sustained workload with drift sampling.
    Soak(SoakArgs),
    /// Open-loop recall and encode latency while Brain reclaims space.
    ReclaimLatency(ReclaimLatencyArgs),
}

/// `system acceptance`.
#[derive(Debug, Clone, clap::Args)]
pub struct AcceptanceArgs {
    /// Brain data-plane address.
    #[arg(long, value_name = "ADDR", default_value = DEFAULT_ENDPOINT)]
    endpoint: SocketAddr,
    /// Reference-hardware scale (1M memories) with the storage and chaos gates.
    #[arg(long)]
    full: bool,
    /// Add the docker-booting restart-recovery gate to the smoke scale.
    #[arg(long)]
    restart_recovery: bool,
}

impl AcceptanceArgs {
    /// The server.
    #[must_use]
    pub const fn endpoint(&self) -> SocketAddr {
        self.endpoint
    }

    /// Whether the full scale runs.
    #[must_use]
    pub const fn full(&self) -> bool {
        self.full
    }

    /// Whether the restart-recovery gate runs.
    #[must_use]
    pub const fn restart_recovery(&self) -> bool {
        self.restart_recovery
    }
}

/// `system soak`.
#[derive(Debug, Clone, clap::Args)]
pub struct SoakArgs {
    /// Brain data-plane address.
    #[arg(long, value_name = "ADDR", default_value = DEFAULT_ENDPOINT)]
    endpoint: SocketAddr,
    /// The 48 h reference-hardware configuration and thresholds.
    #[arg(long)]
    full: bool,
    /// Run for this many seconds; the selected thresholds stay unchanged.
    #[arg(long, value_name = "SECS")]
    secs: Option<NonZeroU64>,
}

impl SoakArgs {
    /// The server.
    #[must_use]
    pub const fn endpoint(&self) -> SocketAddr {
        self.endpoint
    }

    /// Whether the reference configuration runs.
    #[must_use]
    pub const fn full(&self) -> bool {
        self.full
    }

    /// The duration override, if any.
    #[must_use]
    pub fn secs(&self) -> Option<u64> {
        self.secs.map(NonZeroU64::get)
    }
}

/// What `system reclaim-latency` does: prepare a corpus or measure one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReclaimMode {
    /// Write `memories` across `spaces` spaces and print the recall space.
    Prepare {
        /// Memories written.
        memories: usize,
        /// Spaces written.
        spaces: usize,
    },
    /// Measure recall latency in a prepared space.
    Measure {
        /// The prepared recall space.
        recall_space: Uuid,
    },
}

/// `system reclaim-latency`.
#[derive(Debug, Clone, clap::Args)]
#[command(group(clap::ArgGroup::new("mode").required(true).args(["prepare", "recall_space"])))]
pub struct ReclaimLatencyArgs {
    /// Brain data-plane address.
    #[arg(long, value_name = "ADDR", default_value = DEFAULT_ENDPOINT)]
    endpoint: SocketAddr,
    /// Prepare a corpus and print its recall space.
    #[arg(long)]
    prepare: bool,
    /// Measure in this prepared recall space.
    #[arg(long, value_name = "UUID")]
    recall_space: Option<Uuid>,
    /// Memories written when preparing.
    #[arg(
        long,
        value_name = "N",
        default_value_t = 200_000,
        requires = "prepare"
    )]
    memories: usize,
    /// Spaces written when preparing.
    #[arg(long, value_name = "N", default_value_t = 8, requires = "prepare")]
    spaces: usize,
    /// Metrics listener (default the data-plane IP and BRAIN_EVAL_METRICS_PORT, else 9091).
    #[arg(long, value_name = "ADDR")]
    metrics_endpoint: Option<SocketAddr>,
    /// Recalls per second [default: 100].
    #[arg(long, value_name = "N")]
    recall_rate: Option<u32>,
    /// Encodes per second; an encode-on run measures write latency and never passes [default: 0].
    #[arg(long, value_name = "N")]
    encode_rate: Option<u32>,
    /// Total requests in flight, also capped per connection [default: 64].
    #[arg(long, value_name = "N")]
    max_in_flight: Option<usize>,
    /// Largest accepted reclaim-to-baseline p99 ratio [default: 1.2].
    #[arg(long, value_name = "F")]
    max_p99_ratio: Option<f64>,
    /// Warm-up seconds [default: 60].
    #[arg(long, value_name = "SECS", value_parser = seconds)]
    warmup_secs: Option<Duration>,
    /// Baseline seconds [default: 120].
    #[arg(long, value_name = "SECS", value_parser = seconds)]
    baseline_secs: Option<Duration>,
    /// Reclaim-phase seconds [default: 120].
    #[arg(long, value_name = "SECS", value_parser = seconds)]
    reclaim_secs: Option<Duration>,
    /// Cool-down seconds [default: 60].
    #[arg(long, value_name = "SECS", value_parser = seconds)]
    cooldown_secs: Option<Duration>,
    /// Seconds between reclaims; also the late-start limit for the reclaim phase's opening metrics snapshot [default: 1].
    #[arg(long, value_name = "SECS", value_parser = seconds)]
    reclaim_every_secs: Option<Duration>,
    /// Metrics request timeout in seconds, positive [default: 30].
    #[arg(long, value_name = "SECS", value_parser = positive_seconds)]
    metrics_timeout_secs: Option<Duration>,
    /// Print the report as JSON.
    #[arg(long)]
    json: bool,
}

impl ReclaimLatencyArgs {
    /// The server.
    #[must_use]
    pub const fn endpoint(&self) -> SocketAddr {
        self.endpoint
    }

    /// Prepare or measure.
    #[must_use]
    pub fn mode(&self) -> ReclaimMode {
        match self.recall_space {
            Some(recall_space) => ReclaimMode::Measure { recall_space },
            None => ReclaimMode::Prepare {
                memories: self.memories,
                spaces: self.spaces,
            },
        }
    }

    /// Whether the report prints as JSON.
    #[must_use]
    pub const fn json(&self) -> bool {
        self.json
    }

    /// The benchmark parameters: each flag given, else the suite default;
    /// the metrics listener is `default_metrics` unless named.
    #[must_use]
    pub fn config(&self, default_metrics: SocketAddr) -> OpenLoopConfig {
        let base = OpenLoopConfig::default();
        OpenLoopConfig {
            recall_rate: self.recall_rate.unwrap_or(base.recall_rate),
            encode_rate: self.encode_rate.unwrap_or(base.encode_rate),
            max_in_flight: self.max_in_flight.unwrap_or(base.max_in_flight),
            warmup: self.warmup_secs.unwrap_or(base.warmup),
            baseline: self.baseline_secs.unwrap_or(base.baseline),
            reclaim: self.reclaim_secs.unwrap_or(base.reclaim),
            cooldown: self.cooldown_secs.unwrap_or(base.cooldown),
            reclaim_every: self.reclaim_every_secs.unwrap_or(base.reclaim_every),
            metrics_endpoint: self.metrics_endpoint.unwrap_or(default_metrics),
            metrics_timeout: self.metrics_timeout_secs.unwrap_or(base.metrics_timeout),
            max_p99_ratio: self.max_p99_ratio.unwrap_or(base.max_p99_ratio),
        }
    }
}

fn seconds(text: &str) -> Result<Duration, String> {
    text.parse::<f64>()
        .ok()
        .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
        .ok_or_else(|| "requires a nonnegative number of seconds".to_owned())
}

fn positive_seconds(text: &str) -> Result<Duration, String> {
    let duration = seconds(text)?;
    if duration.is_zero() {
        return Err("requires a positive number of seconds".to_owned());
    }
    Ok(duration)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Cli, Command};
    use clap::Parser;

    fn reclaim(args: &[&str]) -> Result<ReclaimLatencyArgs, clap::Error> {
        let argv = ["brain-eval", "system", "reclaim-latency"]
            .into_iter()
            .chain(args.iter().copied());
        match Cli::try_parse_from(argv)?.command {
            Command::System(SystemCommand::ReclaimLatency(args)) => Ok(args),
            other => panic!("parsed {other:?}"),
        }
    }

    #[test]
    fn reclaim_latency_prepare_defaults_and_overrides() {
        let defaults = reclaim(&["--prepare"]).unwrap();
        assert_eq!(
            defaults.mode(),
            ReclaimMode::Prepare {
                memories: 200_000,
                spaces: 8
            }
        );
        assert_eq!(defaults.endpoint(), DEFAULT_ENDPOINT.parse().unwrap());
        assert!(!defaults.json());
        let custom = reclaim(&[
            "--prepare",
            "--memories=5",
            "--spaces",
            "2",
            "--endpoint",
            "127.0.0.1:9999",
            "--json",
        ])
        .unwrap();
        assert_eq!(
            custom.mode(),
            ReclaimMode::Prepare {
                memories: 5,
                spaces: 2
            }
        );
        assert_eq!(custom.endpoint(), "127.0.0.1:9999".parse().unwrap());
        assert!(custom.json());
    }

    #[test]
    fn reclaim_latency_measure_keeps_rate_and_duration_options() {
        let id = "01234567-89ab-cdef-0123-456789abcdef";
        let options = reclaim(&[
            "--recall-space",
            id,
            "--recall-rate=17",
            "--encode-rate",
            "3",
            "--max-in-flight",
            "7",
            "--max-p99-ratio",
            "1.5",
            "--warmup-secs",
            "0.5",
            "--baseline-secs",
            "2",
            "--reclaim-secs",
            "3",
            "--cooldown-secs",
            "4",
            "--reclaim-every-secs",
            "0.25",
            "--metrics-endpoint",
            "127.0.0.1:9091",
            "--metrics-timeout-secs",
            "1.5",
        ])
        .unwrap();
        assert_eq!(
            options.mode(),
            ReclaimMode::Measure {
                recall_space: id.parse().unwrap()
            }
        );
        let config = options.config("127.0.0.2:9091".parse().unwrap());
        assert_eq!(
            (config.recall_rate, config.encode_rate, config.max_in_flight),
            (17, 3, 7)
        );
        assert_eq!(config.max_p99_ratio, 1.5);
        assert_eq!(config.warmup, Duration::from_millis(500));
        assert_eq!(config.baseline, Duration::from_secs(2));
        assert_eq!(config.reclaim, Duration::from_secs(3));
        assert_eq!(config.cooldown, Duration::from_secs(4));
        assert_eq!(config.reclaim_every, Duration::from_millis(250));
        assert_eq!(config.metrics_timeout, Duration::from_millis(1500));
        assert_eq!(config.metrics_endpoint, "127.0.0.1:9091".parse().unwrap());
    }

    #[test]
    fn reclaim_latency_invalid_arguments_refuse_before_network() {
        for values in [
            vec![],
            vec![
                "--prepare",
                "--recall-space",
                "01234567-89ab-cdef-0123-456789abcdef",
            ],
            vec!["--recall-space", "invalid"],
            vec!["--prepare", "--warmup-secs", "-1"],
            vec!["--prepare", "--warmup-secs", "NaN"],
            vec!["--prepare", "--metrics-timeout-secs", "0"],
            vec!["--prepare", "--spaces"],
            vec!["--prepare", "--recall-rate", "bad"],
            vec!["--prepare", "--unknown", "value"],
        ] {
            assert!(reclaim(&values).is_err(), "{values:?}");
        }
    }
}
