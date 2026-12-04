//! Command-line flag parsing, and resolution of the endpoint from flag,
//! environment, or default. The datasets directory is resolved by
//! [`brain_eval::bench::datasets_dir`], which every entry point shares.

use std::net::SocketAddr;
use std::time::Duration;

use brain_eval::blackbox::scale::OpenLoopConfig;
use brain_eval::client::metrics::metrics_addr_from_env;

use crate::DEFAULT_ENDPOINT;

/// Pull `--endpoint HOST:PORT` (or `--endpoint=HOST:PORT`) out of the
/// trailing args. Returns `None` when absent; exits the process is left
/// to the caller — a malformed value is reported and treated as absent
/// so the env/default still applies.
pub fn parse_endpoint_flag(rest: &[String]) -> Option<SocketAddr> {
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        let raw = if let Some(v) = arg.strip_prefix("--endpoint=") {
            Some(v.to_owned())
        } else if arg == "--endpoint" {
            it.next().cloned()
        } else {
            None
        };
        if let Some(v) = raw {
            match v.parse::<SocketAddr>() {
                Ok(a) => return Some(a),
                Err(e) => {
                    eprintln!("warning: ignoring bad --endpoint '{v}': {e}");
                    return None;
                }
            }
        }
    }
    None
}

/// Pull `--only-conversation ID` (or `--only-conversation=ID`) out of the
/// trailing args. Returns `None` when absent.
pub fn parse_only_conversation_flag(rest: &[String]) -> Option<String> {
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        if let Some(v) = arg.strip_prefix("--only-conversation=") {
            return Some(v.to_owned());
        } else if arg == "--only-conversation" {
            return it.next().cloned();
        }
    }
    None
}

/// True when a bare boolean flag (e.g. `--verify-memory-list`) is present in
/// the trailing args.
pub fn parse_bool_flag(rest: &[String], flag: &str) -> bool {
    rest.iter().any(|a| a == flag)
}

/// Resolve the endpoint: explicit `--endpoint` flag, else
/// `BRAIN_EVAL_ENDPOINT`, else the default.
pub fn resolve_endpoint(override_: Option<SocketAddr>) -> SocketAddr {
    override_
        .or_else(|| {
            std::env::var("BRAIN_EVAL_ENDPOINT")
                .ok()
                .and_then(|s| s.parse().ok())
        })
        .unwrap_or_else(|| {
            DEFAULT_ENDPOINT
                .parse()
                .expect("invariant: default endpoint literal parses")
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_and_scale_aliases_both_parse() {
        assert!(parse_bool_flag(&["--full".to_string()], "--full"));
        assert!(parse_bool_flag(&["--scale".to_string()], "--scale"));
    }
}

#[derive(Debug)]
pub struct ReclaimLatencyArgs {
    config: OpenLoopConfig,
    metrics_endpoint: Option<SocketAddr>,
    endpoint: Option<SocketAddr>,
    mode: ReclaimMode,
    json: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReclaimMode {
    Prepare { memories: usize, spaces: usize },
    Measure { recall_space: uuid::Uuid },
}

impl ReclaimLatencyArgs {
    /// Explicit endpoint, or the shared environment/default resolution.
    pub fn endpoint(&self) -> Option<SocketAddr> {
        self.endpoint
    }

    /// The mutually exclusive preparation or measurement operation.
    pub fn mode(&self) -> ReclaimMode {
        self.mode
    }

    /// Benchmark parameters with the metrics listener resolved for the data endpoint.
    pub fn into_config(self, endpoint: SocketAddr) -> OpenLoopConfig {
        OpenLoopConfig {
            metrics_endpoint: self
                .metrics_endpoint
                .unwrap_or_else(|| metrics_addr_from_env(endpoint)),
            ..self.config
        }
    }

    /// Whether the command emits its structured report.
    pub fn json(&self) -> bool {
        self.json
    }

    pub fn parse(args: &[String]) -> Result<Self, String> {
        let OpenLoopConfig {
            mut recall_rate,
            mut encode_rate,
            mut max_in_flight,
            mut warmup,
            mut baseline,
            mut reclaim,
            mut cooldown,
            mut reclaim_every,
            metrics_endpoint: default_metrics_endpoint,
            mut metrics_timeout,
            mut max_p99_ratio,
        } = OpenLoopConfig::default();
        let mut endpoint = None;
        let mut metrics_endpoint = None;
        let mut recall_space = None;
        let mut prepare = false;
        let mut json = false;
        let mut memories = 200_000;
        let mut spaces = 8;
        let mut args = args.iter();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--prepare" => prepare = true,
                "--json" => json = true,
                _ => {
                    let (flag, inline) = arg
                        .split_once('=')
                        .map_or((arg.as_str(), None), |(flag, value)| (flag, Some(value)));
                    let value = inline
                        .or_else(|| args.next().map(String::as_str))
                        .filter(|value| !value.starts_with("--"))
                        .ok_or_else(|| format!("missing value for {flag}"))?;
                    match flag {
                        "--endpoint" => endpoint = Some(parse_reclaim_value(flag, value)?),
                        "--recall-space" => recall_space = Some(parse_reclaim_value(flag, value)?),
                        "--metrics-endpoint" => {
                            metrics_endpoint = Some(parse_reclaim_value(flag, value)?)
                        }
                        "--recall-rate" => recall_rate = parse_reclaim_value(flag, value)?,
                        "--encode-rate" => encode_rate = parse_reclaim_value(flag, value)?,
                        "--max-in-flight" => max_in_flight = parse_reclaim_value(flag, value)?,
                        "--max-p99-ratio" => max_p99_ratio = parse_reclaim_value(flag, value)?,
                        "--memories" => memories = parse_reclaim_value(flag, value)?,
                        "--spaces" => spaces = parse_reclaim_value(flag, value)?,
                        "--warmup-secs" => warmup = reclaim_duration(flag, value)?,
                        "--baseline-secs" => baseline = reclaim_duration(flag, value)?,
                        "--reclaim-secs" => reclaim = reclaim_duration(flag, value)?,
                        "--cooldown-secs" => cooldown = reclaim_duration(flag, value)?,
                        "--metrics-timeout-secs" => {
                            metrics_timeout = reclaim_duration(flag, value)?;
                            if metrics_timeout.is_zero() {
                                return Err(format!("{flag} must be positive"));
                            }
                        }
                        "--reclaim-every-secs" => reclaim_every = reclaim_duration(flag, value)?,
                        _ => return Err(format!("unknown option {flag}")),
                    }
                }
            }
        }
        let mode = match (prepare, recall_space) {
            (true, None) => ReclaimMode::Prepare { memories, spaces },
            (false, Some(recall_space)) => ReclaimMode::Measure { recall_space },
            _ => return Err("specify exactly one of --prepare and --recall-space".into()),
        };
        Ok(Self {
            config: OpenLoopConfig {
                recall_rate,
                encode_rate,
                max_in_flight,
                warmup,
                baseline,
                reclaim,
                cooldown,
                reclaim_every,
                metrics_endpoint: default_metrics_endpoint,
                metrics_timeout,
                max_p99_ratio,
            },
            metrics_endpoint,
            endpoint,
            mode,
            json,
        })
    }
}

fn parse_reclaim_value<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("invalid value for {flag}"))
}

fn reclaim_duration(flag: &str, value: &str) -> Result<Duration, String> {
    let seconds = parse_reclaim_value::<f64>(flag, value)?;
    Duration::try_from_secs_f64(seconds).map_err(|_| format!("invalid duration for {flag}"))
}

#[cfg(test)]
mod reclaim_tests {
    use super::*;

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|v| (*v).to_owned()).collect()
    }

    #[test]
    fn reclaim_latency_prepare_defaults_and_overrides() {
        let defaults = ReclaimLatencyArgs::parse(&strings(&["--prepare"])).unwrap();
        assert_eq!(
            defaults.mode(),
            ReclaimMode::Prepare {
                memories: 200_000,
                spaces: 8
            }
        );
        assert_eq!(defaults.endpoint(), None);
        assert!(!defaults.json());
        let custom = ReclaimLatencyArgs::parse(&strings(&[
            "--prepare",
            "--memories=5",
            "--spaces",
            "2",
            "--endpoint",
            "127.0.0.1:9999",
            "--json",
        ]))
        .unwrap();
        assert_eq!(
            custom.mode(),
            ReclaimMode::Prepare {
                memories: 5,
                spaces: 2
            }
        );
        assert_eq!(custom.endpoint(), Some("127.0.0.1:9999".parse().unwrap()));
        assert!(custom.json());
    }

    #[test]
    fn reclaim_latency_measure_preserves_rate_and_duration_options() {
        let id = "01234567-89ab-cdef-0123-456789abcdef";
        let options = ReclaimLatencyArgs::parse(&strings(&[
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
        ]))
        .unwrap();
        assert_eq!(
            options.mode(),
            ReclaimMode::Measure {
                recall_space: id.parse().unwrap()
            }
        );
        let config = options.into_config("127.0.0.2:9090".parse().unwrap());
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
            assert!(
                ReclaimLatencyArgs::parse(&strings(&values)).is_err(),
                "{values:?}"
            );
        }
    }
}
