//! Encode stage latency — per-stage duration percentiles and terminal counts
//! for one run.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Aggregated latency and terminal health for one encode stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageLatencyStats {
    /// Stage name as reported by the encode trace.
    pub stage: String,
    /// Number of traces containing this stage.
    pub samples: usize,
    /// Median stage duration in microseconds.
    pub median_us: u64,
    /// P95 stage duration in microseconds.
    pub p95_us: u64,
    /// Failed stage count.
    pub failure_count: usize,
    /// Timed-out stage count, kept separate from ordinary failures.
    pub timeout_count: usize,
}

/// One raw stage observation used by [`aggregate_stage_latency`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageLatencySample {
    /// Stage name.
    pub stage: String,
    /// Stage duration in microseconds.
    pub latency_us: u64,
    /// Whether the stage failed.
    pub failed: bool,
    /// Whether the stage timed out.
    pub timed_out: bool,
}

/// Compute per-stage duration percentiles and terminal counts for a run.
#[must_use]
pub fn aggregate_stage_latency(samples: &[StageLatencySample]) -> Vec<StageLatencyStats> {
    let mut grouped: BTreeMap<String, Vec<&StageLatencySample>> = BTreeMap::new();
    for sample in samples {
        grouped
            .entry(sample.stage.clone())
            .or_default()
            .push(sample);
    }
    grouped
        .into_iter()
        .map(|(stage, entries)| {
            let mut latencies: Vec<u64> = entries.iter().map(|entry| entry.latency_us).collect();
            latencies.sort_unstable();
            let index = |fraction: f64| {
                #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                let index = (latencies.len() as f64 * fraction) as usize;
                index.min(latencies.len() - 1)
            };
            StageLatencyStats {
                stage,
                samples: entries.len(),
                median_us: latencies[index(0.5)],
                p95_us: latencies[index(0.95)],
                failure_count: entries.iter().filter(|entry| entry.failed).count(),
                timeout_count: entries.iter().filter(|entry| entry.timed_out).count(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_latency_aggregation_reports_percentiles_and_timeout() {
        let samples_a = vec![
            StageLatencySample {
                stage: "persist".into(),
                latency_us: 10,
                failed: false,
                timed_out: false,
            },
            StageLatencySample {
                stage: "persist".into(),
                latency_us: 20,
                failed: false,
                timed_out: false,
            },
            StageLatencySample {
                stage: "persist".into(),
                latency_us: 100,
                failed: false,
                timed_out: true,
            },
        ];
        let stats = aggregate_stage_latency(&samples_a);
        assert_eq!(stats[0].stage, "persist");
        assert_eq!(stats[0].median_us, 20);
        assert_eq!(stats[0].p95_us, 100);
        assert_eq!(stats[0].failure_count, 0);
        assert_eq!(stats[0].timeout_count, 1);

        let samples_b = vec![
            StageLatencySample {
                stage: "persist".into(),
                latency_us: 10,
                failed: false,
                timed_out: false,
            },
            StageLatencySample {
                stage: "persist".into(),
                latency_us: 20,
                failed: false,
                timed_out: false,
            },
            // A timeout bounds the ENCODE waiter's drain budget rather than the worker, so it is not a failure.
            StageLatencySample {
                stage: "persist".into(),
                latency_us: 100,
                failed: false,
                timed_out: true,
            },
            StageLatencySample {
                stage: "persist".into(),
                latency_us: 30,
                failed: true,
                timed_out: false,
            },
        ];
        let stats = aggregate_stage_latency(&samples_b);
        assert_eq!(stats[0].failure_count, 1);
        assert_eq!(stats[0].timeout_count, 1);
    }
}
