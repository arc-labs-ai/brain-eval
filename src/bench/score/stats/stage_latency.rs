//! Encode stage latency — per-stage duration percentiles and terminal counts
//! for one run.
//!
//! Percentiles here are TRUNCATING nearest-rank: rank `floor(n·q)` into the
//! zero-indexed sorted sample, clamped to the last element. Every figure is
//! therefore an observed latency, never a value between two of them, and for
//! an even sample count the `q=0.5` rank is the UPPER of the two middle
//! observations. [`StageLatencyStats::p50_us`] is that p50 order statistic;
//! it is not the mean of the two central values and does not match the median
//! [`super::metric_stability`] computes over repetition values.
//!
//! [`crate::bench::score::latency::compute_latency_stats`] ranks its
//! `write_ack_p50_ms` / `read_p50_ms` and `*_p95_ms` identically, and
//! `stage_latency_ranks_match_the_score_latency_convention` holds the two
//! together: the crate's two latency aggregators must not publish different
//! p50s for the same durations.
//!
//! Three percentile conventions live in this crate and they answer differently
//! on the same input. None substitutes for another:
//!
//! | convention | rank | returns |
//! |---|---|---|
//! | here, and `score::latency` | `floor(n·q)`, clamped | an observed sample; UPPER middle at `q=0.5`, even `n` |
//! | `score::stats::sampling::percentile_sorted` | `q·(n-1)`, interpolated | a value between two samples |
//! | `blackbox::latency::percentile` | `ceil(n·q)-1`, clamped | an observed sample; LOWER middle at `q=0.5`, even `n` |
//!
//! `[1, 2]` at `q=0.5` is the shortest discriminator: `2`, `1.5`, `1`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Aggregated latency and terminal health for one encode stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageLatencyStats {
    /// Stage name as reported by the encode trace.
    pub stage: String,
    /// Number of traces containing this stage.
    pub samples: usize,
    /// Stage duration at the p50 rank, microseconds — always an observed
    /// latency. For an even [`Self::samples`] count this is the UPPER of the
    /// two middle observations, not their mean, so it is the order statistic
    /// that sits beside [`Self::p95_us`] rather than an arithmetic median.
    /// Run reports print it under the heading `p50`.
    pub p50_us: u64,
    /// Stage duration at the p95 rank, microseconds — an observed latency.
    pub p95_us: u64,
    /// Failed stage count.
    pub failure_count: usize,
    /// Timed-out stage count, kept separate from ordinary failures.
    pub timeout_count: usize,
    /// Items the stage reported writing, summed over its samples: the
    /// statement vectors embedded, for `statement_vectors`. `None` for a
    /// stage whose samples carry no count (encode-trace stages).
    pub items: Option<u64>,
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
    /// Items the stage reported writing, when it reports a count.
    pub items: Option<u64>,
}

/// Compute per-stage duration percentiles and terminal counts for a run.
///
/// Percentiles are the truncating nearest-rank form the module documents: an
/// observed latency, upper middle at `q=0.5` over an even sample.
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
            // Truncating nearest-rank: `floor(n·q)`, clamped to the last
            // element. Returns an observed latency, upper middle at q=0.5.
            let index = |fraction: f64| {
                #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                let index = (latencies.len() as f64 * fraction) as usize;
                index.min(latencies.len() - 1)
            };
            StageLatencyStats {
                stage,
                samples: entries.len(),
                p50_us: latencies[index(0.5)],
                p95_us: latencies[index(0.95)],
                failure_count: entries.iter().filter(|entry| entry.failed).count(),
                timeout_count: entries.iter().filter(|entry| entry.timed_out).count(),
                items: entries
                    .iter()
                    .filter_map(|entry| entry.items)
                    .reduce(u64::saturating_add),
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
                items: None,
            },
            StageLatencySample {
                stage: "persist".into(),
                latency_us: 20,
                failed: false,
                timed_out: false,
                items: None,
            },
            StageLatencySample {
                stage: "persist".into(),
                latency_us: 100,
                failed: false,
                timed_out: true,
                items: None,
            },
        ];
        let stats = aggregate_stage_latency(&samples_a);
        assert_eq!(stats[0].stage, "persist");
        assert_eq!(stats[0].p50_us, 20);
        assert_eq!(stats[0].p95_us, 100);
        assert_eq!(stats[0].failure_count, 0);
        assert_eq!(stats[0].timeout_count, 1);

        let samples_b = vec![
            StageLatencySample {
                stage: "persist".into(),
                latency_us: 10,
                failed: false,
                timed_out: false,
                items: None,
            },
            StageLatencySample {
                stage: "persist".into(),
                latency_us: 20,
                failed: false,
                timed_out: false,
                items: None,
            },
            // A timeout bounds the ENCODE waiter's drain budget rather than the worker, so it is not a failure.
            StageLatencySample {
                stage: "persist".into(),
                latency_us: 100,
                failed: false,
                timed_out: true,
                items: None,
            },
            StageLatencySample {
                stage: "persist".into(),
                latency_us: 30,
                failed: true,
                timed_out: false,
                items: None,
            },
        ];
        let stats = aggregate_stage_latency(&samples_b);
        assert_eq!(stats[0].failure_count, 1);
        assert_eq!(stats[0].timeout_count, 1);
    }

    /// A stage that reports what it wrote sums it across its samples; a
    /// stage that reports no count stays without one rather than reading 0.
    #[test]
    fn a_stage_sums_the_items_its_samples_report() {
        let sample = |stage: &str, items| StageLatencySample {
            stage: stage.into(),
            latency_us: 5,
            failed: false,
            timed_out: false,
            items,
        };
        let stats = aggregate_stage_latency(&[
            sample("persist", None),
            sample("statement_vectors", Some(1)),
            sample("statement_vectors", Some(0)),
            sample("statement_vectors", Some(4)),
        ]);
        assert_eq!(stats[0].stage, "persist");
        assert_eq!(stats[0].items, None);
        assert_eq!(stats[1].stage, "statement_vectors");
        assert_eq!(stats[1].items, Some(5));
        assert_eq!(stats[1].samples, 3);
    }

    /// One healthy stage per listed duration.
    fn stage_samples(latencies: &[u64]) -> Vec<StageLatencySample> {
        latencies
            .iter()
            .map(|&latency_us| StageLatencySample {
                stage: "persist".into(),
                latency_us,
                failed: false,
                timed_out: false,
                items: None,
            })
            .collect()
    }

    /// `blackbox::latency::percentile`'s rank, transcribed. Its own tests pin
    /// `percentile(1..=100, 0.99) == 99` and `(.., 1.0) == 100`, asserted below
    /// so a transcription that drifted cannot certify this comparison.
    fn nearest_rank(sorted: &[u64], q: f64) -> u64 {
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let idx = (((sorted.len() as f64) * q).ceil() as usize)
            .saturating_sub(1)
            .min(sorted.len() - 1);
        sorted[idx]
    }

    /// `score::stats::sampling::percentile_sorted`'s rank, transcribed.
    fn interpolated(sorted: &[u64], q: f64) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let pos = q * (sorted.len() - 1) as f64;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
        let frac = pos - pos.floor();
        #[allow(clippy::cast_precision_loss)]
        {
            sorted[lo] as f64 * (1.0 - frac) + sorted[hi] as f64 * frac
        }
    }

    /// `p50_us` is the p50 order statistic, not an arithmetic median: an
    /// even sample answers with the upper of the two middle observations.
    #[test]
    fn p50_us_is_the_upper_middle_observation_for_an_even_sample() {
        let stats = aggregate_stage_latency(&stage_samples(&[10, 20, 30, 40]));
        assert_eq!(stats[0].samples, 4);
        assert_eq!(
            stats[0].p50_us, 30,
            "floor(4*0.5)=2 selects the upper middle observation"
        );
        assert_ne!(
            stats[0].p50_us, 25,
            "the mean of the two middle values is not an observed latency"
        );
        assert_ne!(
            stats[0].p50_us, 20,
            "nearest-rank ceil(4*0.5)-1=1 would answer the lower middle"
        );
    }

    /// The boundary between the three conventions, from all three sides. A
    /// change that unified them would move every published `p50_us` and
    /// `p95_us`.
    #[test]
    fn the_three_percentile_conventions_disagree_on_one_ladder() {
        let ladder: Vec<u64> = (1..=100).collect();
        assert_eq!(nearest_rank(&ladder, 0.99), 99, "transcription check");
        assert_eq!(nearest_rank(&ladder, 1.0), 100, "transcription check");

        let stats = aggregate_stage_latency(&stage_samples(&ladder));
        assert_eq!(stats[0].p50_us, 51, "floor(100*0.5)=50 -> ladder[50]");
        assert_eq!(stats[0].p95_us, 96, "floor(100*0.95)=95 -> ladder[95]");

        assert_eq!(nearest_rank(&ladder, 0.5), 50);
        assert_eq!(nearest_rank(&ladder, 0.95), 95);
        assert!((interpolated(&ladder, 0.5) - 50.5).abs() < 1e-9);
        assert!((interpolated(&ladder, 0.95) - 95.05).abs() < 1e-9);

        // `[1, 2]` at q=0.5: 2 here, 1.5 interpolated, 1 nearest-rank.
        let pair = [1_u64, 2];
        assert_eq!(aggregate_stage_latency(&stage_samples(&pair))[0].p50_us, 2);
        assert!((interpolated(&pair, 0.5) - 1.5).abs() < 1e-9);
        assert_eq!(nearest_rank(&pair, 0.5), 1);
    }

    /// The crate's two latency aggregators rank identically. A change to
    /// either that moved `p50_us` off `write_ack_p50_ms` would publish two
    /// different p50s for the same durations. Units differ (µs here, ms
    /// there); the ranks must not.
    #[test]
    fn stage_latency_ranks_match_the_score_latency_convention() {
        use crate::bench::score::latency::compute_latency_stats;
        use crate::bench::score::metrics::ConversationWriteCounts;

        for durations in [
            vec![7_u64],
            vec![5, 5, 5],
            vec![10, 20, 30, 40],
            vec![10, 20, 100, 30, 40],
            (1..=100).collect::<Vec<u64>>(),
        ] {
            let writes = [ConversationWriteCounts {
                ack_ms: durations.clone(),
                ..ConversationWriteCounts::default()
            }];
            let latency = compute_latency_stats(&[], &writes);
            let stage = aggregate_stage_latency(&stage_samples(&durations));
            assert_eq!(
                Some(stage[0].p50_us),
                latency.write_ack_p50_ms,
                "p50 rank differs for {durations:?}"
            );
            assert_eq!(
                Some(stage[0].p95_us),
                latency.write_ack_p95_ms,
                "p95 rank differs for {durations:?}"
            );
        }
    }
}
