//! Latency sampling: one operation's elapsed milliseconds, and percentiles
//! over a run's sample set.
//!
//! Takes a [`Duration`] rather than an `Instant` because the suites clock
//! their operations on two different clocks — `scale` and `scale::throughput`
//! on [`std::time::Instant`], `soak` on `tokio::time::Instant` — and both
//! report elapsed time as a `std::time::Duration`.

use std::time::Duration;

/// A measured duration in milliseconds.
pub(super) fn millis(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// Nearest-rank percentile over a slice (sorts in place). Empty → 0.0.
///
/// Nearest-rank: the result is always one of `samples`, never a value
/// between two of them. `bench::score::stats`'s `percentile_sorted` is the
/// linear-interpolated percentile and answers differently on the same input
/// — the two are different functions and neither substitutes for the other.
pub(super) fn percentile(samples: &mut [f64], q: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = (((samples.len() as f64) * q).ceil() as usize)
        .saturating_sub(1)
        .min(samples.len() - 1);
    samples[idx]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The body every collapsed `percentile` copy carried, kept here so the
    /// merged helper is checked against what it replaced rather than against
    /// a restatement of itself.
    fn percentile_as_replaced(samples: &mut [f64], q: f64) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = (((samples.len() as f64) * q).ceil() as usize)
            .saturating_sub(1)
            .min(samples.len() - 1);
        samples[idx]
    }

    /// The body every collapsed `ms` / `elapsed_ms` copy carried, with the
    /// `Instant` argument the merged helper no longer takes resolved to the
    /// duration those copies measured.
    fn millis_as_replaced(d: Duration) -> f64 {
        d.as_secs_f64() * 1000.0
    }

    /// Sample sets with duplicates, reversed order and unsorted input — the
    /// shapes a latency run actually produces.
    fn probe_samples() -> Vec<Vec<f64>> {
        vec![
            vec![],
            vec![7.0],
            vec![1.0, 2.0],
            vec![2.0, 1.0],
            vec![5.0, 5.0, 5.0],
            (1..=100).map(f64::from).collect(),
            (1..=100).rev().map(f64::from).collect(),
            vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0, 5.0],
            vec![0.0, 0.5, 0.25, 100.0, 99.5],
        ]
    }

    #[test]
    fn percentile_agrees_with_the_body_it_replaced() {
        for v in probe_samples() {
            for q in [0.0, 0.01, 0.25, 0.5, 0.9, 0.95, 0.99, 1.0] {
                let mut a = v.clone();
                let mut b = v.clone();
                assert_eq!(
                    percentile(&mut a, q),
                    percentile_as_replaced(&mut b, q),
                    "samples {v:?} at q={q}"
                );
                // The in-place sort is part of the contract: both leave the
                // caller's slice in the same order.
                assert_eq!(a, b, "post-call order differs for {v:?} at q={q}");
            }
        }
    }

    #[test]
    fn percentile_nearest_rank() {
        let mut v: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(percentile(&mut v, 0.50), 50.0);
        assert_eq!(percentile(&mut v, 0.99), 99.0);
        assert_eq!(percentile(&mut v.clone(), 1.0), 100.0);
    }

    #[test]
    fn percentile_empty_is_zero() {
        let mut v: Vec<f64> = vec![];
        assert_eq!(percentile(&mut v, 0.5), 0.0);
    }

    #[test]
    fn percentile_returns_a_sample_never_an_interpolation() {
        // Two samples at the median is where nearest-rank and linear
        // interpolation disagree: nearest-rank answers 1.0, the
        // interpolated form answers 1.5. Latency gates read this one.
        let mut v = vec![1.0, 2.0];
        assert_eq!(percentile(&mut v, 0.5), 1.0);
        for sorted in probe_samples().into_iter().filter(|v| !v.is_empty()) {
            for q in [0.1, 0.5, 0.9, 0.99] {
                let mut v = sorted.clone();
                let got = percentile(&mut v, q);
                assert!(
                    sorted.contains(&got),
                    "{got} is not a member of {sorted:?} (q={q})"
                );
            }
        }
    }

    #[test]
    fn millis_agrees_with_the_body_it_replaced() {
        for d in [
            Duration::ZERO,
            Duration::from_nanos(1),
            Duration::from_micros(1),
            Duration::from_millis(1),
            Duration::from_millis(1500),
            Duration::from_secs(1),
            Duration::from_secs(90),
        ] {
            assert_eq!(millis(d), millis_as_replaced(d), "{d:?}");
        }
    }

    #[test]
    fn millis_is_milliseconds() {
        assert_eq!(millis(Duration::ZERO), 0.0);
        assert_eq!(millis(Duration::from_millis(1)), 1.0);
        assert_eq!(millis(Duration::from_secs(2)), 2000.0);
        // Sub-millisecond resolution survives: a latency gate compares
        // against budgets as low as 1 ms.
        assert_eq!(millis(Duration::from_micros(250)), 0.25);
    }
}
