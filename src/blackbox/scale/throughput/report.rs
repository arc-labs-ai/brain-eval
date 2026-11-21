//! The per-verb outcome and the report it rolls up into: which number is a
//! perf signal, which is a correctness verdict, and how each is gated.

use crate::blackbox::scale::VerbTarget;

/// Per-verb concurrent-throughput outcome.
#[derive(Debug, Clone)]
pub struct VerbThroughput {
    /// Verb measured.
    pub verb: &'static str,
    /// Concurrent connections used.
    pub clients: usize,
    /// Measured window length in seconds.
    pub window_secs: f64,
    /// Successful ops across all connections in the window.
    pub ops: u64,
    /// Protocol / server / connection errors — real defects.
    pub errors: u64,
    /// Requests that exceeded the client deadline — a slowness signal, not
    /// a defect (see module docs).
    pub timeouts: u64,
    /// Achieved aggregate ops/second (successful ops only).
    pub ops_per_sec: f64,
    /// Median per-op latency under load, milliseconds.
    pub p50_ms: f64,
    /// 99th-percentile per-op latency under load, milliseconds.
    pub p99_ms: f64,
    /// Spec / informational ops/s floor for this verb.
    pub target_ops_per_sec: f64,
    /// Spec per-verb latency budget (`spec/19_benchmarks` §Latency) this
    /// verb's measured p50/p99 are gated against.
    pub latency_target: VerbTarget,
}

impl VerbThroughput {
    /// Met its ops/s floor (the perf verdict; meaningful on ref-HW only).
    #[must_use]
    pub fn meets_floor(&self) -> bool {
        self.ops_per_sec >= self.target_ops_per_sec
    }

    /// Met its spec per-verb latency budget under load (the latency perf
    /// verdict; meaningful on ref-HW only). A verb whose spec bounds only
    /// P50 (`latency_target.p99_ms == INFINITY`) gates on P50 alone.
    #[must_use]
    pub fn meets_latency(&self) -> bool {
        self.latency_target.pass(self.p50_ms, self.p99_ms)
    }

    /// No real (non-timeout) errors — the correctness verdict. Must hold on
    /// any hardware. Timeouts under load are perf, not correctness.
    #[must_use]
    pub fn clean(&self) -> bool {
        self.errors == 0
    }
}

/// Full concurrent-throughput report.
#[derive(Debug, Clone)]
pub struct ConcurrentReport {
    /// One result per measured verb.
    pub results: Vec<VerbThroughput>,
}

impl ConcurrentReport {
    /// Every verb ran with zero real errors and the run did real work
    /// overall — the correctness gate. Holds on any hardware.
    #[must_use]
    pub fn no_errors(&self) -> bool {
        !self.results.is_empty()
            && self.results.iter().all(VerbThroughput::clean)
            && self.results.iter().map(|r| r.ops).sum::<u64>() > 0
    }

    /// Every verb met its ops/s floor — the perf gate (ref-HW only).
    #[must_use]
    pub fn all_meet_floor(&self) -> bool {
        !self.results.is_empty() && self.results.iter().all(VerbThroughput::meets_floor)
    }

    /// One-line-per-verb summary for the correctness gate detail.
    #[must_use]
    pub fn error_summary(&self) -> String {
        self.results
            .iter()
            .map(|r| {
                format!(
                    "{}: {} ok / {} err / {} timeout",
                    r.verb, r.ops, r.errors, r.timeouts
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// Human-readable table.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut s = String::from("=== concurrent throughput ===\n");
        for r in &self.results {
            s.push_str(&format!(
                "  {:<16} {:>9.1} ops/s (≥{:>8.0}) [{}]  p50 {:>7.2}ms p99 {:>7.2}ms  \
                 ops={} err={} timeout={} clients={} win={:.2}s\n",
                r.verb,
                r.ops_per_sec,
                r.target_ops_per_sec,
                if r.meets_floor() { "PASS" } else { "FAIL" },
                r.p50_ms,
                r.p99_ms,
                r.ops,
                r.errors,
                r.timeouts,
                r.clients,
                r.window_secs,
            ));
        }
        s.push_str(&format!(
            "no-errors: {}   meets-floor: {}\n",
            yn(self.no_errors()),
            yn(self.all_meet_floor()),
        ));
        s
    }
}

fn yn(b: bool) -> &'static str {
    if b {
        "PASS"
    } else {
        "FAIL"
    }
}

/// Nearest-rank percentile (sorts in place). Empty → 0.0.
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

    fn sample(verb: &'static str, ops: u64, errors: u64, timeouts: u64) -> VerbThroughput {
        VerbThroughput {
            verb,
            clients: 4,
            window_secs: 1.0,
            ops,
            errors,
            timeouts,
            ops_per_sec: ops as f64,
            p50_ms: 1.0,
            p99_ms: 2.0,
            target_ops_per_sec: 5.0,
            latency_target: VerbTarget {
                p50_ms: 1.0,
                p99_ms: 5.0,
            },
        }
    }

    #[test]
    fn percentile_nearest_rank() {
        let mut v: Vec<f64> = (1..=100).map(|x| x as f64).collect();
        assert_eq!(percentile(&mut v, 0.50), 50.0);
        assert_eq!(percentile(&mut v, 0.99), 99.0);
    }

    #[test]
    fn percentile_empty_is_zero() {
        let mut v: Vec<f64> = vec![];
        assert_eq!(percentile(&mut v, 0.5), 0.0);
    }

    #[test]
    fn clean_ignores_timeouts_but_not_errors() {
        // Timeouts are perf, not correctness: a verb with timeouts but no
        // protocol/server errors is still clean.
        assert!(sample("query", 10, 0, 5).clean());
        assert!(!sample("query", 10, 1, 0).clean());
    }

    #[test]
    fn no_errors_needs_work_and_no_real_errors() {
        // All clean + real work → pass.
        let good = ConcurrentReport {
            results: vec![sample("encode", 10, 0, 2)],
        };
        assert!(good.no_errors());

        // A real error anywhere → fail.
        let bad = ConcurrentReport {
            results: vec![sample("encode", 10, 0, 0), sample("query", 5, 1, 0)],
        };
        assert!(!bad.no_errors());

        // Zero work overall (everything timed out) → not a correctness pass.
        let idle = ConcurrentReport {
            results: vec![sample("query", 0, 0, 8)],
        };
        assert!(!idle.no_errors());

        // Empty → fail.
        assert!(!ConcurrentReport { results: vec![] }.no_errors());
    }

    #[test]
    fn meets_latency_gates_at_the_budget() {
        // Sample's latency_target is p50 ≤ 1 ms, p99 ≤ 5 ms.
        let mut r = sample("statement_create", 10, 0, 0);
        r.p50_ms = 1.0;
        r.p99_ms = 5.0;
        // At the budget on both axes → passes.
        assert!(r.meets_latency());
        // p50 over budget → fails.
        r.p50_ms = 1.5;
        assert!(!r.meets_latency());
    }

    #[test]
    fn meets_latency_p50_only_when_p99_ungated() {
        // A verb whose spec bounds only P50 (p99 = INFINITY) gates on P50.
        let mut r = sample("entity_resolve", 10, 0, 0);
        r.latency_target = VerbTarget {
            p50_ms: 1.0,
            p99_ms: f64::INFINITY,
        };
        r.p50_ms = 1.0;
        r.p99_ms = 9_999.0; // arbitrarily large P99 tolerated
        assert!(r.meets_latency());
        r.p50_ms = 1.1; // over the P50 floor → fails
        assert!(!r.meets_latency());
    }
}
