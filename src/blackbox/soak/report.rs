//! Soak samples, the soak report and its health guards.

use super::MIN_TREND_SAMPLES;

/// One periodic sample.
#[derive(Debug, Clone)]
pub struct SoakSample {
    /// Seconds since the soak started.
    pub elapsed_s: u64,
    /// Cumulative successful encodes so far.
    pub cumulative_encodes: u64,
    /// Cumulative successful recalls so far.
    pub cumulative_recalls: u64,
    /// Cumulative errors so far.
    pub cumulative_errors: u64,
    /// Known-answer recall@1 measured at this sample (drift signal).
    pub recall_at_1: f64,
    /// p99 op latency over the window since the previous sample, ms.
    pub p99_ms: f64,
    /// Process RSS at this sample, bytes (when a metrics endpoint is set).
    pub rss_bytes: Option<u64>,
}

/// Full soak result.
#[derive(Debug, Clone)]
pub struct SoakReport {
    /// Per-interval samples.
    pub samples: Vec<SoakSample>,
    /// Total successful encodes over the run.
    pub total_encodes: u64,
    /// Total successful recalls over the run.
    pub total_recalls: u64,
    /// Total errors over the run.
    pub total_errors: u64,
    /// Recall@1 floor every sample must hold.
    pub recall_floor: f64,
    /// Max allowed RSS growth ratio (max/min).
    pub max_rss_growth: f64,
    /// Max allowed p99 latency drift ratio (worst/best).
    pub max_latency_drift: f64,
}

impl SoakReport {
    /// Healthy iff: no errors; recall@1 held the floor at every sample; and
    /// — once there are enough samples — latency p99 and RSS stayed within
    /// their drift/growth tolerances.
    #[must_use]
    pub fn healthy(&self) -> bool {
        if self.total_errors != 0 || self.samples.is_empty() {
            return false;
        }
        if !self
            .samples
            .iter()
            .all(|s| s.recall_at_1 >= self.recall_floor)
        {
            return false;
        }
        if !self.latency_ok() {
            return false;
        }
        self.rss_ok()
    }

    /// Per-window p99 never drifted past `max_latency_drift × best`.
    #[must_use]
    pub fn latency_ok(&self) -> bool {
        if self.samples.len() < MIN_TREND_SAMPLES {
            return true;
        }
        let p99s: Vec<f64> = self
            .samples
            .iter()
            .map(|s| s.p99_ms)
            .filter(|v| *v > 0.0)
            .collect();
        if p99s.len() < MIN_TREND_SAMPLES {
            return true;
        }
        let best = p99s.iter().copied().fold(f64::INFINITY, f64::min);
        let worst = p99s.iter().copied().fold(0.0_f64, f64::max);
        best <= 0.0 || worst <= best * self.max_latency_drift
    }

    /// RSS never grew past `max_rss_growth × min` (leak guard). Skipped
    /// when RSS wasn't sampled.
    #[must_use]
    pub fn rss_ok(&self) -> bool {
        let rss: Vec<u64> = self.samples.iter().filter_map(|s| s.rss_bytes).collect();
        if rss.len() < MIN_TREND_SAMPLES {
            return true;
        }
        let min = *rss.iter().min().unwrap_or(&0);
        let max = *rss.iter().max().unwrap_or(&0);
        min == 0 || (max as f64) <= (min as f64) * self.max_rss_growth
    }

    /// Human-readable summary.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut s = format!(
            "=== soak report — {} encodes / {} recalls / {} errors ===\n",
            self.total_encodes, self.total_recalls, self.total_errors
        );
        for sample in &self.samples {
            let rss = sample
                .rss_bytes
                .map(|b| format!("{:.0}MiB", b as f64 / (1024.0 * 1024.0)))
                .unwrap_or_else(|| "-".to_string());
            s.push_str(&format!(
                "  t+{:>5}s  enc={:>8} rec={:>8} err={:>4}  recall@1 {:.3}  p99 {:>7.2}ms  rss {}\n",
                sample.elapsed_s,
                sample.cumulative_encodes,
                sample.cumulative_recalls,
                sample.cumulative_errors,
                sample.recall_at_1,
                sample.p99_ms,
                rss,
            ));
        }
        s.push_str(&format!(
            "latency-ok: {}  rss-ok: {}  healthy: {}\n",
            yn(self.latency_ok()),
            yn(self.rss_ok()),
            yn(self.healthy()),
        ));
        s
    }
}

fn yn(b: bool) -> &'static str {
    if b {
        "yes"
    } else {
        "no"
    }
}
