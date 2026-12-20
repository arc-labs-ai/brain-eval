//! Per-phase stream reports and the human-readable open-loop report.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use super::reclaim::{ReclaimCalls, ReclaimWork, Rss};
use super::{OpenLoopReport, Phase, Verdict};

/// Latencies include measured failures and are taken from intended issue time.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct StreamReport {
    pub count: u64,
    pub late_issues: u64,
    pub errors: u64,
    pub first_error: Option<String>,
    pub p50_ms: f64,
    pub p99_ms: f64,
    pub p999_ms: f64,
    pub max_ms: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct PhaseReport {
    pub phase: Phase,
    pub recall: StreamReport,
    pub encode: Option<StreamReport>,
    pub rss: Option<Rss>,
    pub reclaim: ReclaimWork,
    pub scrape_failures: u64,
    pub scrape_max_ms: f64,
    pub opening_snapshot_ms: f64,
    pub run_now: ReclaimCalls,
}

impl OpenLoopReport {
    /// Human-readable report with milliseconds for latency and bytes for RSS.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "stream_limit={} connection_count={}",
            self.connections.stream_limit, self.connections.connection_count,
        );
        if let Some(limit) = self.connections.encode_stream_limit {
            let _ = writeln!(out, "encode_stream_limit={limit}");
        }
        for phase in &self.phases {
            let label = phase.phase.label();
            let streams = [
                ("recall", Some(&phase.recall)),
                ("encode", phase.encode.as_ref()),
            ];
            for (verb, samples) in streams {
                if let Some(s) = samples {
                    let _ = write!(
                        out,
                        "{label} {verb} n={} late={} errors={} p50={:.3} p99={:.3} p99.9={:.3} max={:.3} ms",
                        s.count, s.late_issues, s.errors, s.p50_ms, s.p99_ms, s.p999_ms, s.max_ms,
                    );
                    if let Some(error) = &s.first_error {
                        let _ = write!(out, " first_error={error:?}");
                    }
                    out.push('\n');
                }
            }
            if let Some(rss) = phase.rss {
                let _ = writeln!(
                    out,
                    "{label} RSS max={} end={} bytes",
                    rss.max_bytes, rss.end_bytes
                );
            }
            let _ = writeln!(
                out,
                "{label} run-now made={} failed={}",
                phase.run_now.made, phase.run_now.failed,
            );
            let work = phase.reclaim;
            let _ = writeln!(
                out,
                "{label} reclaim cycles={} processed={} errors={} active_secs={} scrape_failures={} scrape_max_ms={:.3} opening_snapshot_ms={:.3}",
                work.cycles, work.processed, work.errors, work.active_secs, phase.scrape_failures, phase.scrape_max_ms, phase.opening_snapshot_ms,
            );
        }
        match self.verdict() {
            Verdict::Pass { ratio } => {
                let _ = writeln!(
                    out,
                    "recall p99 ratio {ratio:.3} (limit {:.3}) [PASS]",
                    self.config.max_p99_ratio,
                );
            }
            Verdict::Fail { reason } => {
                let _ = writeln!(out, "[FAIL: {reason}]");
            }
        }
        out
    }
}
