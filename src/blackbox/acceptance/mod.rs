//! The v1.0 acceptance orchestrator.
//!
//! Composes the pillars into one gated run and a single pass/fail report:
//! per-verb latency + throughput (Phase 2), recall quality (Phase 4), the
//! core black-box scenarios (Phase 3), and restart-recovery (Phase 3b).
//! This is the artifact that closes the acceptance scale-run gate.
//!
//! Two tiers of gate live in the same report:
//! - **Correctness** gates (scenarios, recall@1, restart-recovery) must
//!   pass anywhere, including a slow dev box.
//! - **Performance** gates (latency, throughput) only carry their spec
//!   meaning on quiet reference hardware; under emulation they report
//!   measured-vs-target honestly and will usually FAIL — that's expected.
//!
//! `all_pass()` is the release gate; run it at the spec scale (1M) on
//! reference hardware.

mod config;
mod run;
#[cfg(test)]
mod tests;

pub use config::AcceptanceConfig;
pub use run::run_acceptance;

/// One acceptance gate.
#[derive(Debug, Clone)]
pub struct Gate {
    /// Gate name (e.g. `latency:recall`, `restart_recovery`).
    pub name: String,
    /// `true` for performance gates whose verdict is only meaningful on
    /// reference hardware; informational on a dev box.
    pub perf: bool,
    /// Whether this gate passed.
    pub passed: bool,
    /// Human-readable explanation (why it passed / how it failed).
    pub detail: String,
}

/// Full acceptance run result.
#[derive(Debug, Clone)]
pub struct AcceptanceReport {
    /// All gates, in run order.
    pub gates: Vec<Gate>,
}

impl AcceptanceReport {
    /// Every gate passed — the release gate.
    #[must_use]
    pub fn all_pass(&self) -> bool {
        self.gates.iter().all(|g| g.passed)
    }

    /// Only the correctness (non-perf) gates passed — the meaningful
    /// verdict on non-reference hardware.
    #[must_use]
    pub fn correctness_pass(&self) -> bool {
        self.gates.iter().filter(|g| !g.perf).all(|g| g.passed)
    }

    /// Human-readable per-gate report.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut s = String::from("=== v1.0 acceptance report ===\n");
        for g in &self.gates {
            s.push_str(&format!(
                "  [{}]{} {} — {}\n",
                if g.passed { "PASS" } else { "FAIL" },
                if g.perf { " (perf)" } else { "" },
                g.name,
                g.detail,
            ));
        }
        s.push_str(&format!(
            "correctness: {}   overall: {}\n",
            yn(self.correctness_pass()),
            yn(self.all_pass()),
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
