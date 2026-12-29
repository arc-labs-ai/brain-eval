//! The verbs besides run, plan and the run inspections: `datasets`,
//! `report`, `diag probe`, `system acceptance`, `system soak` and
//! `system reclaim-latency`.
//!
//! Every suite in `blackbox` returns its report and this module turns that
//! report into an exit code, so the gate a command enforces is stated in the
//! binary rather than buried in the suite.

mod inspect;
mod probe;
mod system;
#[cfg(test)]
mod tests;

pub use inspect::{datasets_cmd, report_cmd};
pub use probe::probe_cmd;
pub use system::{acceptance_cmd, reclaim_latency_cmd, soak_cmd};
