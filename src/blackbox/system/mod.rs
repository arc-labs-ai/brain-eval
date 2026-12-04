//! System & durability scenarios.
//!
//! Black-box behavioural checks that drive a real `brain-server` through
//! the SDK and assert end-to-end contracts the substrate must hold:
//!
//! - [`multi_space_isolation`] — one space's memories are invisible to
//!   another.
//! - [`plan_reason_isolation`] — the graph-walk read verbs (PLAN / REASON)
//!   honour the same tenant wall: a `ByMemoryId` seed naming another space's
//!   memory surfaces nothing.
//! - [`encode_recall_forget`] — a memory is recallable, then gone after
//!   FORGET.
//! - [`txn_read_your_writes`] — a write buffered in a txn is visible to
//!   reads inside that txn, and to everyone after commit.
//! - [`delegated_txn`] — a txn begun with `act_as` commits its buffered
//!   writes under the delegated identity (the shared-pool gateway model at
//!   the transaction level).
//!
//! Each returns a [`ScenarioOutcome`]; [`run_core_scenarios`] runs the
//! set. Heavier durability scenarios (restart-recovery, backfill, chaos)
//! build on [`crate::client::server::ServerHandle`] and land next.

use std::net::SocketAddr;

mod support;

pub mod audit;
pub use audit::audit_derivation_logged;

pub mod backfill;
pub use backfill::resumable_backfill;

pub mod chaos;
pub use chaos::kill_during_write;

pub mod durability;
pub use durability::{graceful_shutdown_drain, restart_recovery};

pub mod invariants;
pub use invariants::run_invariant_scenarios;

pub mod isolation;
pub use isolation::{multi_space_isolation, plan_reason_isolation};

pub mod lifecycle;
pub use lifecycle::encode_recall_forget;

pub mod metrics_families;
pub use metrics_families::metrics_families_present;

pub mod rebuild;
pub use rebuild::index_rebuild;

pub mod storage;
pub use storage::storage_footprint;

pub mod txn;
pub use txn::{delegated_txn, txn_read_your_writes};

pub mod typed_graph;
pub use typed_graph::{run_typed_graph_scaffolds, run_typed_graph_scenarios};

/// Pass/fail result of one scenario.
#[derive(Debug, Clone)]
pub struct ScenarioOutcome {
    /// Scenario name.
    pub name: &'static str,
    /// Whether the scenario passed.
    pub passed: bool,
    /// Human-readable explanation (why it passed / how it failed).
    pub detail: String,
    /// Advisory (observe-only) outcome: it exercised a path whose exact server
    /// behaviour isn't yet a gated contract, so it records what it saw for
    /// later live confirmation instead of failing the suite. Advisory outcomes
    /// are printed but never counted against the acceptance gate. A `false`
    /// `passed` on an advisory outcome still means a *safe* invariant it did
    /// gate was violated (a real bug) — advisory only softens the flagged,
    /// behaviour-dependent assertion.
    pub advisory: bool,
}

impl ScenarioOutcome {
    fn pass(name: &'static str, detail: impl Into<String>) -> Self {
        Self {
            name,
            passed: true,
            detail: detail.into(),
            advisory: false,
        }
    }
    fn fail(name: &'static str, detail: impl Into<String>) -> Self {
        Self {
            name,
            passed: false,
            detail: detail.into(),
            advisory: false,
        }
    }
    /// An observe-only outcome for a scaffold: the safe invariants held, and
    /// `detail` records the behaviour observed on the flagged path. Never fails
    /// the acceptance gate — it exists so a live run surfaces the real
    /// behaviour of a deferred §19/06 item rather than baking a guess into a
    /// hard assertion.
    fn advisory(name: &'static str, detail: impl Into<String>) -> Self {
        Self {
            name,
            passed: true,
            detail: detail.into(),
            advisory: true,
        }
    }
}

/// Run the core black-box scenarios against `endpoint`.
pub async fn run_core_scenarios(endpoint: SocketAddr) -> Vec<ScenarioOutcome> {
    vec![
        multi_space_isolation(endpoint).await,
        plan_reason_isolation(endpoint).await,
        encode_recall_forget(endpoint).await,
        txn_read_your_writes(endpoint).await,
        delegated_txn(endpoint).await,
    ]
}

/// Run the operator-admin acceptance scenarios ("E7") — the audit log,
/// derived-index rebuild, and metrics-family completeness. These drive the
/// admin HTTP plane (audit / rebuild) and the `/metrics` endpoint in addition
/// to the wire path, so they read the admin secret + ports from the
/// environment (`BRAIN_EVAL_ADMIN_*`, `BRAIN_EVAL_METRICS_PORT`).
pub async fn run_admin_scenarios(endpoint: SocketAddr) -> Vec<ScenarioOutcome> {
    vec![
        audit_derivation_logged(endpoint).await,
        index_rebuild(endpoint).await,
        resumable_backfill(endpoint).await,
        metrics_families_present(endpoint).await,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outcome_constructors() {
        assert!(ScenarioOutcome::pass("x", "ok").passed);
        assert!(!ScenarioOutcome::fail("x", "bad").passed);
    }
}
