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

use crate::client::server::ServerHandle;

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

enum VolumeScenarioError {
    Scenario(String),
    Retain {
        scenario: Option<String>,
        cleanup: crate::client::server::ServerError,
    },
}

impl From<String> for VolumeScenarioError {
    fn from(detail: String) -> Self {
        Self::Scenario(detail)
    }
}

impl VolumeScenarioError {
    fn boot(context: &str, error: crate::client::server::ServerError) -> Self {
        use crate::client::server::ServerError;

        match error {
            ServerError::BootCleanup { boot, cleanup } => Self::Retain {
                scenario: Some(format!("{context}: {boot}")),
                cleanup: *cleanup,
            },
            error @ ServerError::CreateUnconfirmed { .. } => Self::Retain {
                scenario: Some(context.to_owned()),
                cleanup: error,
            },
            error => Self::Scenario(format!("{context}: {error}")),
        }
    }

    fn after_stop<T>(
        result: Result<T, String>,
        stop: Result<(), crate::client::server::ServerError>,
    ) -> Result<T, Self> {
        match stop {
            Ok(()) => result.map_err(Self::Scenario),
            Err(cleanup) => Err(Self::Retain {
                scenario: result.err(),
                cleanup,
            }),
        }
    }
}

async fn finish_volume_scenario(
    name: &'static str,
    volume: &str,
    result: Result<ScenarioOutcome, VolumeScenarioError>,
) -> ScenarioOutcome {
    let outcome = match result {
        Err(VolumeScenarioError::Retain { scenario, cleanup }) => {
            let detail = match scenario {
                Some(scenario) => format!("{scenario}; cleanup unconfirmed: {cleanup}"),
                None => format!("cleanup unconfirmed: {cleanup}"),
            };
            return ScenarioOutcome::fail(name, format!("{detail}; retained volume {volume}"));
        }
        Ok(outcome) => outcome,
        Err(VolumeScenarioError::Scenario(detail)) => ScenarioOutcome::fail(name, detail),
    };
    crate::client::server::remove_volume(volume).await;
    outcome
}

/// Run the core black-box scenarios against `server`.
pub async fn run_core_scenarios(server: &ServerHandle) -> Vec<ScenarioOutcome> {
    vec![
        multi_space_isolation(server).await,
        plan_reason_isolation(server).await,
        encode_recall_forget(server).await,
        txn_read_your_writes(server).await,
        delegated_txn(server).await,
    ]
}

/// Run the operator-admin acceptance scenarios ("E7") — the audit log,
/// derived-index rebuild, and metrics-family completeness. These drive the
/// admin HTTP plane (audit / rebuild) and the `/metrics` endpoint in addition
/// to the wire path using the credentials and ports bound to `server`.
pub async fn run_admin_scenarios(server: &ServerHandle) -> Vec<ScenarioOutcome> {
    vec![
        audit_derivation_logged(server).await,
        index_rebuild(server).await,
        resumable_backfill(server).await,
        metrics_families_present(server).await,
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

#[cfg(all(test, unix))]
mod named_volume_teardown_tests {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;
    use std::time::Duration;

    use tokio::process::Command;

    use super::*;
    use crate::client::server::{DockerServerOpts, ServerError};

    const CASE: &str = "BRAIN_EVAL_NAMED_VOLUME_CASE";
    const VOLUME: &str = "fixture-volume";
    const ID: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    #[tokio::test]
    async fn malformed() {
        if std::env::var_os(CASE).is_none() {
            run_fixture("malformed").await;
            return;
        }

        let outcome = storage_footprint(opts(), 1, None).await;
        assert_retained(&outcome, &["did not return a full container ID"]);
    }

    #[tokio::test]
    async fn boot_refused() {
        if std::env::var_os(CASE).is_none() {
            run_fixture("boot_refused").await;
            return;
        }

        let outcome = restart_recovery(opts()).await;
        assert_retained(
            &outcome,
            &["injected start refusal", "injected rm refusal 2", ID],
        );

        let result = VolumeScenarioError::after_stop(
            Err::<ScenarioOutcome, _>("scenario assertion failed".into()),
            Err(ServerError::NoOwnedContainer),
        );
        let outcome = finish_volume_scenario("fixture", VOLUME, result).await;
        assert_retained(
            &outcome,
            &["scenario assertion failed", "requires an owned container"],
        );
    }

    fn opts() -> DockerServerOpts {
        DockerServerOpts {
            data_volume: Some(VOLUME.into()),
            ..DockerServerOpts::default()
        }
    }

    fn assert_retained(outcome: &ScenarioOutcome, causes: &[&str]) {
        assert!(!outcome.passed && !outcome.advisory);
        for cause in causes {
            assert!(outcome.detail.contains(cause), "{}", outcome.detail);
        }
        assert!(
            outcome
                .detail
                .ends_with(&format!("retained volume {VOLUME}")),
            "{}",
            outcome.detail
        );
    }

    async fn run_fixture(case: &str) {
        let dir =
            std::env::temp_dir().join(format!("eval-named-volume-{case}-{}", uuid::Uuid::now_v7()));
        fs::create_dir(&dir).unwrap();
        let docker = dir.join("docker");
        let calls = dir.join("calls");
        let exits = dir.join("exits");
        fs::write(&calls, "").unwrap();
        fs::write(&exits, "").unwrap();
        fs::write(
            &docker,
            r#"#!/bin/sh
set -eu
trap 'printf "%s\n" "$1" >> "$BRAIN_EVAL_NAMED_VOLUME_EXITS"' EXIT
printf '%s\n' "$1" >> "$BRAIN_EVAL_NAMED_VOLUME_CALLS"
id=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
case "$1" in
  create)
    if [ "$BRAIN_EVAL_NAMED_VOLUME_CASE" = malformed ]; then
      printf 'not-an-id\n'
    else
      printf '%s\n' "$id"
    fi
    ;;
  start)
    [ "$2" = "$id" ]
    printf 'injected start refusal\n' >&2
    exit 17
    ;;
  rm)
    [ "$2" = -fv ]
    [ "$3" = "$id" ]
    count=$(/usr/bin/grep -c '^rm$' "$BRAIN_EVAL_NAMED_VOLUME_CALLS")
    printf 'injected rm refusal %s\n' "$count" >&2
    exit 18
    ;;
  *) exit 2 ;;
esac
"#,
        )
        .unwrap();
        fs::set_permissions(&docker, fs::Permissions::from_mode(0o700)).unwrap();

        let output = tokio::time::timeout(
            Duration::from_secs(5),
            Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    &format!("blackbox::system::named_volume_teardown_tests::{case}"),
                ])
                .env(CASE, case)
                .env("BRAIN_EVAL_NAMED_VOLUME_CALLS", &calls)
                .env("BRAIN_EVAL_NAMED_VOLUME_EXITS", &exits)
                .env("PATH", &dir)
                .env("BRAIN__LLM__API_KEY", "synthetic-llm-key")
                .env("BRAIN_EMBED_OPENAI_KEY", "synthetic-embedding-key")
                .kill_on_drop(true)
                .output(),
        )
        .await;
        let expected = expected_calls(case);
        let log = settled_log(&calls, &exits, expected).await;
        fs::remove_dir_all(dir).unwrap();

        let output = output.expect("fixture exceeded five seconds").unwrap();
        assert!(
            output.status.success(),
            "isolated {case} fixture failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        assert_eq!(log, expected);
    }

    /// The Docker calls a case makes: a malformed create stops there; a
    /// refused boot is removed twice, then once more in the background when
    /// the unremoved container is dropped.
    fn expected_calls(case: &str) -> &'static str {
        if case == "malformed" {
            "create\n"
        } else {
            "create\nstart\nrm\nrm\nrm\n"
        }
    }

    /// The calls log once every Docker call, including the background
    /// removal that outlives the fixture process, has been made and has
    /// exited; the fixture directory may be removed only then.
    async fn settled_log(calls: &Path, exits: &Path, expected: &str) -> String {
        let lines = |path: &Path| fs::read_to_string(path).unwrap_or_default();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let log = lines(calls);
            let settled =
                log.len() >= expected.len() && lines(exits).lines().count() == log.lines().count();
            if settled || tokio::time::Instant::now() >= deadline {
                return log;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
}
