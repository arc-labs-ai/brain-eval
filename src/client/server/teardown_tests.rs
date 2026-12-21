//! Explicit Docker teardown against a fake `docker` on `PATH`, run in child test processes.

use tokio::process::Command;

use std::net::SocketAddr;
use std::process::ExitCode;
use std::time::Duration;

use super::docker::OwnedContainer;
use super::*;
use crate::client::{CredentialError, Environment};

#[tokio::test]
async fn removal_timeout_displays_whole_seconds() {
    let source = tokio::time::timeout(Duration::ZERO, std::future::pending::<()>())
        .await
        .unwrap_err();
    let error = ServerError::RemovalTimeout {
        timeout: Duration::from_secs(5),
        source,
    };
    assert_eq!(error.to_string(), "docker rm -fv exceeded 5 seconds");
}

#[cfg(unix)]
#[tokio::test]
async fn explicit_docker_teardown() {
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;

    const FIXTURE: &str = "BRAIN_EVAL_TEARDOWN_FIXTURE";
    const CASE: &str = "BRAIN_EVAL_TEARDOWN_CASE";
    const ID: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    if let Some(dir) = std::env::var_os(FIXTURE).map(PathBuf::from) {
        let case = std::env::var(CASE).unwrap();
        let calls = || std::fs::read_to_string(dir.join("calls")).unwrap_or_default();
        let wait_for_calls = |expected: &'static str| async move {
            tokio::time::timeout(Duration::from_secs(3), async {
                while calls() != expected {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("fake Docker call log");
        };
        let new_handle = || {
            ServerHandle::external(
                SocketAddr::from(([127, 0, 0, 1], 8080)),
                &Environment::empty(),
            )
        };
        if matches!(case.as_str(), "volume-deadline" | "volume-busy") {
            if case == "volume-busy" {
                tracing_subscriber::fmt()
                    .with_ansi(false)
                    .with_max_level(tracing::Level::WARN)
                    .init();
            }
            tokio::time::timeout(Duration::from_secs(5), remove_volume("fixture-volume"))
                .await
                .expect("volume removal should return within 5 seconds");
            let log = calls();
            if case == "volume-busy" {
                assert!(log.lines().count() > 1, "expected retries, got {log:?}");
                assert!(log.lines().all(|line| line == "volume"), "{log:?}");
            } else {
                assert_eq!(log, "volume\n");
            }
            return;
        }
        if case == "boot" {
            let Err(ServerError::BootCleanup { boot, cleanup }) = ServerHandle::start_docker(
                DockerServerOpts::default(),
                &Environment::from_pairs(&[("BRAIN__LLM__API_KEY", "fixture-llm-key")]),
            )
            .await
            else {
                panic!("expected both boot and cleanup failures");
            };
            assert!(boot.to_string().contains("injected start refusal"));
            assert!(cleanup.to_string().contains("injected rm refusal"));
            assert!(cleanup.to_string().contains(ID));
            assert!(calls().starts_with("start\nrm\nrm\n"));
            wait_for_calls("start\nrm\nrm\nrm\n").await;
            return;
        }

        let mut handle = new_handle();
        handle.container = Some(
            OwnedContainer::create(&DockerServerOpts::default(), None, &Environment::empty())
                .await
                .unwrap(),
        );
        match case.as_str() {
            "retry" => {
                handle.stop().await;
                assert_eq!(calls(), "rm\nrm\nremoved\n");
            }
            "probe-cleanup" => {
                assert_eq!(
                    finish_probe(Some(handle), Ok::<_, &str>(true), false).await,
                    ExitCode::from(1)
                );
                wait_for_calls("rm\nrm\nrm\n").await;
            }
            "refusal" => {
                assert!(!matches!(handle.stop_graceful_checked().await, Ok(true)));
                let calls = calls();
                assert!(calls.starts_with("stop\nrm\nrm\n"));
                assert!(!calls.contains("removed"));
                wait_for_calls("stop\nrm\nrm\nrm\n").await;
            }
            "deadline" => {
                let error = handle.stop_checked().await.unwrap_err();
                let ServerError::RemovalUnconfirmed {
                    container_id,
                    source,
                } = error
                else {
                    panic!("expected unconfirmed removal");
                };
                assert_eq!(container_id, ID);
                assert!(matches!(*source, ServerError::RemovalTimeout { .. }));
                assert_eq!(source.to_string(), "docker rm -fv exceeded 5 seconds");
                assert!(calls().starts_with("rm\nrm\n"));
                wait_for_calls("rm\nrm\nrm\nremoved\n").await;
            }
            "graceful" => {
                assert!(!handle.stop_graceful_checked().await.unwrap());
                assert_eq!(calls(), "stop\nrm\nremoved\n");
            }
            "graceful-refusal" => {
                let error = handle.stop_graceful_checked().await.unwrap_err();
                let ServerError::StopCleanup { stop, cleanup } = error else {
                    panic!("expected stop and removal failures, got {error}");
                };
                assert!(matches!(
                    *stop,
                    ServerError::Docker { context, detail }
                        if context == "stop" && detail.contains("injected stop refusal")
                ));
                let ServerError::RemovalUnconfirmed {
                    container_id,
                    source,
                } = *cleanup
                else {
                    panic!("expected unconfirmed removal, got {cleanup}");
                };
                assert_eq!(container_id, ID);
                assert!(matches!(
                    *source,
                    ServerError::Docker { context, detail }
                        if context == "rm" && detail.contains("injected rm refusal")
                ));
                assert!(calls().starts_with("stop\nrm\nrm\n"));
                wait_for_calls("stop\nrm\nrm\nrm\n").await;
            }
            "cancel" => {
                tokio::select! {
                    _ = handle.stop_checked() => panic!("removal completed before cancellation"),
                    () = wait_for_calls("rm\n") => {}
                }
                wait_for_calls("rm\nrm\nremoved\n").await;
            }
            "unowned" => {
                handle.keep_alive();
                assert!(matches!(
                    handle.stop_checked().await,
                    Err(ServerError::NoOwnedContainer)
                ));
                new_handle().stop().await;
                assert!(matches!(
                    new_handle().stop_graceful_checked().await,
                    Err(ServerError::NoOwnedContainer)
                ));
                assert!(calls().is_empty());
            }
            _ => panic!("unknown teardown fixture"),
        }
        if case == "retry" {
            tokio::time::sleep(Duration::from_millis(100)).await;
            assert_eq!(calls(), "rm\nrm\nremoved\n");
        }
        return;
    }

    for case in [
        "retry",
        "probe-cleanup",
        "refusal",
        "deadline",
        "graceful",
        "graceful-refusal",
        "cancel",
        "unowned",
        "volume-deadline",
        "volume-busy",
        "boot",
    ] {
        let dir =
            std::env::temp_dir().join(format!("eval-docker-teardown-{}", uuid::Uuid::now_v7()));
        std::fs::create_dir(&dir).unwrap();
        let docker = dir.join("docker");
        std::fs::write(
            &docker,
            r#"#!/bin/sh
set -eu
log="$BRAIN_EVAL_TEARDOWN_FIXTURE/calls"
mode="$BRAIN_EVAL_TEARDOWN_CASE"
id=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
case "$1" in
  create) printf '%s\n' "$id" ;;
  start|stop)
    [ "$2" = "$id" ]
    printf '%s\n' "$1" >> "$log"
    printf 'injected %s refusal\n' "$1" >&2
    exit 17
    ;;
  volume)
    [ "$2" = rm ]
    [ "$3" = -f ]
    [ "$4" = fixture-volume ]
    printf 'volume\n' >> "$log"
    if [ "$mode" = volume-busy ]; then
      printf 'Error response from daemon: remove fixture-volume: volume is in use\n' >&2
      exit 1
    fi
    exec /bin/sleep 30
    ;;
  rm)
    [ "$2" = -fv ]
    [ "$3" = "$id" ]
    printf 'rm\n' >> "$log"
    count=$(/usr/bin/grep -c '^rm$' "$log")
    case "$mode:$count" in
      retry:1|refusal:*|graceful-refusal:*|boot:*|probe-cleanup:*)
        printf 'injected rm refusal\n' >&2
        exit 18
        ;;
      deadline:1|deadline:2|cancel:1) exec /bin/sleep 30 ;;
    esac
    printf 'removed\n' >> "$log"
    ;;
  *) exit 2 ;;
esac
"#,
        )
        .unwrap();
        std::fs::set_permissions(&docker, std::fs::Permissions::from_mode(0o700)).unwrap();
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "client::server::teardown_tests::explicit_docker_teardown",
                "--nocapture",
            ])
            .env(FIXTURE, &dir)
            .env(CASE, case)
            .env("PATH", &dir)
            .env("BRAIN__LLM__API_KEY", "synthetic-llm-key")
            .env("BRAIN_EMBED_OPENAI_KEY", "synthetic-embedding-key")
            .kill_on_drop(true)
            .output()
            .await
            .unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        assert!(
            output.status.success(),
            "isolated {case} test failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        if case == "probe-cleanup" {
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains(&format!(
                    "error: probe cleanup failed: Docker container {ID} removal unconfirmed:"
                )) && stderr.contains("injected rm refusal"),
                "{stderr}"
            );
        }
        if case == "volume-busy" {
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                stdout.contains("Docker volume cleanup deadline exhausted"),
                "{stdout}"
            );
        }
    }
}

#[tokio::test]
async fn docker_boot_refuses_a_missing_llm_key_before_invoking_docker() {
    assert!(matches!(
        ServerHandle::start_docker(DockerServerOpts::default(), &Environment::empty()).await,
        Err(ServerError::Credential(CredentialError::MissingKey))
    ));
}
