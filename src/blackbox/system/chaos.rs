//! Kill-during-operation chaos ("E4").
//!
//! Restart-recovery ([`super::restart_recovery`]) proves a *quiesced* server
//! survives a restart. This goes further: it SIGKILLs the server **while
//! writes are in flight**, then proves the WAL-before-ack invariant
//! (invariant #1) — every write the server ACKed before the crash is still
//! there after restart, and a write that was in flight at kill time (never
//! ACKed) simply doesn't exist, with no torn/partial row served.
//!
//! `docker rm -f` is a SIGKILL (force-remove kills the container outright,
//! no SIGTERM grace), so there is no graceful flush: only records whose WAL
//! entry was fsynced before the ACK can survive. That is exactly the
//! contract under test.
//!
//! The crash/restart cycle runs `CYCLES` times against one persistent
//! volume, re-verifying **every** ACK from **all** prior cycles after each
//! restart — so it also exercises recovery idempotency across repeated
//! crashes (replaying an already-replayed WAL must not lose or duplicate
//! state).
//!
//! Cleans up the volume after confirmed container removal. `opts` must carry
//! a unique container name / ports / `data_volume`.

use std::net::SocketAddr;
use std::time::Duration;

use brain_db_sdk::wire::types::EncodeRequest;
use brain_db_sdk::CallOptions;
use brain_db_sdk::{Auth, BrainClient, ClientConfig};
use tracing::Instrument;

use super::{finish_volume_scenario, ScenarioOutcome, VolumeScenarioError};
use crate::client::server::{DockerServerOpts, ServerHandle};

const NAME: &str = "kill_during_write";
/// Crash/restart cycles. Each writes a fresh batch, is SIGKILLed mid-stream,
/// then restarts and re-verifies ALL prior ACKs.
const CYCLES: usize = 2;
/// How long writes flow before the SIGKILL, so ops are genuinely in flight.
const KILL_DELAY: Duration = Duration::from_millis(1500);
/// Settle time for docker to release the port mapping between boots.
const SETTLE: Duration = Duration::from_secs(1);
/// Cap on ACKs collected per cycle, so a fast machine does not spend the
/// whole kill window writing. The survivor count pages through MEMORY_LIST,
/// so this is no longer bounded by a RECALL top-k.
const MAX_BATCH: usize = 200;

/// SIGKILL the server mid-write across `CYCLES` cycles; every ACKed write
/// must survive every restart.
pub async fn kill_during_write(opts: DockerServerOpts) -> ScenarioOutcome {
    let Some(volume) = opts.data_volume.clone() else {
        return ScenarioOutcome::fail(
            NAME,
            "kill_during_write requires opts.data_volume (a persistent volume)",
        );
    };
    let result = run(opts).await;
    finish_volume_scenario(NAME, &volume, result).await
}

async fn run(opts: DockerServerOpts) -> Result<ScenarioOutcome, VolumeScenarioError> {
    // One space id for the whole run → one shard slice on the volume.
    let space_id = *uuid::Uuid::new_v4().as_bytes();
    let marker = format!("chaos-{}", crate::blackbox::marker::hex16(space_id));
    let mut acked: Vec<(u128, String)> = Vec::new();
    let mut next_index = 0usize;

    for cycle in 0..CYCLES {
        // Boot on the persistent volume — after cycle 0 this replays the WAL
        // of every prior (crashed) cycle.
        let server =
            ServerHandle::start_docker(opts.clone(), &crate::config::process_environment())
                .await
                .map_err(|error| {
                    VolumeScenarioError::boot(&format!("cycle {cycle}: boot"), error)
                })?;

        let pre_write = async {
            if cycle == 0 {
                let harness = server
                    .connect_fresh(space_id)
                    .await
                    .map_err(|e| format!("provision crash-test space: {e}"))?;
                harness
                    .close()
                    .await
                    .map_err(|e| format!("close provisioning client: {e}"))?;
            }
            let token = server
                .key_minter()
                .mint(space_id)
                .await
                .map_err(|e| format!("cycle {cycle}: mint: {e}"))?;
            let survived = if acked.is_empty() {
                0
            } else {
                count_survivors(server.endpoint(), &token, &marker, &acked)
                    .await
                    .map_err(|e| format!("cycle {cycle}: post-restart verify: {e}"))?
            };
            Ok::<_, String>((token, survived))
        }
        .await;
        let (token, survived) = match pre_write {
            Ok(value) => value,
            Err(error) => {
                return VolumeScenarioError::after_stop(Err(error), server.stop_checked().await);
            }
        };
        if survived != acked.len() {
            let detail = format!(
                "data loss after restart (entering cycle {cycle}): {survived}/{} ACKed \
                 writes survived",
                acked.len()
            );
            return VolumeScenarioError::after_stop(Err(detail), server.stop_checked().await);
        }

        // Write a fresh batch in a spawned task; SIGKILL mid-stream.
        let endpoint = server.endpoint();
        let marker_c = marker.clone();
        let token_c = token.clone();
        let writer = tokio::spawn(
            async move { write_until_dead(endpoint, &token_c, &marker_c, next_index).await }
                .in_current_span(),
        );
        tokio::time::sleep(KILL_DELAY).await;
        let batch = finish_crash(server, writer, cycle).await?;
        next_index += batch.len() + 16;
        acked.extend(batch);
        tokio::time::sleep(SETTLE).await;
    }

    // Final restart: the last cycle's ACKs must survive too.
    let server = ServerHandle::start_docker(opts.clone(), &crate::config::process_environment())
        .await
        .map_err(|error| VolumeScenarioError::boot("final boot", error))?;
    let survived = async {
        let token = server
            .key_minter()
            .mint(space_id)
            .await
            .map_err(|e| format!("final mint: {e}"))?;
        count_survivors(server.endpoint(), &token, &marker, &acked)
            .await
            .map_err(|e| format!("final verify: {e}"))
    }
    .await;
    let outcome = survived.and_then(|survived| {
        if survived == acked.len() {
            Ok(ScenarioOutcome::pass(
                NAME,
                format!(
                    "invariant #1: {} ACKed writes across {CYCLES} SIGKILL/restart cycles all \
                 survived (WAL-before-ack; recovery idempotent across repeated crashes)",
                    acked.len()
                ),
            ))
        } else {
            Err(format!(
                "data loss after final restart: {survived}/{} ACKed writes survived",
                acked.len()
            ))
        }
    });
    VolumeScenarioError::after_stop(outcome, server.stop_checked().await)
}

async fn finish_crash(
    server: ServerHandle,
    writer: tokio::task::JoinHandle<Vec<(u128, String)>>,
    cycle: usize,
) -> Result<Vec<(u128, String)>, VolumeScenarioError> {
    let stop = server.stop_checked().await;
    if stop.is_err() {
        writer.abort();
    }
    let (joined, stop) = match (writer.await, stop) {
        (Err(error), Err(cleanup)) if error.is_cancelled() => {
            return Err(VolumeScenarioError::Retain {
                scenario: None,
                cleanup,
            });
        }
        result => result,
    };
    let outcome = match joined {
        Ok(batch) if batch.is_empty() => Err(format!(
            "cycle {cycle}: no writes were ACKed before the kill"
        )),
        Ok(batch) => Ok(batch),
        Err(error) => Err(format!("cycle {cycle}: writer task join: {error}")),
    };
    VolumeScenarioError::after_stop(outcome, stop)
}

/// Encode a stream until the connection dies (the SIGKILL). Returns the
/// `(memory_id, cue)` of every write the server ACKed — the writes that, by
/// the WAL-before-ack contract, MUST survive the crash. A write in flight at
/// kill time errors and is never recorded.
async fn write_until_dead(
    endpoint: SocketAddr,
    token: &str,
    marker: &str,
    start_index: usize,
) -> Vec<(u128, String)> {
    let mut acked = Vec::new();
    let client = match BrainClient::connect_with(endpoint, client_config(token)).await {
        Ok(c) => c,
        Err(_) => return acked,
    };

    let mut i = start_index;
    while acked.len() < MAX_BATCH {
        let cue = format!("{marker}-{i}");
        let req = encode_req(&format!("{cue}: chaos durable fact"));
        match client.encode(&req, &CallOptions::default()).await {
            Ok(r) => acked.push((r.value.memory_id, cue)),
            Err(_) => break, // connection dropped by the SIGKILL
        }
        i += 1;
    }

    let _ = client.close().await;
    acked
}

/// Count how many of `acked` are still in the durable store after restart.
///
/// Reads MEMORY_LIST rather than RECALL — see
/// [`super::support::durable_active_memory_ids`] for why that distinction is the whole
/// point of this scenario.
async fn count_survivors(
    endpoint: SocketAddr,
    token: &str,
    marker: &str,
    acked: &[(u128, String)],
) -> Result<usize, String> {
    let client = BrainClient::connect_with(endpoint, client_config(token))
        .await
        .map_err(|e| e.to_string())?;
    let present = super::support::durable_active_memory_ids(&client, marker).await?;
    let survived = acked.iter().filter(|(id, _)| present.contains(id)).count();
    let _ = client.close().await;
    Ok(survived)
}

fn client_config(token: &str) -> ClientConfig {
    ClientConfig::new(Auth::Token(token.as_bytes().to_vec()))
}

/// An ENCODE with a fresh request id (every call writes a real row).
fn encode_req(text: &str) -> EncodeRequest {
    EncodeRequest {
        text: text.to_string(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: None,
        wait: brain_db_sdk::wire::types::WaitMode::Ack,
        allow_duplicates: false,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    use super::*;
    use crate::client::server::ServerError;

    #[tokio::test]
    async fn crash_removal_failure_retains_empty_writer_cause() {
        let writer = tokio::spawn(async { Vec::new() }.in_current_span());
        tokio::time::timeout(Duration::from_secs(1), async {
            while !writer.is_finished() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("empty writer finished");

        let server = ServerHandle::external(
            ([127, 0, 0, 1], 8080).into(),
            &crate::client::Environment::empty(),
        );
        let result = finish_crash(server, writer, 2)
            .await
            .map(|_| ScenarioOutcome::pass("chaos", "writes ACKed"));
        assert!(matches!(&result, Err(VolumeScenarioError::Retain { .. })));
        let outcome = finish_volume_scenario("chaos", "fixture-volume", result).await;
        assert!(!outcome.passed);
        assert_eq!(
            outcome.detail,
            "cycle 2: no writes were ACKed before the kill; cleanup unconfirmed: checked Docker \
             teardown requires an owned container; retained volume fixture-volume"
        );
    }

    #[tokio::test]
    async fn crash_removal_failure_joins_writer() {
        struct Dropped(Arc<AtomicBool>);

        impl Drop for Dropped {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let dropped = Arc::new(AtomicBool::new(false));
        let guard_flag = Arc::clone(&dropped);
        let (ready, started) = tokio::sync::oneshot::channel();
        let writer = tokio::spawn(
            async move {
                let _guard = Dropped(guard_flag);
                ready.send(()).expect("writer readiness receiver");
                std::future::pending().await
            }
            .in_current_span(),
        );
        started.await.expect("writer started");

        let server = ServerHandle::external(
            ([127, 0, 0, 1], 8080).into(),
            &crate::client::Environment::empty(),
        );
        let result = tokio::time::timeout(Duration::from_secs(1), finish_crash(server, writer, 0))
            .await
            .expect("crash teardown finished");
        assert!(matches!(
            result,
            Err(VolumeScenarioError::Retain {
                scenario: None,
                cleanup: ServerError::NoOwnedContainer,
            })
        ));
        assert!(dropped.load(Ordering::SeqCst), "writer still active");
    }
}
