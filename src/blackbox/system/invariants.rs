//! Core-invariant acceptance scenarios ("E5").
//!
//! Black-box checks of three of Brain's seven non-negotiable invariants,
//! driven over the SDK against a live server. These are *correctness*
//! gates — they must hold on any hardware.
//!
//! - **#5 Idempotency by key.** A resent write with the same
//!   `idempotency_key` and the same params replays the original response (same
//!   `MemoryId`, no duplicate). The same `idempotency_key` with *different*
//!   params is rejected `Conflict` (`IdempotencyConflict`).
//!   (`spec/05_operations/02_write_pipeline.md` §, `spec/04…/07` §3.6.)
//! - **#6 Tombstone before reclamation.** A soft FORGET tombstones the
//!   memory — invisible to RECALL — while the record is retained during the
//!   grace window (a re-FORGET still finds it and reports
//!   `was_already_forgotten`). A hard FORGET likewise drops it from RECALL.
//!   (`spec/19_benchmarks/01_correctness_and_durability.md` §12.)
//! - **#4 Slot version on MemoryId.** A read/op against a `MemoryId` whose
//!   slot-version field is stale returns `NotFound` rather than silently
//!   serving the live slot. (`spec/02_data_model/02_memory.md` §,
//!   `spec/08_storage/01_arena.md` §.)
//!
//! Two invariants the spec gates but this black-box harness cannot reach
//! without facilities the SDK does not expose, noted for honesty:
//!
//! - *Slot reclamation + version bump after the 7-day grace* needs either a
//!   7-day wait or an immediate-reclaim admin flag (`force_reclaim_now`),
//!   which is not a confirmed wire field — so #4 is exercised via a
//!   *fabricated* stale version on a live slot, which hits the exact
//!   absent-key/version-mismatch resolution path without waiting for
//!   reclamation. The probe is a LINK (its target resolution errors
//!   `NotFound` on an absent id); FORGET is deliberately not used because a
//!   missing FORGET target is a wire-level no-op (`was_already_forgotten`),
//!   not `NotFound`.
//! - *Soft-vs-hard recoverability* (UNFORGET succeeds for soft, fails for
//!   hard) needs the admin restore op, which is not on the SDK surface; the
//!   observable FORGET visibility + retention is asserted instead.
//!
//! Split per scenario (as [`super::typed_graph`] is); the request builders and
//! the `poll_recall_present`/`recall_contains` helpers the three scenarios
//! share live in this module.

use std::time::{Duration, Instant};

use brain_db_sdk::wire::types::{
    EdgeKindWire, EncodeRequest, ForgetMode, ForgetRequest, LinkRequest,
};

use super::ScenarioOutcome;
use crate::client::harness::{BrainEvalHarness, HarnessError};
use crate::client::server::ServerHandle;

mod idempotency;
mod slot_version;
#[cfg(test)]
mod tests;
mod tombstone;

use idempotency::idempotency_by_key;
use slot_version::slot_version_stale_id;
use tombstone::tombstone_visibility;

/// The slot-version field occupies bits 32..64 of the 16-byte `MemoryId`
/// (big-endian: `shard(16) | slot(48) | version(32) | reserved(32)`), so
/// adding `1 << 32` increments the version by one and leaves `reserved` 0.
const VERSION_UNIT: u128 = 1u128 << 32;
/// How long to wait for async indexing to surface a freshly-encoded memory.
const BASELINE_WAIT: Duration = Duration::from_secs(8);
/// Poll cadence while waiting for the baseline RECALL hit.
const POLL_INTERVAL: Duration = Duration::from_millis(500);

/// Run the core-invariant ("E5") scenarios against `server`.
pub async fn run_invariant_scenarios(server: &ServerHandle) -> Vec<ScenarioOutcome> {
    vec![
        idempotency_by_key(server).await,
        tombstone_visibility(server).await,
        slot_version_stale_id(server).await,
    ]
}

// ===========================================================================
// Helpers.
// ===========================================================================

/// Build an ACK write for the invariant probes.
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

fn forget_req(memory_id: u128, mode: ForgetMode) -> ForgetRequest {
    ForgetRequest {
        memory_id,
        mode,
        txn_id: None,
        act_as: None,
    }
}

/// A LINK between two memories. Used to probe target resolution, which
/// errors `NotFound` on an absent (stale-version) id.
fn link_req(source: u128, target: u128) -> LinkRequest {
    LinkRequest {
        source,
        target,
        kind: EdgeKindWire::SimilarTo,
        weight: 0.5,
        txn_id: None,
        act_as: None,
    }
}

/// Poll RECALL until `target` surfaces (async indexing) or the deadline.
async fn poll_recall_present(
    h: &BrainEvalHarness,
    cue: &str,
    target: u128,
) -> Result<bool, HarnessError> {
    let deadline = Instant::now() + BASELINE_WAIT;
    loop {
        if recall_contains(h, cue, target).await? {
            return Ok(true);
        }
        if Instant::now() >= deadline {
            return Ok(false);
        }
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

/// Does a single RECALL for `cue` return `target` among its hits?
async fn recall_contains(
    h: &BrainEvalHarness,
    cue: &str,
    target: u128,
) -> Result<bool, HarnessError> {
    let out = h.recall(cue, 20).await?;
    Ok(out.memories.iter().any(|m| m.memory_id == target))
}
