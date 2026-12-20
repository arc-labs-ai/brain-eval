//! #4 — slot version on MemoryId.

use brain_db_sdk::wire::types::ErrorCategoryWire;
use brain_db_sdk::BrainError;
use brain_db_sdk::CallOptions;

use super::super::ScenarioOutcome;
use super::{encode_req, link_req, VERSION_UNIT};
use crate::blackbox::marker::short_hex;
use crate::client::harness::HarnessError;
use crate::client::server::ServerHandle;

pub const SLOT_VERSION: &str = "inv_slot_version_stale_id";

pub async fn slot_version_stale_id(server: &ServerHandle) -> ScenarioOutcome {
    match run_slot_version(server).await {
        Ok(o) => o,
        Err(e) => ScenarioOutcome::fail(SLOT_VERSION, format!("sdk error: {e}")),
    }
}

async fn run_slot_version(server: &ServerHandle) -> Result<ScenarioOutcome, HarnessError> {
    let h = server.connect().await?;
    let suffix = short_hex(h.space_id());

    // A real source and a real target; LINK resolves both by full MemoryId
    // key. The metadata table is keyed by the whole 16-byte id (version
    // included), so a version-bumped target is simply an absent key.
    let source = h
        .client()
        .encode(
            &encode_req(&format!("Slot version source {suffix}")),
            &CallOptions::default(),
        )
        .await?
        .value
        .memory_id;
    let target = h
        .client()
        .encode(
            &encode_req(&format!("Slot version target {suffix}")),
            &CallOptions::default(),
        )
        .await?
        .value
        .memory_id;

    // Same shard + slot as `target`, version bumped by one → a reference no
    // slot ever served. The lookup must reject it (NotFound), not resolve to
    // the live row at that slot.
    let stale = target.wrapping_add(VERSION_UNIT);
    if stale == target {
        h.close().await?;
        return Ok(ScenarioOutcome::fail(
            SLOT_VERSION,
            "version bump did not change the MemoryId",
        ));
    }

    // Probe via LINK, whose target resolution errors NotFound on an absent
    // id. (FORGET is the wrong probe: a missing target is a deliberate
    // wire-level no-op there — `was_already_forgotten=true`, not NotFound.)
    let stale_res = h
        .client()
        .link(&link_req(source, stale), &CallOptions::default())
        .await;
    // Sanity: the real target id links fine — proves `source` is valid and
    // only the bumped version is what made `stale` resolve to nothing.
    let real_res = h
        .client()
        .link(&link_req(source, target), &CallOptions::default())
        .await;
    h.close().await?;

    match stale_res {
        Err(BrainError::Server {
            category: ErrorCategoryWire::NotFound,
            ..
        }) => {}
        Ok(_) => {
            return Ok(ScenarioOutcome::fail(
                SLOT_VERSION,
                format!("stale-version target {stale:#x} was ACCEPTED — no slot-version check"),
            ));
        }
        Err(BrainError::Server { category, .. }) => {
            return Ok(ScenarioOutcome::fail(
                SLOT_VERSION,
                format!("stale-version target returned {category:?}, expected NotFound"),
            ));
        }
        Err(e) => {
            return Ok(ScenarioOutcome::fail(
                SLOT_VERSION,
                format!("stale-version target errored (not NotFound): {e}"),
            ));
        }
    }

    match real_res {
        Ok(_) => Ok(ScenarioOutcome::pass(
            SLOT_VERSION,
            format!(
                "invariant #4: LINK to stale-version target {stale:#x} → NotFound while the \
                 base id {target:#x} links — the slot version discriminates"
            ),
        )),
        Err(e) => Ok(ScenarioOutcome::fail(
            SLOT_VERSION,
            format!("base target MemoryId {target:#x} unexpectedly failed LINK: {e}"),
        )),
    }
}
