//! #5 — idempotency by key.

use brain_db_sdk::wire::types::{EncodeRequest, ErrorCategoryWire};
use brain_db_sdk::BrainError;
use brain_db_sdk::CallOptions;

use super::super::ScenarioOutcome;
use super::encode_req;
use crate::blackbox::marker::short_hex;
use crate::client::harness::HarnessError;
use crate::client::server::ServerHandle;

pub const IDEMPOTENCY: &str = "inv_idempotency_by_key";

pub async fn idempotency_by_key(server: &ServerHandle) -> ScenarioOutcome {
    match run_idempotency(server).await {
        Ok(o) => o,
        Err(e) => ScenarioOutcome::fail(IDEMPOTENCY, format!("sdk error: {e}")),
    }
}

async fn run_idempotency(server: &ServerHandle) -> Result<ScenarioOutcome, HarnessError> {
    let h = server.connect().await?;
    let suffix = short_hex(h.space_id());
    let options = CallOptions::for_retry();
    let text = format!("Idempotent memory {suffix} alpha");

    // Disable content deduplication so only the idempotency key can replay a write.
    let request = EncodeRequest {
        allow_duplicates: true,
        ..encode_req(&text)
    };
    let m1 = h.client().encode(&request, &options).await?.value.memory_id;
    let m2 = h.client().encode(&request, &options).await?.value.memory_id;
    if m1 != m2 {
        h.close().await?;
        return Ok(ScenarioOutcome::fail(
            IDEMPOTENCY,
            format!("replay of idempotency_key returned a different MemoryId ({m1:#x} vs {m2:#x})"),
        ));
    }

    // Same idempotency_key + different params → Conflict.
    let other = format!("Idempotent memory {suffix} BETA-different-params");
    let changed = EncodeRequest {
        text: other,
        ..request
    };
    let conflict = h.client().encode(&changed, &options).await;
    h.close().await?;

    match conflict {
        Err(BrainError::Server {
            category: ErrorCategoryWire::Conflict,
            ..
        }) => Ok(ScenarioOutcome::pass(
            IDEMPOTENCY,
            format!(
                "invariant #5: same idempotency_key + same params replayed MemoryId {m1:#x}; \
                 same idempotency_key + different params rejected Conflict"
            ),
        )),
        Err(BrainError::Server { category, .. }) => Ok(ScenarioOutcome::fail(
            IDEMPOTENCY,
            format!(
                "idempotency_key reuse with different params returned {category:?}, expected Conflict"
            ),
        )),
        Err(e) => Ok(ScenarioOutcome::fail(
            IDEMPOTENCY,
            format!("idempotency_key reuse with different params errored (not a Conflict): {e}"),
        )),
        Ok(resp) => Ok(ScenarioOutcome::fail(
            IDEMPOTENCY,
            format!(
                "idempotency_key reuse with different params was ACCEPTED (MemoryId {:#x}); \
                 expected Conflict",
                resp.value.memory_id
            ),
        )),
    }
}
