//! A memory's life: written, retrievable, and unreachable once forgotten.

use brain_db_sdk::CallOptions;
use brain_db_sdk::{EncodeBuilder, ForgetBuilder};

use super::support::any_text_contains;
use super::ScenarioOutcome;
use crate::blackbox::marker::hex16;
use crate::client::harness::HarnessError;
use crate::client::server::ServerHandle;

/// A memory is recallable after ENCODE and gone after FORGET.
pub async fn encode_recall_forget(server: &ServerHandle) -> ScenarioOutcome {
    const NAME: &str = "encode_recall_forget";
    match run_forget(server).await {
        Ok(outcome) => outcome,
        Err(e) => ScenarioOutcome::fail(NAME, format!("sdk error: {e}")),
    }
}

async fn run_forget(server: &ServerHandle) -> Result<ScenarioOutcome, HarnessError> {
    const NAME: &str = "encode_recall_forget";
    let h = server.connect().await?;
    let marker = format!("forget-marker-{}", hex16(h.space_id()));
    let text = format!("{marker}: the migration ran at midnight");

    let enc = h
        .client()
        .encode(
            &EncodeBuilder::new(text.as_str()).wait_derived().build(),
            &CallOptions::default(),
        )
        .await?
        .value;

    let before = h.recall(&marker, 10).await?;
    if !any_text_contains(&before.memories, &marker) {
        h.close().await?;
        return Ok(ScenarioOutcome::fail(
            NAME,
            "memory was not recallable immediately after ENCODE",
        ));
    }

    h.client()
        .forget(
            &ForgetBuilder::new(enc.memory_id).hard().build(),
            &CallOptions::default(),
        )
        .await?;

    let after = h.recall(&marker, 10).await?;
    h.close().await?;

    if any_text_contains(&after.memories, &marker) {
        return Ok(ScenarioOutcome::fail(
            NAME,
            "memory still recalled after a hard FORGET",
        ));
    }
    Ok(ScenarioOutcome::pass(
        NAME,
        "recalled before FORGET, gone after",
    ))
}
