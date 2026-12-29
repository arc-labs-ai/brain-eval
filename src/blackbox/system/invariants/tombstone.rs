//! #6 — tombstone before reclamation.

use brain_db_sdk::wire::types::ForgetMode;
use brain_db_sdk::CallOptions;

use super::super::ScenarioOutcome;
use super::{encode_req, forget_req, poll_recall_present, recall_contains};
use crate::blackbox::marker::short_hex;
use crate::client::harness::HarnessError;
use crate::client::server::ServerHandle;

pub const TOMBSTONE: &str = "inv_tombstone_visibility";

pub async fn tombstone_visibility(server: &ServerHandle) -> ScenarioOutcome {
    match run_tombstone(server).await {
        Ok(o) => o,
        Err(e) => ScenarioOutcome::fail(TOMBSTONE, format!("sdk error: {e}")),
    }
}

async fn run_tombstone(server: &ServerHandle) -> Result<ScenarioOutcome, HarnessError> {
    let h = server.connect().await?;
    let suffix = short_hex(h.space_id());

    // --- soft FORGET --------------------------------------------------
    let soft_token = format!("Zoltraxian{suffix}");
    let soft_text = format!("The {soft_token} ledger records tide-gate maintenance windows.");
    let soft_id = h
        .client()
        .encode(&encode_req(&soft_text), &CallOptions::default())
        .await?
        .value
        .memory_id;

    if !poll_recall_present(&h, &soft_token, soft_id).await? {
        h.close().await?;
        return Ok(ScenarioOutcome::fail(
            TOMBSTONE,
            "soft-case memory never surfaced in RECALL (baseline) — cannot test exclusion",
        ));
    }

    let f1 = h
        .client()
        .forget(
            &forget_req(soft_id, ForgetMode::Soft),
            &CallOptions::default(),
        )
        .await?
        .value;
    if f1.was_already_forgotten {
        h.close().await?;
        return Ok(ScenarioOutcome::fail(
            TOMBSTONE,
            "first soft FORGET reported was_already_forgotten=true",
        ));
    }

    if recall_contains(&h, &soft_token, soft_id).await? {
        h.close().await?;
        return Ok(ScenarioOutcome::fail(
            TOMBSTONE,
            "soft-forgotten memory still surfaced in RECALL",
        ));
    }

    // The record is retained during the grace window: a re-FORGET still
    // resolves it and reports it as already forgotten (not NotFound, not
    // reclaimed).
    let f2 = h
        .client()
        .forget(
            &forget_req(soft_id, ForgetMode::Soft),
            &CallOptions::default(),
        )
        .await?
        .value;
    if !f2.was_already_forgotten {
        h.close().await?;
        return Ok(ScenarioOutcome::fail(
            TOMBSTONE,
            "re-FORGET of a soft-tombstoned memory did not report was_already_forgotten \
             (record not retained during grace)",
        ));
    }

    // --- hard FORGET --------------------------------------------------
    let hard_token = format!("Brontaxis{suffix}");
    let hard_text = format!("The {hard_token} manifest lists deep-vault rotation keys.");
    let hard_id = h
        .client()
        .encode(&encode_req(&hard_text), &CallOptions::default())
        .await?
        .value
        .memory_id;

    if !poll_recall_present(&h, &hard_token, hard_id).await? {
        h.close().await?;
        return Ok(ScenarioOutcome::fail(
            TOMBSTONE,
            "hard-case memory never surfaced in RECALL (baseline) — cannot test exclusion",
        ));
    }

    h.client()
        .forget(
            &forget_req(hard_id, ForgetMode::Hard),
            &CallOptions::default(),
        )
        .await?;

    if recall_contains(&h, &hard_token, hard_id).await? {
        h.close().await?;
        return Ok(ScenarioOutcome::fail(
            TOMBSTONE,
            "hard-forgotten memory still surfaced in RECALL",
        ));
    }

    h.close().await?;
    Ok(ScenarioOutcome::pass(
        TOMBSTONE,
        "invariant #6: soft FORGET tombstones + excludes from RECALL with the record retained \
         during grace (re-FORGET → was_already_forgotten); hard FORGET excludes from RECALL",
    ))
}
