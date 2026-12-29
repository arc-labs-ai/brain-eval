//! #11 — fuzzy / embedding resolution tiers scaffold.

use brain_db_sdk::wire::types::EntityResolveRequest;
use brain_db_sdk::CallOptions;

use super::super::super::ScenarioOutcome;
use super::super::{make_person, PERSON_TYPE_ID};
use crate::blackbox::marker::hex16;
use crate::client::harness::HarnessError;
use crate::client::server::ServerHandle;

pub const T_FUZZY: &str = "tg_scaffold_resolution_fuzzy";

/// Resolve a near-miss (typo) name and observe the tier/outcome.
pub async fn resolution_fuzzy_tiers(server: &ServerHandle) -> ScenarioOutcome {
    match run_fuzzy(server).await {
        Ok(o) => o,
        Err(e) => ScenarioOutcome::fail(T_FUZZY, format!("sdk error: {e}")),
    }
}

async fn run_fuzzy(server: &ServerHandle) -> Result<ScenarioOutcome, HarnessError> {
    let h = server.connect().await?;
    let suffix = &hex16(h.space_id())[..12];

    let canonical = format!("Ada Lovelace {suffix}");
    let _ = make_person(&h, &canonical).await?;

    // A single-character typo — the case fuzzy/embedding tiers exist for.
    let typo = format!("Ada Lovelce {suffix}");
    let res = h
        .client()
        .resolve_entity(
            &EntityResolveRequest {
                candidate_name: typo.clone(),
                resolution_context: String::new(),
                entity_type_hint: PERSON_TYPE_ID,
                allow_create: false,
                act_as: None,
            },
            &CallOptions::default(),
        )
        .await?
        .value; // safe invariant: the call returns a well-formed response

    h.close().await?;

    Ok(ScenarioOutcome::advisory(
        T_FUZZY,
        format!(
            "resolve of typo {typo:?} returned outcome={:?} tier={} confidence={:.3}. \
             FLAGGED: whether a typo resolves via tier 2/3 to the canonical entity is \
             threshold-dependent (confirm live; not gated).",
            res.outcome, res.tier, res.confidence
        ),
    ))
}
