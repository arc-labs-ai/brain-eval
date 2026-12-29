//! The tenant wall: a space's memories must not be reachable from another
//! space, through RECALL or through a graph-walk seed.

use brain_db_sdk::wire::types::{
    ObservationInput, PlanBudget, PlanRequest, PlanState, ReasonRequest,
};
use brain_db_sdk::CallOptions;
use brain_db_sdk::EncodeBuilder;

use super::support::any_text_contains;
use super::ScenarioOutcome;
use crate::blackbox::marker::hex16;
use crate::client::harness::HarnessError;
use crate::client::server::ServerHandle;

/// One space's memories must not surface in another space's recall.
pub async fn multi_space_isolation(server: &ServerHandle) -> ScenarioOutcome {
    const NAME: &str = "multi_space_isolation";
    match run_isolation(server).await {
        Ok(outcome) => outcome,
        Err(e) => ScenarioOutcome::fail(NAME, format!("sdk error: {e}")),
    }
}

async fn run_isolation(server: &ServerHandle) -> Result<ScenarioOutcome, HarnessError> {
    const NAME: &str = "multi_space_isolation";
    let space_a = server.connect().await?;
    let space_b = server.connect().await?;

    // A unique marker keyed by space A's id so repeated runs don't collide.
    let marker = format!("isolation-marker-{}", hex16(space_a.space_id()));
    let secret = format!("{marker}: the vault code is alpha-tango-niner");
    space_a
        .client()
        .encode(
            &EncodeBuilder::new(secret.as_str()).wait_derived().build(),
            &CallOptions::default(),
        )
        .await?;

    let b_hits = space_b.recall(&marker, 10).await?;
    let a_hits = space_a.recall(&marker, 10).await?;

    space_a.close().await?;
    space_b.close().await?;

    if any_text_contains(&b_hits.memories, &marker) {
        return Ok(ScenarioOutcome::fail(
            NAME,
            "space B recalled space A's memory — isolation breach",
        ));
    }
    if !any_text_contains(&a_hits.memories, &marker) {
        return Ok(ScenarioOutcome::fail(
            NAME,
            "space A could not recall its own just-written memory",
        ));
    }
    Ok(ScenarioOutcome::pass(
        NAME,
        "A sees its memory; B (different space) does not",
    ))
}

/// The graph-walk read verbs (PLAN / REASON) must honour the tenant wall too,
/// not just RECALL.
///
/// PLAN and REASON accept a `ByMemoryId` seed. If seed resolution skips the
/// scope check, a caller in space B can name space A's memory id and have the
/// walk hydrate and surface A's text — a cross-tenant read that never touches
/// RECALL. Space B seeds both verbs on A's just-written memory id and asserts
/// that no returned step / inference carries A's marker text or its id. This
/// is a hard isolation invariant (a leak is a real breach), so it fails the
/// suite rather than being advisory.
pub async fn plan_reason_isolation(server: &ServerHandle) -> ScenarioOutcome {
    const NAME: &str = "plan_reason_isolation";
    match run_plan_reason_isolation(server).await {
        Ok(outcome) => outcome,
        Err(e) => ScenarioOutcome::fail(NAME, format!("sdk error: {e}")),
    }
}

async fn run_plan_reason_isolation(server: &ServerHandle) -> Result<ScenarioOutcome, HarnessError> {
    const NAME: &str = "plan_reason_isolation";
    let space_a = server.connect().await?;
    let space_b = server.connect().await?;

    // A unique marker keyed by space A's id so repeated runs don't collide.
    let marker = format!("planreason-isolation-{}", hex16(space_a.space_id()));
    let secret = format!("{marker}: the launch key rotates every friday");
    let victim = space_a
        .client()
        .encode(
            &EncodeBuilder::new(secret.as_str()).wait_derived().build(),
            &CallOptions::default(),
        )
        .await?
        .value
        .memory_id;

    // Sanity: A really can reach its own memory (the marker landed + derived).
    let a_hits = space_a.recall(&marker, 10).await?;
    if !any_text_contains(&a_hits.memories, &marker) {
        space_a.close().await?;
        space_b.close().await?;
        return Ok(ScenarioOutcome::fail(
            NAME,
            "space A could not recall its own just-written memory (setup failed)",
        ));
    }

    // --- PLAN from space B, seeded on space A's memory id ---------------
    let plan_steps = space_b
        .client()
        .plan(
            &PlanRequest {
                start: PlanState::ByMemoryId(victim),
                goal: PlanState::ByMemoryId(victim),
                budget: PlanBudget {
                    max_steps: 8,
                    max_wall_time_ms: 5_000,
                    max_branches_explored: 64,
                },
                strategy_hint: None,
                session_filter: None,
                txn_id: None,
                trace: false,
                act_as: None,
            },
            &CallOptions::default(),
        )
        .await?
        .value;
    if let Some(step) = plan_steps
        .iter()
        .find(|s| s.memory_id == victim || s.text.contains(&marker))
    {
        space_a.close().await?;
        space_b.close().await?;
        return Ok(ScenarioOutcome::fail(
            NAME,
            format!(
                "PLAN from space B surfaced space A's memory (step {}, id_match={}) — cross-tenant seed leak",
                step.step_index,
                step.memory_id == victim
            ),
        ));
    }

    // --- REASON from space B, seeded on space A's memory id -------------
    let inferences = space_b
        .client()
        .reason(
            &ReasonRequest {
                observation: ObservationInput::ByMemoryId(victim),
                depth: 2,
                confidence_threshold: 0.0,
                session_filter: None,
                max_inferences: 8,
                budget_wall_time_ms: 5_000,
                txn_id: None,
                trace: false,
                act_as: None,
            },
            &CallOptions::default(),
        )
        .await?
        .value;
    if let Some(inf) = inferences.iter().find(|inf| {
        inf.claim.contains(&marker)
            || inf.supporting_memories.contains(&victim)
            || inf.contradicting_memories.contains(&victim)
    }) {
        space_a.close().await?;
        space_b.close().await?;
        return Ok(ScenarioOutcome::fail(
            NAME,
            format!(
                "REASON from space B surfaced space A's memory (inference {}) — cross-tenant seed leak",
                inf.step_index
            ),
        ));
    }

    space_a.close().await?;
    space_b.close().await?;
    Ok(ScenarioOutcome::pass(
        NAME,
        "neither PLAN nor REASON in space B could reach space A's memory via a ByMemoryId seed",
    ))
}
