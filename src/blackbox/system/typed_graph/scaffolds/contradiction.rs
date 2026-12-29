//! #10 — contradiction storage scaffold (detection observed).

use brain_db_sdk::wire::types::{
    EvidenceRefWire, SchemaScope, SchemaUploadRequest, StatementCreateRequest, StatementKindWire,
    StatementListRequest, StatementObjectWire, StatementValueWire,
};
use brain_db_sdk::CallOptions;

use super::super::super::ScenarioOutcome;
use super::super::make_person;
use crate::blackbox::marker::{hex16, unix_nanos_now};
use crate::client::harness::HarnessError;
use crate::client::server::ServerHandle;

pub const T_CONTRA: &str = "tg_scaffold_contradiction";

/// Two opposing Facts both persist; contradiction detection is observed.
pub async fn statement_contradiction(server: &ServerHandle) -> ScenarioOutcome {
    match run_contradiction(server).await {
        Ok(o) => o,
        Err(e) => ScenarioOutcome::fail(T_CONTRA, format!("sdk error: {e}")),
    }
}

async fn run_contradiction(server: &ServerHandle) -> Result<ScenarioOutcome, HarnessError> {
    let space_id = *uuid::Uuid::new_v4().as_bytes();
    let ns = format!("e2c_{}", &hex16(space_id)[..12]);
    let h = server.connect_in_namespace(space_id, ns.clone()).await?;

    // A non-stateful Fact predicate: two values coexist (no auto-supersession),
    // so a contradiction is two live rows, not a chain.
    let doc = format!(
        "namespace {ns}\n\
         define predicate located_in {{\n\
         \x20\x20\x20\x20kind: Fact\n\
         \x20\x20\x20\x20object: Value<text>\n\
         }}\n"
    );
    let up = h
        .client()
        .upload_schema(
            &SchemaUploadRequest {
                scope: SchemaScope::Namespace,
                schema_document: doc,
                dry_run: false,
                act_as: None,
            },
            &CallOptions::default(),
        )
        .await?
        .value;
    if !up.validation_errors.is_empty() {
        h.close().await?;
        return Ok(ScenarioOutcome::fail(
            T_CONTRA,
            format!("schema upload errors: {:?}", up.validation_errors),
        ));
    }

    let subject = make_person(&h, &format!("Contra Subject {}", &hex16(space_id)[..8])).await?;
    let predicate = format!("{ns}:located_in");
    let now = unix_nanos_now();
    let evidence =
        crate::blackbox::seed_evidence(h.client(), "The subject is located in Paris or Tokyo.")
            .await?;
    let mk = |value: &str, ts: u64| StatementCreateRequest {
        session_id: 0,
        kind: StatementKindWire::Fact,
        subject,
        predicate: predicate.clone(),
        object: StatementObjectWire::Value(StatementValueWire::Text(value.to_string())),
        confidence: 0.9,
        evidence: EvidenceRefWire::Inline(vec![evidence]),
        extractor_id: 0,
        valid_from_unix_nanos: ts,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        act_as: None,
    };

    let a = h
        .client()
        .create_statement(&mk("Paris", now), &CallOptions::default())
        .await?
        .value
        .statement_id;
    let b = h
        .client()
        .create_statement(&mk("Tokyo", now + 1), &CallOptions::default())
        .await?
        .value
        .statement_id;

    // Safe invariant: both contradictory facts are stored losslessly.
    let listed = h
        .client()
        .list_statements(
            &StatementListRequest {
                subject,
                predicate: predicate.clone(),
                kind: 0,
                min_confidence: 0.0,
                time_range_start_unix_nanos: 0,
                time_range_end_unix_nanos: 0,
                only_current: false,
                include_tombstoned: true,
                limit: 1000,
                cursor: Vec::new(),
                act_as: None,
            },
            &CallOptions::default(),
        )
        .await?
        .value;
    let has_a = listed.iter().any(|s| s.statement_id == a);
    let has_b = listed.iter().any(|s| s.statement_id == b);
    // Observe whether either was auto-superseded (a possible detection signal).
    let any_superseded = listed
        .iter()
        .filter(|s| s.statement_id == a || s.statement_id == b)
        .any(|s| s.superseded_by != [0u8; 16]);

    h.close().await?;

    if !has_a || !has_b {
        return Ok(ScenarioOutcome::fail(
            T_CONTRA,
            format!("lossless-storage invariant broken: a_present={has_a}, b_present={has_b}"),
        ));
    }

    Ok(ScenarioOutcome::advisory(
        T_CONTRA,
        format!(
            "both opposing Facts stored ({} rows). OBSERVED: any_superseded={any_superseded}. \
             FLAGGED: whether the server surfaces contradiction as a flag/edge vs leaving both \
             live (confirm live).",
            listed.len()
        ),
    ))
}
