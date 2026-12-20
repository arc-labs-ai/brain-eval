//! #7 — schema on/off transition scaffold.

use brain_db_sdk::wire::types::{
    EvidenceRefWire, SchemaScope, SchemaUploadRequest, StatementCreateRequest, StatementKindWire,
    StatementObjectWire, StatementValueWire,
};
use brain_db_sdk::CallOptions;

use super::super::super::ScenarioOutcome;
use super::super::make_person;
use crate::blackbox::marker::{hex16, unix_nanos_now};
use crate::client::harness::HarnessError;
use crate::client::server::ServerHandle;

pub const T_SCHEMA: &str = "tg_scaffold_schema_transition";

/// Undeclared predicate rejected → upload declaring it → accepted.
pub async fn schema_transition(server: &ServerHandle) -> ScenarioOutcome {
    match run_schema_transition(server).await {
        Ok(o) => o,
        Err(e) => ScenarioOutcome::fail(T_SCHEMA, format!("sdk error: {e}")),
    }
}

async fn run_schema_transition(server: &ServerHandle) -> Result<ScenarioOutcome, HarnessError> {
    let space_id = *uuid::Uuid::new_v4().as_bytes();
    let ns = format!("e2t_{}", &hex16(space_id)[..12]);
    let h = server.connect_in_namespace(space_id, ns.clone()).await?;

    let subject = make_person(&h, &format!("Transition Subject {}", &hex16(space_id)[..8])).await?;
    let predicate = format!("{ns}:temperament");
    let now = unix_nanos_now();

    // A namespace with NO uploaded schema is schemaless (open-vocab): the
    // server interns any predicate and accepts the write. The "undeclared →
    // rejected" contract only applies once the namespace HAS an active schema.
    // So first make the namespace strict by declaring some *other* predicate,
    // and only then is an undeclared `temperament` a genuine rejection case.
    let anchor_doc = format!(
        "namespace {ns}\n\
         define predicate anchor {{\n\
         \x20\x20\x20\x20kind: Fact\n\
         \x20\x20\x20\x20object: Value<text>\n\
         }}\n"
    );
    let anchor_up = h
        .client()
        .upload_schema(
            &SchemaUploadRequest {
                scope: SchemaScope::Namespace,
                schema_document: anchor_doc,
                dry_run: false,
                act_as: None,
            },
            &CallOptions::default(),
        )
        .await?
        .value;
    if !anchor_up.validation_errors.is_empty() {
        h.close().await?;
        return Ok(ScenarioOutcome::fail(
            T_SCHEMA,
            format!(
                "initial schema upload reported errors: {:?}",
                anchor_up.validation_errors
            ),
        ));
    }

    let evidence = crate::blackbox::seed_evidence(h.client(), "The subject is calm.").await?;
    let make_req = |value: &str| StatementCreateRequest {
        session_id: 0,
        kind: StatementKindWire::Fact,
        subject,
        predicate: predicate.clone(),
        object: StatementObjectWire::Value(StatementValueWire::Text(value.to_string())),
        confidence: 0.9,
        evidence: EvidenceRefWire::Inline(vec![evidence]),
        extractor_id: 0,
        valid_from_unix_nanos: now,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        act_as: None,
    };

    // Namespace is now strict but `temperament` is undeclared → must be rejected.
    let before = h
        .client()
        .create_statement(&make_req("calm"), &CallOptions::default())
        .await;
    let rejected_detail = match &before {
        Ok(_) => {
            h.close().await?;
            // Safe-invariant violation: an undeclared explicit create in a
            // schema'd namespace succeeded.
            return Ok(ScenarioOutcome::fail(
                T_SCHEMA,
                format!(
                    "explicit STATEMENT_CREATE on undeclared predicate {predicate} in a schema'd \
                     namespace SUCCEEDED — should be rejected"
                ),
            ));
        }
        Err(e) => format!("undeclared create rejected as: {e}"),
    };

    // Declare `temperament` (additive merge → new version), then it's accepted.
    let doc = format!(
        "namespace {ns}\n\
         define predicate temperament {{\n\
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
            T_SCHEMA,
            format!(
                "upload declaring {predicate} reported errors: {:?}",
                up.validation_errors
            ),
        ));
    }

    let after = h
        .client()
        .create_statement(&make_req("calm"), &CallOptions::default())
        .await;
    h.close().await?;
    match after {
        Ok(_) => Ok(ScenarioOutcome::advisory(
            T_SCHEMA,
            format!(
                "transition holds: in a schema'd namespace {rejected_detail}; after declaring the \
                 predicate the same create was accepted. FLAGGED: exact reject-error kind, and the \
                 schemaless (no-schema = open-vocab) nuance (confirm live)."
            ),
        )),
        Err(e) => Ok(ScenarioOutcome::fail(
            T_SCHEMA,
            format!("after declaring {predicate}, the create still failed: {e}"),
        )),
    }
}
