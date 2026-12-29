//! #8 — confidence aggregation / schema-version stamping scaffold.

use brain_db_sdk::wire::types::{
    EvidenceRefWire, StatementCreateRequest, StatementGetRequest, StatementKindWire,
    StatementObjectWire, StatementValueWire,
};
use brain_db_sdk::CallOptions;

use super::super::super::ScenarioOutcome;
use super::super::make_person;
use crate::blackbox::marker::{hex16, unix_nanos_now};
use crate::client::harness::HarnessError;
use crate::client::server::ServerHandle;

pub const T_CONF: &str = "tg_scaffold_confidence_schema";

/// Observe stored confidence + stamped schema_version on a fresh statement.
pub async fn confidence_and_schema_version(server: &ServerHandle) -> ScenarioOutcome {
    match run_conf(server).await {
        Ok(o) => o,
        Err(e) => ScenarioOutcome::fail(T_CONF, format!("sdk error: {e}")),
    }
}

async fn run_conf(server: &ServerHandle) -> Result<ScenarioOutcome, HarnessError> {
    let h = server.connect().await?;
    let suffix = &hex16(h.space_id())[..12];
    let subject = make_person(&h, &format!("Conf Subject {suffix}")).await?;
    let now = unix_nanos_now();

    const SENT: f32 = 0.9;
    let stmt_id = h
        .client()
        .create_statement(
            &StatementCreateRequest {
                session_id: 0,
                kind: StatementKindWire::Preference,
                subject,
                predicate: "brain:behavior_tone".to_string(),
                object: StatementObjectWire::Value(StatementValueWire::Text(format!(
                    "dry {suffix}"
                ))),
                confidence: SENT,
                evidence: EvidenceRefWire::Inline(vec![
                    crate::blackbox::seed_evidence(h.client(), &format!("dry {suffix}")).await?,
                ]),
                extractor_id: 0,
                valid_from_unix_nanos: now,
                valid_to_unix_nanos: 0,
                event_at_unix_nanos: 0,
                schema_version: 0,
                act_as: None,
            },
            &CallOptions::default(),
        )
        .await?
        .value
        .statement_id;

    let got = h
        .client()
        .get_statement(
            &StatementGetRequest {
                statement_id: stmt_id,
                follow_supersession: false,
                act_as: None,
            },
            &CallOptions::default(),
        )
        .await?
        .value;
    let s = got.statement;

    h.close().await?;

    // Safe invariant: confidence is a valid probability.
    if !(0.0..=1.0).contains(&s.confidence) {
        return Ok(ScenarioOutcome::fail(
            T_CONF,
            format!("stored confidence {} is outside [0,1]", s.confidence),
        ));
    }

    Ok(ScenarioOutcome::advisory(
        T_CONF,
        format!(
            "sent confidence={SENT}, stored confidence={:.3}, stamped schema_version={}. \
             FLAGGED: the aggregation formula (multi-extraction) and stale-schema flagging \
             are server-internal — confirm live before gating.",
            s.confidence, s.schema_version
        ),
    ))
}
