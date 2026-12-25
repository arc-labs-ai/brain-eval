//! Transaction visibility: what a txn's own reads see before commit, what
//! everyone sees after it, and whose space a delegated commit lands in.

use brain_db_sdk::wire::types::{
    permissions, ActAs, ExtractionMode, SpaceCreateRequest, TxnBeginRequest, TxnCommitRequest,
};
use brain_db_sdk::CallOptions;
use brain_db_sdk::{derive_space_id, EncodeBuilder, RecallBuilder};

use super::support::{any_text_contains, poll_recall_until};
use super::ScenarioOutcome;
use crate::blackbox::marker::hex16;
use crate::client::harness::{BrainEvalHarness, HarnessError};
use crate::client::server::ServerHandle;

#[cfg(test)]
mod transaction_terminal_request;

/// COMMIT is routed by the transaction ID under the identity fixed by BEGIN.
fn terminal_commit_request(txn_id: [u8; 16]) -> TxnCommitRequest {
    TxnCommitRequest {
        txn_id,
        act_as: None,
    }
}

/// A write buffered in a txn is visible to reads in that txn, and to
/// everyone after commit.
pub async fn txn_read_your_writes(server: &ServerHandle) -> ScenarioOutcome {
    const NAME: &str = "txn_read_your_writes";
    match run_txn(server).await {
        Ok(outcome) => outcome,
        Err(e) => ScenarioOutcome::fail(NAME, format!("sdk error: {e}")),
    }
}

async fn run_txn(server: &ServerHandle) -> Result<ScenarioOutcome, HarnessError> {
    const NAME: &str = "txn_read_your_writes";
    let h = server.connect().await?;
    let marker = format!("txn-marker-{}", hex16(h.space_id()));
    let text = format!("{marker}: provisional note inside a transaction");

    let txn_id = *uuid::Uuid::new_v4().as_bytes();
    h.client()
        .txn_begin(
            &TxnBeginRequest {
                txn_id,
                timeout_seconds: 30,
                act_as: None,
            },
            &CallOptions::default(),
        )
        .await?;

    let mut enc = EncodeBuilder::new(text.as_str()).wait_derived().build();
    enc.txn_id = Some(txn_id);
    h.client().encode(&enc, &CallOptions::default()).await?;

    // Read inside the txn must see the buffered write.
    let mut in_txn = RecallBuilder::new(marker.as_str())
        .max_results(10)
        .include_text(true)
        .build();
    in_txn.txn_id = Some(txn_id);
    let in_txn_hits = h
        .client()
        .recall(&in_txn, &CallOptions::default())
        .await?
        .value
        .memories;

    h.client()
        .txn_commit(&terminal_commit_request(txn_id), &CallOptions::default())
        .await?;

    // After commit, a plain (no-txn) read must see it. The commit is durable
    // but does not block for post-commit derivation, so poll briefly.
    let plain = RecallBuilder::new(marker.as_str())
        .max_results(10)
        .include_text(true)
        .build();
    let after =
        poll_recall_until(h.client(), &plain, |hits| any_text_contains(hits, &marker)).await?;
    h.close().await?;

    if !any_text_contains(&in_txn_hits, &marker) {
        return Ok(ScenarioOutcome::fail(
            NAME,
            "in-txn read did not see the txn's buffered write",
        ));
    }
    if !any_text_contains(&after, &marker) {
        return Ok(ScenarioOutcome::fail(
            NAME,
            "committed write not visible to a plain read",
        ));
    }
    Ok(ScenarioOutcome::pass(
        NAME,
        "buffered write visible in-txn; visible to all after commit",
    ))
}

/// A transaction begun with `act_as` commits its buffered writes under the
/// delegated identity — the shared-pool gateway model at the transaction
/// level. One service-principal connection opens a txn on behalf of a tenant,
/// buffers a write on the same target shard, and commits (TXN_COMMIT carries
/// no `act_as`); the committed memory must be reachable by the tenant's effective
/// identity and invisible to the connection's own identity.
pub async fn delegated_txn(server: &ServerHandle) -> ScenarioOutcome {
    const NAME: &str = "delegated_txn";
    match run_delegated_txn(server).await {
        Ok(outcome) => outcome,
        Err(e) => ScenarioOutcome::fail(NAME, format!("sdk error: {e}")),
    }
}

async fn run_delegated_txn(server: &ServerHandle) -> Result<ScenarioOutcome, HarnessError> {
    const NAME: &str = "delegated_txn";

    // A single trusted service principal: ACT_AS grant + STANDARD_SPACE, with a
    // may_act allowlist naming the delegated tenant namespace. This is the only
    // credential the "gateway" holds. Each run derives a fresh delegated
    // namespace/space so repeats never collide.
    let svc_space = *uuid::Uuid::new_v4().as_bytes();
    let salt = hex16(svc_space);
    let delegated_ns = format!("tenant_txn_{salt}");
    let delegated_space = format!("space-txn-{salt}");
    let contributor = format!(
        "eval:{}",
        uuid::Uuid::from_bytes(derive_space_id(&delegated_ns, &delegated_space))
    );
    let marker = format!("delegated-txn-{salt}");
    let text = format!("{marker}: the pager code is 8080");

    let minter = server.key_minter();
    server.namespace_minter(delegated_ns.as_str()).await?;
    let token = minter
        .mint_with_may_act(
            svc_space,
            &["ACT_AS", "STANDARD_SPACE"],
            std::slice::from_ref(&delegated_ns),
        )
        .await?;
    let h = BrainEvalHarness::connect_with_token(server.endpoint(), svc_space, token).await?;
    let delegated = ActAs {
        namespace: delegated_ns,
        space: delegated_space,
        // The delegated BEGIN requires ENCODE and the delegated visibility check requires RECALL.
        grant: permissions::ENCODE | permissions::RECALL,
        subject: contributor,
    };

    h.client()
        .create_space(
            &SpaceCreateRequest {
                metadata: None,
                extraction: ExtractionMode::Enabled,
                act_as: Some(ActAs {
                    grant: permissions::ENCODE,
                    ..delegated.clone()
                }),
            },
            &CallOptions::default(),
        )
        .await?;

    // BEGIN as the delegated identity; delegation is fixed for the whole txn.
    let txn_id = *uuid::Uuid::new_v4().as_bytes();
    h.client()
        .txn_begin(
            &TxnBeginRequest {
                txn_id,
                timeout_seconds: 60,
                act_as: Some(delegated.clone()),
            },
            &CallOptions::default(),
        )
        .await?;

    // The selector routes ENCODE to the shard where BEGIN opened the transaction.
    // COMMIT carries only the transaction ID.
    let mut enc = EncodeBuilder::new(text.as_str()).wait_derived().build();
    enc.txn_id = Some(txn_id);
    enc.act_as = Some(delegated.clone());
    let mem = h
        .client()
        .encode(&enc, &CallOptions::default())
        .await?
        .value
        .memory_id;
    h.client()
        .txn_commit(&terminal_commit_request(txn_id), &CallOptions::default())
        .await?;

    // The delegated identity must see the committed memory. The commit is
    // durable but does not block for post-commit derivation, so poll briefly.
    let mut delegated_recall = RecallBuilder::new(marker.as_str())
        .max_results(50)
        .include_text(true)
        .build();
    delegated_recall.act_as = Some(delegated);
    let delegated_hits = poll_recall_until(h.client(), &delegated_recall, |hits| {
        hits.iter().any(|m| m.memory_id == mem) || any_text_contains(hits, &marker)
    })
    .await?;

    // The connection's OWN identity (act_as = None) must NOT — proving the
    // write landed in the delegated space, not the committing connection's.
    let own_hits = h.recall(&marker, 50).await?.memories;
    h.close().await?;

    let delegated_sees = delegated_hits.iter().any(|m| m.memory_id == mem)
        || any_text_contains(&delegated_hits, &marker);
    if !delegated_sees {
        return Ok(ScenarioOutcome::fail(
            NAME,
            "delegated identity did not see the txn-committed memory",
        ));
    }
    let own_sees =
        own_hits.iter().any(|m| m.memory_id == mem) || any_text_contains(&own_hits, &marker);
    if own_sees {
        return Ok(ScenarioOutcome::fail(
            NAME,
            "the committing connection's own identity saw the delegated txn write",
        ));
    }
    Ok(ScenarioOutcome::pass(
        NAME,
        "delegated txn write reachable by the tenant, invisible to the connection identity",
    ))
}
