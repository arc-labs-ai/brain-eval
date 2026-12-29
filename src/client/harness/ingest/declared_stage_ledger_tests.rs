use brain_db_sdk::wire::types::StageKind;

use crate::client::harness::StageOutcome;

use super::IngestOutcome;
use crate::client::harness::{MemoryStageCompletion, MemoryWriteLifecycle};

fn lifecycle(lsn: u64, declared: &[StageKind], observed: &[StageKind]) -> MemoryWriteLifecycle {
    MemoryWriteLifecycle {
        memory_id: u128::from(lsn),
        lsn,
        text_sha256: String::new(),
        issued_at_unix_nanos: 0,
        returned_at_unix_nanos: 0,
        pending_stages: declared.to_vec(),
        total_latency_us: None,
        stages: Vec::new(),
        journal: if declared == observed {
            vec![super::super::ObservedLifecycleEvent {
                event: brain_db_sdk::wire::types::LifecycleEvent {
                    cursor: brain_db_sdk::wire::types::SubscriptionCursor {
                        generation: [0; 16],
                        position: 1,
                    },
                    memory_id: None,
                    write_lsn: lsn,
                    member: 0,
                    attempt: 0,
                    state: brain_db_sdk::wire::types::LifecycleState::Settled,
                },
                observed_at_unix_nanos: 2,
            }]
        } else {
            Vec::new()
        },
        observed_completions: observed
            .iter()
            .map(|stage_kind| MemoryStageCompletion {
                stage_kind: *stage_kind,
                outcome: StageOutcome::Ok,
                observed_at_unix_nanos: 1,
            })
            .collect(),
    }
}

fn outcome(
    lifecycles: Vec<MemoryWriteLifecycle>,
    subscribed: bool,
    incomplete: bool,
) -> IngestOutcome {
    IngestOutcome {
        stored_ids: Vec::new(),
        attempted: u64::try_from(lifecycles.len()).unwrap_or(u64::MAX),
        deduplicated: 0,
        overloaded_retries: 0,
        latency_ms: 0,
        memory_lifecycles: lifecycles,
        acknowledged: Vec::new(),
        completion_incomplete: incomplete,
        stage_events_subscribed: subscribed,
        stall: None,
    }
}

#[test]
fn every_declared_stage_reported_proves_completion() {
    let out = outcome(
        vec![
            lifecycle(1, &[StageKind::Extractor], &[StageKind::Extractor]),
            lifecycle(
                2,
                &[StageKind::Extractor, StageKind::AutoEdge],
                &[StageKind::Extractor, StageKind::AutoEdge],
            ),
        ],
        true,
        false,
    );
    let ledger = out.declared_stage_ledger();
    assert_eq!(ledger.writes, 2);
    assert_eq!(ledger.declared, 3);
    assert_eq!(ledger.unreported, 0);
    assert!(ledger.proves_completion());
    assert!(!ledger.has_unreported());
}

#[test]
fn a_declared_stage_that_never_reported_refuses_completion() {
    let out = outcome(
        vec![lifecycle(
            1,
            &[StageKind::Extractor, StageKind::AutoEdge],
            &[StageKind::Extractor],
        )],
        true,
        true,
    );
    let ledger = out.declared_stage_ledger();
    assert_eq!(ledger.unreported, 1);
    assert!(!ledger.proves_completion());
    assert!(ledger.has_unreported());
}

#[test]
fn an_unsubscribed_ingest_retains_declared_pending_work() {
    let out = outcome(
        vec![lifecycle(1, &[StageKind::Extractor], &[])],
        false,
        true,
    );
    assert!(out.completion_incomplete);
    assert!(out.memory_lifecycles[0].has_unobserved_pending_stage());
    assert_eq!(out.declared_stage_ledger().unreported, 1);
    assert!(out.declared_stage_ledger().has_unreported());
}
