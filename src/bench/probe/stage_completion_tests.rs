//! How a write's completion stream is read for one stage.

use brain_db_sdk::wire::types::StageKind;

use crate::client::harness::StageOutcome;

use super::write::stage_completion;
use crate::client::harness::{MemoryStageCompletion, MemoryWriteLifecycle};

fn write(declared: &[StageKind], observed: &[(StageKind, StageOutcome)]) -> MemoryWriteLifecycle {
    MemoryWriteLifecycle {
        memory_id: 0xa1,
        lsn: 1,
        text_sha256: String::new(),
        issued_at_unix_nanos: 0,
        returned_at_unix_nanos: 0,
        pending_stages: declared.to_vec(),
        total_latency_us: None,
        stages: Vec::new(),
        journal: Vec::new(),
        observed_completions: observed
            .iter()
            .map(|(stage_kind, outcome)| MemoryStageCompletion {
                stage_kind: *stage_kind,
                outcome: *outcome,
                observed_at_unix_nanos: 1,
            })
            .collect(),
    }
}

#[test]
fn a_stage_that_reported_ok_passes() {
    let life = write(
        &[StageKind::Extractor],
        &[(StageKind::Extractor, StageOutcome::Ok)],
    );
    let (got, ok) = stage_completion(&life, StageKind::Extractor);
    assert!(ok, "{got}");
    assert!(got.contains("Ok"), "{got}");
}

/// An undeclared extraction stage fails the probe.
#[test]
fn a_stage_the_write_never_declared_fails_and_names_the_credential() {
    let life = write(
        &[StageKind::AutoEdge],
        &[(StageKind::AutoEdge, StageOutcome::Ok)],
    );
    let (got, ok) = stage_completion(&life, StageKind::Extractor);
    assert!(!ok, "an undeclared extractor passed: {got}");
    assert!(got.contains("declared no"), "{got}");
    assert!(got.contains("LLM credential"), "{got}");
}

/// A stall and a failure are different diagnoses and must read
/// differently.
#[test]
fn a_declared_stage_with_no_completion_is_distinct_from_one_that_failed() {
    let stalled = write(&[StageKind::Extractor], &[]);
    let (got, ok) = stage_completion(&stalled, StageKind::Extractor);
    assert!(!ok, "{got}");
    assert!(got.contains("no completion arrived"), "{got}");

    let failed = write(
        &[StageKind::Extractor],
        &[(StageKind::Extractor, StageOutcome::Failed)],
    );
    let (got, ok) = stage_completion(&failed, StageKind::Extractor);
    assert!(!ok, "{got}");
    assert!(got.contains("Failed"), "{got}");
}

/// `Empty` is the server saying the stage ran and produced nothing. It
/// fails the probe when the extractor proposed nothing.
#[test]
fn an_empty_outcome_is_not_a_pass() {
    let life = write(
        &[StageKind::Extractor],
        &[(StageKind::Extractor, StageOutcome::Empty)],
    );
    let (got, ok) = stage_completion(&life, StageKind::Extractor);
    assert!(!ok, "an Empty outcome passed: {got}");
    assert!(got.contains("Empty"), "{got}");
}
