use super::*;
use crate::bench::config::RepeatScope;

fn blocked() -> BenchmarkReport {
    repetition::blocked_test_report()
}

#[test]
fn public_clean_donor_cannot_erase_middle_failure_and_original_is_identical() {
    let clean = BenchmarkReport::from_repetitions(
        (0..3)
            .map(|_| BenchmarkReport::measured_repetition_fixture())
            .collect(),
        0.0,
        RepeatScope::Full,
    )
    .unwrap();
    assert!(clean.meets_publication_bar());
    let blocked = blocked();
    let before = serde_json::to_value(&blocked).unwrap();
    let first_answers = blocked.per_question.as_ptr();
    let refusal = blocked
        .with_task_completeness(clean.meta.task_completeness)
        .expect_err("finalized target");
    assert_eq!(refusal.reason(), AssemblyRefusalReason::FinalizedTarget);
    assert!(
        !format!("{refusal:?} {refusal}").contains("middle failed"),
        "errors must not dump original DTOs"
    );
    assert!(refusal.rejected_task().unwrap().meets_publication_bar);
    let original = refusal.into_original();
    assert_eq!(serde_json::to_value(&original).unwrap(), before);
    assert_eq!(original.per_question.as_ptr(), first_answers);
    assert_eq!(original.meta.repetitions, 3);
    assert!(!original.meta.task_completeness.meets_publication_bar);
    assert!(!original.meets_publication_bar());
    assert!(original
        .comparability
        .verdict
        .contains("run 2: 1 conversation(s) failed ingest: middle failed"));
}

#[test]
fn all_raw_report_updates_reject_finalized_target_without_changes() {
    type Update = fn(BenchmarkReport) -> Result<BenchmarkReport, AssemblyRefusal<BenchmarkReport>>;
    let updates: &[Update] = &[
        |report| report.with_task_completeness(TaskCompleteness::default()),
        |report| report.with_drain(None),
        |report| report.with_extraction(None),
        |report| report.with_write_stage_latency(Vec::new()),
    ];
    for update in updates {
        let original = blocked();
        let before = serde_json::to_value(&original).unwrap();
        let refusal = update(original).expect_err("finalized target");
        assert_eq!(refusal.reason(), AssemblyRefusalReason::FinalizedTarget);
        assert_eq!(serde_json::to_value(refusal.original()).unwrap(), before);
    }
}

#[test]
fn raw_report_cannot_accept_finalized_donor_and_both_inputs_survive() {
    let raw = BenchmarkReport::measured_repetition_fixture();
    let before = serde_json::to_value(&raw).unwrap();
    let refusal = raw
        .with_task_completeness(blocked().meta.task_completeness)
        .expect_err("finalized donor");
    assert_eq!(refusal.reason(), AssemblyRefusalReason::FinalizedInput);
    assert_eq!(serde_json::to_value(refusal.original()).unwrap(), before);
    assert!(refusal
        .rejected_task()
        .unwrap()
        .repetition_evidence()
        .unwrap()
        .refusal()
        .unwrap()
        .contains("middle failed"));
}

#[test]
fn raw_constructor_returns_finalized_metadata_not_an_invalid_report() {
    let metadata = blocked().meta;
    let before = serde_json::to_value(&metadata).unwrap();
    let raw = BenchmarkReport::measured_repetition_fixture();
    let refusal = BenchmarkReport::build(
        metadata,
        raw.metrics,
        raw.competitors,
        raw.per_question,
        raw.arms,
    )
    .expect_err("finalized metadata");
    assert_eq!(refusal.reason(), AssemblyRefusalReason::FinalizedInput);
    let original_metadata: BenchmarkMeta = refusal.into_original();
    assert_eq!(serde_json::to_value(&original_metadata).unwrap(), before);
    assert!(original_metadata
        .task_completeness
        .repetition_evidence()
        .unwrap()
        .refusal()
        .unwrap()
        .contains("middle failed"));
}
