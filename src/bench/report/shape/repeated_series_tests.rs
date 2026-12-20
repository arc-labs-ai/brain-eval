use super::*;
use crate::bench::config::RepeatScope;
use crate::bench::report::run_report::DrainBarrierStats;
use crate::client::drain::DrainVerdict;

fn clean() -> BenchmarkReport {
    BenchmarkReport::measured_repetition_fixture()
}
fn finalized(reports: Vec<BenchmarkReport>) -> BenchmarkReport {
    BenchmarkReport::from_repetitions(reports, 0.0, RepeatScope::Full).expect("compatible raw runs")
}
fn ingest_failure() -> BenchmarkReport {
    clean()
        .with_task_completeness(TaskCompleteness::from_observations(
            &[],
            &[],
            IngestObservations::new(1, Some("fixture ingest refused".to_owned())),
            DerivationObservations::default(),
        ))
        .expect("raw fixture assembly")
}

#[test]
fn all_clean_series_uses_observed_count_and_first_owned_estimate() {
    let first = clean();
    let first_start = first.meta.run_started_unix_nanos;
    let first_results = first.per_question.as_ptr();
    let first_accuracy = first.metrics.accuracy;
    let report = finalized(vec![first, clean(), clean()]);
    assert!(report.meets_publication_bar());
    assert!(report.meta.task_completeness.meets_publication_bar);
    assert!(report.is_cross_comparable());
    assert_eq!(report.meta.repetitions, 3);
    assert_eq!(report.comparability.repetitions, 3);
    assert_eq!(report.stability.as_ref().unwrap().repetition_count(), 3);
    assert_eq!(report.meta.run_started_unix_nanos, first_start);
    assert_eq!(report.metrics.accuracy, first_accuracy);
    assert_eq!(
        report.per_question.as_ptr(),
        first_results,
        "first answers are moved, not cloned"
    );
    assert!(!report.comparability.verdict.contains("unrepeated"));
}

#[test]
fn ingest_failure_middle_final_and_reversed_always_refuse_with_index_and_cause() {
    for failed_index in 0..3 {
        let inputs = (0..3)
            .map(|i| {
                if i == failed_index {
                    ingest_failure()
                } else {
                    clean()
                }
            })
            .collect();
        let report = finalized(inputs);
        assert!(!report.meets_publication_bar());
        assert!(!report.meta.task_completeness.meets_publication_bar);
        let evidence = report.meta.task_completeness.repetition_evidence().unwrap();
        assert!(evidence.blockers().iter().any(|blocker| blocker.run_index() == failed_index + 1
                && matches!(blocker.reason(), RepetitionBlockReason::FailedIngest {cause: Some(cause), ..} if cause == "fixture ingest refused")));
        let value = serde_json::to_value(&report).unwrap();
        assert_eq!(
            value["meta"]["task_completeness"]["meets_publication_bar"],
            false
        );
        assert!(report
            .comparability
            .verdict
            .contains(&format!("run {}:", failed_index + 1)));
        assert!(report
            .comparability
            .verdict
            .contains("fixture ingest refused"));
        assert_eq!(
            report.meta.task_completeness.ingest_failed_conversations,
            usize::from(failed_index == 0)
        );
        assert!(
            value["meta"]["task_completeness"]["repetition_evidence"]["blockers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v["run_index"] == failed_index + 1
                    && v["reason"]["cause"] == "fixture ingest refused")
        );
    }
}

#[test]
fn later_derivation_and_all_unsettled_drain_reasons_refuse() {
    for derivation in [
        DerivationObservations::new(1, 0, 0).expect("representable derivation counts"),
        DerivationObservations::new(0, 0, 1).expect("representable derivation counts"),
    ] {
        let failed = clean()
            .with_task_completeness(TaskCompleteness::from_observations(
                &[],
                &[],
                IngestObservations::default(),
                derivation,
            ))
            .expect("raw fixture assembly");
        let report = finalized(vec![clean(), clean(), failed]);
        assert!(!report.meta.task_completeness.meets_publication_bar);
        assert!(report
            .comparability
            .verdict
            .contains("run 3: incomplete extraction"));
    }
    for verdict in [
        Some(DrainVerdict::QueuesNotEmpty),
        Some(DrainVerdict::NeverScraped),
        None,
    ] {
        let failed = clean()
            .with_drain(Some(DrainBarrierStats {
                flushed: false,
                verdict,
                ..DrainBarrierStats::default()
            }))
            .expect("raw fixture assembly");
        let report = finalized(vec![clean(), failed, clean()]);
        assert!(!report.meets_publication_bar());
        assert!(!report.meta.task_completeness.meets_publication_bar);
        assert!(report
            .comparability
            .verdict
            .contains("run 2: write path not settled"));
        assert!(report
            .comparability
            .verdict
            .contains(verdict.map_or("verdict not recorded", DrainVerdict::as_str)));
    }
}

#[test]
fn pure_live_timeout_is_not_counted_twice_as_incomplete() {
    let raw = clean();
    let expected = raw
        .per_question
        .iter()
        .map(|result| result.question_id.clone())
        .collect::<Vec<_>>();
    let completeness = TaskCompleteness::from_observations(
        &expected,
        &raw.per_question,
        IngestObservations::default(),
        DerivationObservations::new(0, 1, 0).expect("representable derivation counts"),
    );
    let timeout = raw
        .with_task_completeness(completeness)
        .expect("raw fixture assembly");
    assert!(finalized(vec![clean(), timeout, clean()]).meets_publication_bar());
}

#[test]
fn later_protocol_observation_missing_signal_and_unknown_tasks_fail_closed() {
    let raw = clean();
    let fallback = BenchmarkReport::build(
        raw.meta.with_judge_fallback_fixture(1),
        raw.metrics,
        raw.competitors,
        raw.per_question,
        raw.arms,
    )
    .expect("raw fixture assembly");
    let protocol = finalized(vec![clean(), fallback]);
    assert!(!protocol.is_cross_comparable());
    assert!(!protocol.meta.task_completeness.meets_publication_bar);
    assert!(protocol
        .comparability
        .verdict
        .contains("run 2: heuristic judge"));
    let missing = finalized(vec![clean(), repetition::test_report_with_signal(None)]);
    assert!(!missing.meets_publication_bar());
    assert!(missing
        .comparability
        .verdict
        .contains("run 2: declared measured signal missing"));
    let unknown = finalized(vec![
        clean(),
        clean()
            .with_task_completeness(TaskCompleteness::default())
            .expect("raw fixture assembly"),
    ]);
    assert!(!unknown.meets_publication_bar());
    assert!(unknown
        .comparability
        .verdict
        .contains("run 2: task completeness not proven"));
}

#[test]
fn empty_mixed_intent_and_nested_series_refuse_without_a_report() {
    assert!(matches!(
        BenchmarkReport::from_repetitions(Vec::new(), 0.0, RepeatScope::Full),
        Err(RepeatedReportError::Empty)
    ));
    assert!(matches!(
        BenchmarkReport::from_repetitions(vec![clean()], 0.0, RepeatScope::Read),
        Err(RepeatedReportError::IncompatibleRun { run_index: 1, .. })
    ));
    assert!(matches!(
        BenchmarkReport::from_repetitions(
            vec![finalized(vec![clean(), clean()])],
            0.0,
            RepeatScope::Full
        ),
        Err(RepeatedReportError::AlreadyRepeated { run_index: 1 })
    ));
    let one = finalized(vec![clean()]);
    assert!(!one.meets_publication_bar());
    assert!(one.comparability.verdict.contains("unrepeated"));
}
