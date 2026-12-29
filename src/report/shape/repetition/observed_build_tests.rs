use super::super::{DerivationObservations, IngestObservations, TaskCompleteness};
use super::*;

fn raw(build: Option<&str>, failed: bool) -> BenchmarkReport {
    let report = test_report();
    let tasks = TaskCompleteness::from_observations(
        &["q1".to_owned()],
        &report.per_question,
        IngestObservations::new(
            usize::from(failed),
            failed.then(|| "connect to space failed".to_owned()),
        ),
        DerivationObservations::default(),
    );
    let meta = BenchmarkMeta::new("fixture", "Fixture", "", "llm:fixture", 1)
        .repetition_fixture(RepeatScope::Full, 1)
        .with_server_version(build.map(str::to_owned))
        .unwrap()
        .with_task_completeness(tasks)
        .unwrap();
    BenchmarkReport::build(
        meta,
        report.metrics,
        report.competitors,
        report.per_question,
        report.arms,
    )
    .unwrap()
}

#[test]
fn unobserved_handshake_preserves_failure_at_every_input_index() {
    for failed_index in 0..3 {
        let runs = (0..3)
            .map(|i| {
                if i == failed_index {
                    raw(None, true)
                } else {
                    raw(Some("known-build"), false)
                }
            })
            .collect();
        let report = BenchmarkReport::from_repetitions(runs, 0.0, RepeatScope::Full).unwrap();
        assert!(!report.meets_publication_bar());
        assert!(!report.meta.task_completeness.meets_publication_bar);
        assert!(report.comparability.verdict.contains(&format!(
            "run {}: 1 conversation(s) failed ingest: connect to space failed",
            failed_index + 1
        )));
        assert!(report
            .meta
            .task_completeness
            .repetition_evidence()
            .unwrap()
            .blockers()
            .iter()
            .any(|b| b.run_index() == failed_index + 1
                && matches!(b.reason(), RepetitionBlockReason::UnobservedBuild)));
    }
}

#[test]
fn distinct_known_builds_refuse_both_orders_using_first_known_reference() {
    for (a, b) in [("build-a", "build-b"), ("build-b", "build-a")] {
        assert!(matches!(
            BenchmarkReport::from_repetitions(
                vec![raw(Some(a), false), raw(Some(b), false)],
                0.0,
                RepeatScope::Full
            ),
            Err(RepeatedReportError::IncompatibleRun {
                run_index: 2,
                field: "build provenance"
            })
        ));
    }
    assert!(matches!(
        BenchmarkReport::from_repetitions(
            vec![
                raw(None, true),
                raw(Some("build-a"), false),
                raw(Some("build-b"), false)
            ],
            0.0,
            RepeatScope::Full
        ),
        Err(RepeatedReportError::IncompatibleRun {
            run_index: 3,
            field: "build provenance"
        })
    ));
}

#[test]
fn known_clean_control_passes_but_unknown_clean_evidence_cannot_publish() {
    assert!(BenchmarkReport::from_repetitions(
        vec![raw(Some("known"), false), raw(Some("known"), false)],
        0.0,
        RepeatScope::Full
    )
    .unwrap()
    .meets_publication_bar());
    let report = BenchmarkReport::from_repetitions(
        vec![raw(None, false), raw(None, false)],
        0.0,
        RepeatScope::Full,
    )
    .unwrap();
    assert!(!report.meets_publication_bar());
    assert!(report
        .comparability
        .verdict
        .contains("server build was not observed"));
}
