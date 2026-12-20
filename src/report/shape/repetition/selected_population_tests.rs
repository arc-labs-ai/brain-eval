use super::super::{DerivationObservations, IngestObservations, TaskCompleteness};
use super::*;
use crate::bench::core::outcome::QuestionResult;
use crate::bench::score::metrics::compute_full_metrics;

fn raw(actual: &[&str], selected: &[&str], failed: bool) -> BenchmarkReport {
    let prototype = test_report().per_question.into_iter().next().unwrap();
    let results: Vec<_> = actual
        .iter()
        .map(|id| QuestionResult {
            question_id: (*id).to_owned(),
            ..prototype.clone()
        })
        .collect();
    let expected: Vec<_> = selected.iter().map(|id| (*id).to_owned()).collect();
    let tasks = TaskCompleteness::from_observations(
        &expected,
        &results,
        IngestObservations::new(
            usize::from(failed),
            failed.then(|| "original ingest cause".to_owned()),
        ),
        DerivationObservations::default(),
    );
    let meta = BenchmarkMeta::new("fixture", "Fixture", "", "llm:fixture", selected.len())
        .repetition_fixture(RepeatScope::Full, 1)
        .with_server_version(Some("fixture-build".to_owned()))
        .unwrap()
        .with_task_completeness(tasks)
        .unwrap();
    BenchmarkReport::build(
        meta,
        compute_full_metrics(&results, &[]),
        Vec::new(),
        results,
        Vec::new(),
    )
    .unwrap()
}

#[test]
fn equal_counts_with_distinct_selected_ids_refuse_both_orders() {
    for (a, b) in [("left", "right"), ("right", "left")] {
        assert!(matches!(
            BenchmarkReport::from_repetitions(
                vec![raw(&[a], &[a], false), raw(&[b], &[b], false)],
                0.0,
                RepeatScope::Full
            ),
            Err(RepeatedReportError::IncompatibleRun {
                run_index: 2,
                field: "selected question population"
            })
        ));
    }
}

#[test]
fn reordered_matching_population_remains_publishable() {
    let report = BenchmarkReport::from_repetitions(
        vec![
            raw(&["a", "b"], &["a", "b"], false),
            raw(&["b", "a"], &["b", "a"], false),
        ],
        0.0,
        RepeatScope::Full,
    )
    .unwrap();
    assert!(report.meets_publication_bar());
    assert_eq!(report.per_question[0].question_id, "a");
}

#[test]
fn available_actual_rows_must_match_their_declared_clean_identity_both_orders() {
    for bad_first in [false, true] {
        let selected = raw(&["left"], &["left"], false);
        let actual = raw(&["right"], &["right"], false);
        let inconsistent = BenchmarkReport::build(
            selected.meta,
            actual.metrics,
            actual.competitors,
            actual.per_question,
            actual.arms,
        )
        .unwrap();
        let runs = if bad_first {
            vec![inconsistent, raw(&["left"], &["left"], false)]
        } else {
            vec![raw(&["left"], &["left"], false), inconsistent]
        };
        assert!(
            matches!(BenchmarkReport::from_repetitions(runs, 0.0, RepeatScope::Full),
                Err(RepeatedReportError::IncompatibleRun {run_index, field: "actual question population"}) if run_index == if bad_first {1} else {2})
        );
    }
}

#[test]
fn missing_or_duplicate_actual_rows_keep_indexed_failure_instead_of_becoming_new_selection() {
    for actual in [vec!["a"], vec!["a", "a"]] {
        let report = BenchmarkReport::from_repetitions(
            vec![
                raw(&["a", "b"], &["a", "b"], false),
                raw(&actual, &["a", "b"], true),
            ],
            0.0,
            RepeatScope::Full,
        )
        .unwrap();
        assert!(!report.meets_publication_bar());
        assert!(report
            .comparability
            .verdict
            .contains("run 2: 1 conversation(s) failed ingest: original ingest cause"));
        assert!(report
            .comparability
            .verdict
            .contains("result question population is incomplete"));
    }
}

#[test]
fn duplicate_selected_ids_are_unknown_and_never_publish() {
    let report = BenchmarkReport::from_repetitions(
        vec![
            raw(&["a", "b"], &["a", "b"], false),
            raw(&["a", "b"], &["a", "a"], false),
        ],
        0.0,
        RepeatScope::Full,
    )
    .unwrap();
    assert!(!report.meets_publication_bar());
    assert!(report
        .comparability
        .verdict
        .contains("run 2: selected question population was not observed"));
}
