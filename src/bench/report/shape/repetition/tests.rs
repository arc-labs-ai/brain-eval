use super::super::{DerivationObservations, IngestObservations, TaskCompleteness};
use super::fixtures::test_report_with_judge_temperature;
use super::validation::validate;
use super::*;
use crate::bench::report::build_stability_report;

#[test]
fn accumulated_series_keeps_first_rows_and_later_metrics_in_order() {
    let first = test_report();
    let mut later = test_report();
    later.per_question[0].question = "later report".to_owned();
    later.per_question[0].score = 0.5;
    later.metrics = crate::bench::score::metrics::compute_full_metrics(&later.per_question, &[]);
    let expected =
        build_stability_report(&first, std::slice::from_ref(&later), 1.0, RepeatScope::Full);

    let mut series = BenchmarkSeries::default();
    series.try_reserve(2).unwrap();
    series.push(first);
    series.push(later);
    assert_eq!(series.len(), 2);
    let report = series.finish(1.0, RepeatScope::Full).unwrap();
    assert_eq!(report.per_question[0].question, "fact?");
    let stability = report.stability.unwrap();
    assert_eq!(stability.headline["accuracy"].repetitions, [1.0, 0.5]);
    assert_eq!(stability, expected);
}

#[test]
fn effective_count_does_not_refuse_raw_unrepeated_subruns() {
    let first = test_report();
    let second = test_report();
    let summary = build_stability_report(
        &first,
        std::slice::from_ref(&second),
        0.0,
        RepeatScope::Full,
    );
    assert!(observe(&first, &[second], &summary, RepeatScope::Full).permits_publication());
}

#[test]
fn later_ingest_cause_survives_without_becoming_identity_mismatch() {
    let first = test_report();
    let second = test_report()
        .with_task_completeness(TaskCompleteness::from_observations(
            &[],
            &[],
            IngestObservations::new(1, Some("fixture ingest refused".to_owned())),
            DerivationObservations::default(),
        ))
        .expect("raw fixture assembly");
    assert!(validate(
        &first,
        std::slice::from_ref(&second),
        0.0,
        RepeatScope::Full
    )
    .is_ok());
    let summary = build_stability_report(
        &first,
        std::slice::from_ref(&second),
        0.0,
        RepeatScope::Full,
    );
    let evidence = observe(&first, &[second], &summary, RepeatScope::Full);
    assert!(!evidence.permits_publication());
    assert!(evidence.blockers().iter().any(|b| b.run_index() == 2 && matches!(b.reason(),
            RepetitionBlockReason::FailedIngest { cause: Some(cause), .. } if cause == "fixture ingest refused")));
}

#[test]
fn scope_mismatch_and_invalid_tolerance_refuse_before_aggregation() {
    let first = test_report();
    assert!(matches!(
        validate(&first, &[], f64::NAN, RepeatScope::Full),
        Err(RepeatedReportError::InvalidTolerance)
    ));
    assert!(matches!(
        validate(&first, &[], 0.0, RepeatScope::Read),
        Err(RepeatedReportError::IncompatibleRun { run_index: 1, .. })
    ));
}

#[test]
fn judge_temperature_is_part_of_repetition_identity() {
    let absent = test_report_with_judge_temperature(Some(true), None);
    let zero = test_report_with_judge_temperature(Some(true), Some(0.0));

    for (first, later) in [(&absent, &zero), (&zero, &absent)] {
        assert!(matches!(
            validate(first, std::slice::from_ref(later), 0.0, RepeatScope::Full),
            Err(RepeatedReportError::IncompatibleRun {
                run_index: 2,
                field: "judge protocol",
            })
        ));
    }

    for (first, temperature) in [(&absent, None), (&zero, Some(0.0))] {
        let later = test_report_with_judge_temperature(Some(true), temperature);
        assert!(validate(first, &[later], 0.0, RepeatScope::Full).is_ok());
    }
}

#[test]
fn declared_identity_mismatch_is_typed() {
    let first = test_report();
    let different = BenchmarkReport::build(
        BenchmarkMeta::new("other", "Other", "", "llm:fixture", 1)
            .repetition_fixture(RepeatScope::Full, 1),
        crate::bench::score::metrics::compute_full_metrics(&[], &[]),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .expect("raw fixture assembly");
    assert!(matches!(
        validate(&first, &[different], 0.0, RepeatScope::Full),
        Err(RepeatedReportError::IncompatibleRun { run_index: 2, .. })
    ));
}
