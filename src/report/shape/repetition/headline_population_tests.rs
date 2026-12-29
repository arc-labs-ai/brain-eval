use super::super::ArmReport;
use super::*;
use crate::bench::config::EvalArm;

fn raw(arm: Option<EvalArm>) -> BenchmarkReport {
    let report = test_report();
    let arms = arm
        .into_iter()
        .map(|arm| ArmReport {
            arm,
            metrics: report.metrics.clone(),
            brackets: Vec::new(),
        })
        .collect();
    BenchmarkReport::build(
        report.meta,
        report.metrics,
        report.competitors,
        report.per_question,
        arms,
    )
    .unwrap()
}

#[test]
fn incompatible_headline_sources_refuse_in_both_orders() {
    for (a, b) in [
        (Some(EvalArm::Measured), Some(EvalArm::Oracle)),
        (Some(EvalArm::Oracle), Some(EvalArm::Measured)),
        (None, Some(EvalArm::Measured)),
        (Some(EvalArm::Measured), None),
    ] {
        assert!(matches!(
            BenchmarkReport::from_repetitions(vec![raw(a), raw(b)], 0.0, RepeatScope::Full),
            Err(RepeatedReportError::IncompatibleRun {
                run_index: 2,
                field: "headline arm"
            })
        ));
    }
}

#[test]
fn matching_direct_measured_and_control_sources_keep_first_points() {
    for arm in [None, Some(EvalArm::Measured), Some(EvalArm::Oracle)] {
        let first = raw(arm);
        let accuracy = first.metrics.accuracy;
        let report =
            BenchmarkReport::from_repetitions(vec![first, raw(arm)], 0.0, RepeatScope::Full)
                .unwrap();
        // A control arm is never the headline; only the measured arm is.
        assert_eq!(
            report.headline_arm(),
            arm.filter(|arm| *arm == EvalArm::Measured)
        );
        assert_eq!(report.metrics.accuracy, accuracy);
        assert!(report.meets_publication_bar());
    }
}
