//! The degraded-recall line every reporter prints: per arm, how many recalls
//! answered with part of the read pipeline unavailable, and why.

use crate::bench::config::EvalArm;
use crate::bench::score::metrics::DegradedRecalls;
use crate::report::shape::BenchmarkReport;

/// `measured 2 (semantic_unavailable 2) · oracle 0`, one entry per recorded
/// arm in report order; a report without arms states its headline metrics as
/// the measured arm.
#[must_use]
pub fn per_arm(report: &BenchmarkReport) -> String {
    let arms: Vec<(EvalArm, &DegradedRecalls)> = if report.arms.is_empty() {
        vec![(EvalArm::Measured, &report.metrics.degraded_recalls)]
    } else {
        report
            .arms
            .iter()
            .map(|arm| (arm.arm, &arm.metrics.degraded_recalls))
            .collect()
    };
    arms.into_iter()
        .map(|(arm, counts)| {
            if counts.total == 0 {
                format!("{} 0", arm.id())
            } else {
                format!("{} {} ({})", arm.id(), counts.total, counts.reasons_label())
            }
        })
        .collect::<Vec<_>>()
        .join(" · ")
}

#[cfg(test)]
mod tests {
    use super::per_arm;
    use crate::bench::config::EvalArm;
    use crate::bench::core::outcome::RecallDegradation;
    use crate::report::shape::{ArmReport, BenchmarkReport};

    fn with_degraded(arm: EvalArm, total: usize) -> ArmReport {
        let mut metrics = BenchmarkReport::measured_repetition_fixture().metrics;
        metrics.degraded_recalls.total = total;
        if total > 0 {
            metrics
                .degraded_recalls
                .by_reason
                .insert(RecallDegradation::SemanticUnavailable, total);
        }
        ArmReport {
            arm,
            metrics,
            brackets: Vec::new(),
        }
    }

    #[test]
    fn each_arm_states_its_degraded_recalls_and_their_reasons() {
        let mut report = BenchmarkReport::measured_repetition_fixture();
        report.arms = vec![
            with_degraded(EvalArm::Measured, 3),
            with_degraded(EvalArm::Oracle, 0),
        ];
        assert_eq!(
            per_arm(&report),
            "measured 3 (semantic_unavailable 3) · oracle 0"
        );
    }

    #[test]
    fn a_report_without_arms_states_its_headline_as_the_measured_arm() {
        let report = BenchmarkReport::measured_repetition_fixture();
        assert!(report.arms.is_empty());
        assert_eq!(per_arm(&report), "measured 0");
    }
}
