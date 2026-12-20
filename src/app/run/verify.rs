//! Whether a finished run is a benchmark result: every selected question
//! completed, the fresh corpus drained, and the write evidence holds.

use crate::bench::report::shape::RepetitionBlockReason;
use crate::bench::report::BenchmarkReport;
use crate::bench::runner::PreparedDataset;
use crate::cli::print_summary;
use crate::client::drain::DrainVerdict;
use crate::config::RunConfig;
use crate::domain::{RunTarget, ScoringMode};

/// Print the summary of `report` and refuse it unless it is a result.
pub fn verify_report(
    config: &RunConfig,
    dataset: &PreparedDataset,
    report: &BenchmarkReport,
) -> Result<(), String> {
    print_summary(report);
    let mode = match config.target() {
        RunTarget::Recorded(_) | RunTarget::Replay(_) => ExecutionMode::ExternalReplay,
        RunTarget::Fresh(_) | RunTarget::Existing(_) => ExecutionMode::Ingest,
    };
    match config.scoring() {
        ScoringMode::ListOnly(_) if report.per_question.is_empty() => Ok(()),
        ScoringMode::ListOnly(_) => Err("list-only ingest produced question rows".into()),
        scoring => verify_run(
            report,
            dataset.instances().len(),
            matches!(scoring, ScoringMode::RetrievalOnly(_)),
            mode,
        ),
    }
}

#[derive(Clone, Copy)]
enum ExecutionMode {
    Ingest,
    ExternalReplay,
}

fn verify_run(
    report: &BenchmarkReport,
    expected: usize,
    retrieval_only: bool,
    mode: ExecutionMode,
) -> Result<(), String> {
    let metrics = &report.metrics;
    let completion = &report.meta.task_completeness;
    if metrics.total_questions != expected
        || (!retrieval_only && metrics.graded_questions != expected)
        || completion.failed != 0
        || completion.missing != 0
        || completion.duplicated != 0
        || metrics.ingestion_errors != 0
        || metrics.retrieval_errors != 0
    {
        return Err("the run did not complete every selected question; see the report".into());
    }
    verify_write_evidence(report, mode)
}

fn verify_write_evidence(report: &BenchmarkReport, mode: ExecutionMode) -> Result<(), String> {
    let completion = &report.meta.task_completeness;
    if matches!(mode, ExecutionMode::Ingest)
        && !report
            .drain
            .as_ref()
            .is_some_and(|drain| drain.flushed || drain.verdict == Some(DrainVerdict::Unobserved))
    {
        return Err("the write pipeline did not settle; see the report".into());
    }
    if completion.incomplete_derivation != 0 {
        return Err("write derivation did not complete; see the report".into());
    }
    if let Some(blocker) = completion.repetition_evidence().and_then(|evidence| {
        evidence
            .blockers()
            .iter()
            .find(|blocker| execution_failed(blocker.reason(), mode))
    }) {
        return Err(format!(
            "repetition {} did not complete; see the report",
            blocker.run_index()
        ));
    }
    if report.is_unstable() {
        return Err("the stability gate failed; see the report".into());
    }
    Ok(())
}

fn execution_failed(reason: &RepetitionBlockReason, mode: ExecutionMode) -> bool {
    if let RepetitionBlockReason::UnsettledDrain { verdict } = reason {
        return matches!(mode, ExecutionMode::Ingest) && *verdict != Some(DrainVerdict::Unobserved);
    }
    matches!(
        reason,
        RepetitionBlockReason::FailedTasks { .. }
            | RepetitionBlockReason::MissingTasks { .. }
            | RepetitionBlockReason::DuplicatedTasks { .. }
            | RepetitionBlockReason::FailedIngest { .. }
            | RepetitionBlockReason::IncompleteDerivation { .. }
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::report::shape::BenchmarkMeta;
    use crate::bench::score::compute_full_metrics;
    use crate::client::drain::DrainBarrierStats;

    fn report(retrieval_errors: usize, drain: Option<DrainBarrierStats>) -> BenchmarkReport {
        let metrics = crate::bench::score::EvalMetrics {
            total_questions: 1,
            graded_questions: 1,
            retrieval_errors,
            ..compute_full_metrics(&[], &[])
        };
        BenchmarkReport::build(
            BenchmarkMeta::new("dmr", "DMR", "", "heuristic", 1),
            metrics,
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly")
        .with_drain(drain)
        .expect("raw fixture drain")
    }

    #[test]
    fn external_replay_completes_without_a_fresh_drain() {
        assert!(verify_run(&report(0, None), 1, false, ExecutionMode::ExternalReplay).is_ok());
    }

    #[test]
    fn ingest_requires_a_drain_without_observed_unsettled_work() {
        for drain in [
            None,
            Some(DrainBarrierStats {
                verdict: Some(DrainVerdict::QueuesNotEmpty),
                ..DrainBarrierStats::default()
            }),
        ] {
            assert_eq!(
                verify_run(&report(0, drain), 1, false, ExecutionMode::Ingest).unwrap_err(),
                "the write pipeline did not settle; see the report"
            );
        }
    }

    #[test]
    fn external_replay_refuses_a_retrieval_failure() {
        assert_eq!(
            verify_run(&report(1, None), 1, false, ExecutionMode::ExternalReplay).unwrap_err(),
            "the run did not complete every selected question; see the report"
        );
    }

    #[test]
    fn repetition_execution_failures_are_distinct_from_comparability() {
        for mode in [ExecutionMode::Ingest, ExecutionMode::ExternalReplay] {
            assert!(execution_failed(
                &RepetitionBlockReason::FailedTasks { count: 1 },
                mode
            ));
            assert!(!execution_failed(
                &RepetitionBlockReason::UnsettledDrain {
                    verdict: Some(DrainVerdict::Unobserved),
                },
                mode
            ));
            assert!(!execution_failed(
                &RepetitionBlockReason::UnobservedBuild,
                mode
            ));
        }
        let unsettled = RepetitionBlockReason::UnsettledDrain {
            verdict: Some(DrainVerdict::QueuesNotEmpty),
        };
        assert!(execution_failed(&unsettled, ExecutionMode::Ingest));
        assert!(!execution_failed(&unsettled, ExecutionMode::ExternalReplay));
    }
}
