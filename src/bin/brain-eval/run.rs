//! Execute a resolved evaluation against an operator-managed Brain server.

use std::process::ExitCode;
use std::sync::Arc;

use brain_eval::bench::core::benchmark::{Benchmark, EvalError};
use brain_eval::bench::report::shape::RepetitionBlockReason;
use brain_eval::bench::report::BenchmarkReport;
use brain_eval::bench::runner::PreparedDataset;
use brain_eval::bench::{EvalRunner, RunConfig};
use brain_eval::client::drain::DrainVerdict;
use brain_eval::client::harness::{CheckedService, HarnessOptions};
use brain_eval::llm::{configured_model, ModelPolicyError, ValidatedModel};

use super::console::print_summary;
use super::run_config::ResolvedRunPlan;

pub async fn run_command(plan: ResolvedRunPlan) -> ExitCode {
    let result = tokio::select! {
        biased;
        signal = tokio::signal::ctrl_c() => {
            match signal {
                Ok(()) => {
                    eprintln!("eval interrupted");
                    return ExitCode::from(130);
                }
                Err(error) => Err(format!("could not listen for interrupts: {error}")),
            }
        }
        result = execute(&plan) => result,
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::from(1)
        }
    }
}

pub fn validate_model(override_key: &str) -> Result<(), ModelPolicyError> {
    match std::env::var_os(override_key) {
        Some(value) => {
            ValidatedModel::parse(value.to_str().ok_or(ModelPolicyError::NonUnicodeModel)?)
        }
        None => configured_model(),
    }
    .map(|_| ())
}

pub fn validate_scoring_models() -> Result<(), ModelPolicyError> {
    validate_model("BRAIN_EVAL_JUDGE_MODEL")?;
    validate_model("BRAIN_EVAL_SYNTH_MODEL")
}

async fn execute(plan: &ResolvedRunPlan) -> Result<(), String> {
    let config = plan.runner_config();
    let mode = if plan.read_only_spaces().is_some() {
        ExecutionMode::ExternalReplay
    } else {
        ExecutionMode::Ingest
    };

    let service = CheckedService::connect(
        plan.endpoint(),
        plan.namespace().to_owned(),
        *plan.service_space_id().as_bytes(),
        plan.data_token().clone(),
        plan.require_namespace_schema(),
    )
    .await
    .map_err(|error| format!("Brain service preflight failed: {error}"))?
    .with_harness_options(HarnessOptions::new(
        plan.write_trace(),
        plan.stage_subscribe(),
    ));

    let benchmark = plan.benchmark();
    let dataset = prepare_dataset(benchmark, config.as_run_config())
        .await
        .map_err(|error| format!("dataset selection failed: {error}"))?;
    println!(
        "brain-eval {} ({})",
        benchmark.display_name(),
        benchmark.id()
    );
    println!("  server     {}", plan.endpoint());
    if let Some(path) = dataset.datasets_path() {
        println!("  datasets   {}", path.display());
    }
    println!("  reports    {}", plan.output_dir().display());

    let runner = EvalRunner::new_delegated(
        config.clone(),
        plan.competitors(),
        service,
        plan.judge_binding(),
        plan.synth_binding(),
        plan.metrics_url().cloned(),
    )
    .map_err(|error| format!("could not configure eval runner: {error}"))?;
    let report = runner
        .run_prepared(benchmark.as_ref(), &dataset)
        .await
        .map_err(|error| format!("eval run failed: {error}"))?;
    print_summary(&report);
    verify_run(
        &report,
        dataset.instances().len(),
        plan.retrieval_only(),
        mode,
    )
}

pub async fn prepare_dataset(
    benchmark: &Arc<dyn Benchmark>,
    config: &RunConfig,
) -> Result<PreparedDataset, EvalError> {
    let benchmark = Arc::clone(benchmark);
    let config = config.clone();
    let span = tracing::Span::current();
    tokio::task::spawn_blocking(move || {
        span.in_scope(|| PreparedDataset::load(benchmark.as_ref(), &config))
    })
    .await
    .map_err(|error| EvalError::Pipeline(format!("dataset selection worker failed: {error}")))?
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
    use brain_eval::bench::report::shape::BenchmarkMeta;
    use brain_eval::bench::score::compute_full_metrics;
    use brain_eval::client::drain::DrainBarrierStats;

    fn report(retrieval_errors: usize, drain: Option<DrainBarrierStats>) -> BenchmarkReport {
        let metrics = brain_eval::bench::score::EvalMetrics {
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
