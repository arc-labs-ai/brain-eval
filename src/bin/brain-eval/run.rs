//! Execute a resolved evaluation against an operator-managed Brain server.

use std::process::ExitCode;
use std::sync::Arc;

use brain_eval::bench::core::benchmark::{Benchmark, EvalError};
use brain_eval::bench::report::shape::RepetitionBlockReason;
use brain_eval::bench::report::BenchmarkReport;
use brain_eval::bench::runner::{PoolLimits, PreparedDataset};
use brain_eval::bench::{EvalRunner, RunConfig};
use brain_eval::client::drain::DrainVerdict;
use brain_eval::client::harness::{CheckedService, HarnessOptions};

use super::console::print_summary;
use brain_eval::config::ResolvedConfig;
use brain_eval::run::{
    BuildIdentity, Event, Failure, Journal, Phase, RunFolder, RunSpec, RunWriter,
};

pub async fn run_command(plan: ResolvedConfig, resume: Option<RunFolder>) -> ExitCode {
    let result = match resume {
        Some(folder) => resume_durable(&plan, folder).await,
        None => run_durable(&plan).await,
    };
    match result {
        Ok(exit) => exit,
        Err(error) => {
            eprintln!("error: {}", plan.redactor().diagnostic(&error));
            ExitCode::from(1)
        }
    }
}

async fn run_durable(plan: &ResolvedConfig) -> Result<ExitCode, String> {
    let prepared = tokio::select! {
        biased;
        signal = tokio::signal::ctrl_c() => {
            signal.map(|()| None).map_err(|error| format!("could not listen for interrupts: {error}"))
        }
        prepared = preflight(plan) => prepared.map(Some),
    };
    let mut datasets = prepared
        .as_ref()
        .ok()
        .and_then(Option::as_ref)
        .map_or_else(Vec::new, |(_, dataset, _)| dataset.bundles().to_vec());
    for bundle in &mut datasets {
        bundle.path = plan.redactor().text(&bundle.path);
    }
    let builds = tokio::task::spawn_blocking(BuildIdentity::from_env)
        .await
        .map_err(|error| error.to_string())?
        .map_err(|error| error.to_string())?;
    let writer = RunWriter::start(
        plan.runs_dir().to_owned(),
        RunSpec {
            suite: plan.benchmark().id().into(),
            profile_sha256: plan.profile_hash(),
            tenant: (
                plan.redactor().text(plan.namespace()),
                plan.service_space_id(),
            ),
            datasets,
            builds,
        },
        plan.resolved_toml()?,
        plan.redactor().clone(),
    )
    .await
    .map_err(|error| format!("could not create run folder: {error}"))?;
    println!(
        "  run        {}",
        plan.redactor().text(&writer.path().display().to_string())
    );

    let result = match prepared {
        Ok(Some((service, dataset, pools))) => {
            execute_prepared(plan, &writer, service, &dataset, pools).await
        }
        Ok(None) => Ok(ExitCode::from(130)),
        Err(error) => Err(error),
    };
    finish_run(writer, result).await
}

async fn resume_durable(plan: &ResolvedConfig, folder: RunFolder) -> Result<ExitCode, String> {
    let dataset = prepare_dataset(plan.benchmark(), plan.runner_config().as_run_config())
        .await
        .map_err(|error| format!("dataset selection failed: {error}"))?;
    if !folder.identity().matches_dataset(dataset.bundles()) {
        return Err("dataset bytes differ from the original run".into());
    }
    plan.check_dataset(dataset.bundles())?;
    let writer = RunWriter::resume(folder, plan.redactor().clone())
        .await
        .map_err(|error| error.to_string())?;
    let result = tokio::select! {
        biased;
        signal = interruption(&writer) => signal,
        service = checked_service(plan) => match service {
            Ok((service, pools)) => execute_prepared(plan, &writer, service, &dataset, pools).await,
            Err(error) => Err(error),
        },
    };
    finish_run(writer, result).await
}

async fn interruption(writer: &RunWriter) -> Result<ExitCode, String> {
    tokio::select! {
        signal = tokio::signal::ctrl_c() => signal,
        signal = writer.cancelled() => signal,
    }
    .map(|()| ExitCode::from(130))
    .map_err(|error| format!("could not observe cancellation: {error}"))
}

async fn finish_run(
    writer: RunWriter,
    result: Result<ExitCode, String>,
) -> Result<ExitCode, String> {
    let terminal = match &result {
        Ok(exit) if *exit == ExitCode::SUCCESS => Event::PhaseChanged {
            phase: Phase::Completed,
        },
        Ok(_) => Event::PhaseChanged {
            phase: Phase::Interrupted,
        },
        Err(_) => Event::RunFailed {
            unit: None,
            cause: Failure::Run,
        },
    };
    writer
        .finish(terminal)
        .await
        .map_err(|error| format!("could not checkpoint the run: {error}"))?;
    if result
        .as_ref()
        .is_ok_and(|exit| *exit == ExitCode::from(130))
    {
        eprintln!("eval interrupted");
    }
    result
}

async fn execute_prepared(
    plan: &ResolvedConfig,
    writer: &RunWriter,
    service: CheckedService,
    dataset: &PreparedDataset,
    pools: PoolLimits,
) -> Result<ExitCode, String> {
    plan.check_dataset(dataset.bundles())?;
    let result = tokio::select! {
        biased;
        signal = interruption(writer) => return signal,
        result = execute(plan, service, dataset, writer.journal(), pools) => result,
    };
    let report = writer
        .publish_report(result?)
        .await
        .map_err(|error| error.to_string())?;
    verify_report(plan, dataset, &report)?;
    Ok(ExitCode::SUCCESS)
}

async fn preflight(
    plan: &ResolvedConfig,
) -> Result<(CheckedService, PreparedDataset, PoolLimits), String> {
    let (service, pools) = checked_service(plan).await?;
    let dataset = prepare_dataset(plan.benchmark(), plan.runner_config().as_run_config())
        .await
        .map_err(|error| format!("dataset selection failed: {error}"))?;
    Ok((service, dataset, pools))
}

async fn checked_service(plan: &ResolvedConfig) -> Result<(CheckedService, PoolLimits), String> {
    let service = CheckedService::connect(
        plan.endpoint(),
        plan.namespace().to_owned(),
        *plan.service_space_id().as_bytes(),
        plan.data_token().clone(),
        plan.require_namespace_schema(),
    )
    .await
    .map_err(|error| format!("Brain service preflight failed: {error}"))?;
    let (ingest, pools) = plan.execution_policies().await;
    let service = service.with_harness_options(
        HarnessOptions::new(plan.write_trace(), plan.stage_subscribe()).with_ingest_policy(ingest),
    );

    Ok((service, pools))
}

async fn execute(
    plan: &ResolvedConfig,
    service: CheckedService,
    dataset: &PreparedDataset,
    journal: Journal,
    pools: PoolLimits,
) -> Result<BenchmarkReport, String> {
    let config = plan.runner_config();
    let benchmark = plan.benchmark();
    println!(
        "brain-eval {} ({})",
        benchmark.display_name(),
        benchmark.id()
    );
    println!("  server     {}", plan.endpoint());
    if let Some(path) = dataset.datasets_path() {
        println!(
            "  datasets   {}",
            plan.redactor().text(&path.display().to_string())
        );
    }
    println!(
        "  reports    {}",
        plan.redactor()
            .text(&plan.output_dir().display().to_string())
    );

    let product = plan.product_namespace()?;
    if let Some(product) = &product {
        product
            .verify_namespace(&service)
            .await
            .map_err(|error| error.to_string())?;
        if plan.read_only_spaces().is_none() {
            product.ensure_provider().await?;
        }
    }
    let mut runner = EvalRunner::new_delegated(
        config.clone(),
        plan.competitors(),
        service,
        plan.judge_binding(),
        plan.synth_binding(),
        plan.metrics_url().cloned(),
    )
    .map_err(|error| format!("could not configure eval runner: {error}"))?
    .with_journal(journal)
    .with_pools(pools);
    if let Some(product) = product {
        runner = runner.with_product_namespace(product);
    }
    runner
        .run_prepared(benchmark.as_ref(), dataset)
        .await
        .map_err(|error| format!("eval run failed: {error}"))
}

fn verify_report(
    plan: &ResolvedConfig,
    dataset: &PreparedDataset,
    report: &BenchmarkReport,
) -> Result<(), String> {
    print_summary(report);
    let mode = if plan.read_only_spaces().is_some() {
        ExecutionMode::ExternalReplay
    } else {
        ExecutionMode::Ingest
    };
    let list_only = plan.runner_config().as_run_config().verify_memory_list;
    if list_only {
        return if report.per_question.is_empty() {
            Ok(())
        } else {
            Err("list-only ingest produced question rows".into())
        };
    }
    verify_run(
        report,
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
