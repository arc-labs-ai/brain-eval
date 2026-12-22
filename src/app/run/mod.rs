//! `run` and `resume`: execute a resolved run against an operator-managed
//! Brain server in a durable run folder, and refuse to call the result a
//! benchmark figure unless every selected question completed.

mod verify;

use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use self::verify::verify_report;
use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::client::harness::CheckedService;
use crate::config::RunConfig;
use crate::domain::RunTarget;
use crate::engine::target::{release_spaces, DeleteRetry, SpaceRelease, TargetSource};
use crate::engine::{
    checked_service, EvalRunner, PoolLimits, PreparedDataset, RunInputs, RunSettings,
};
use crate::report::shape::DatasetBundle;
use crate::report::BenchmarkReport;
use crate::run::{
    BuildIdentity, CreatedSpace, Event, Failure, Journal, Phase, RunFolder, RunSpec, RunWriter,
};

/// `run`: start a durable run of `config`. Exit 0 when every selected
/// question completed, 1 when the run failed or is not a result, 2 when the
/// runner cannot execute the configuration, 130 when interrupted.
pub async fn run(config: RunConfig, working_dir: &Path) -> ExitCode {
    let inputs = match RunInputs::from_config(&config) {
        Ok(inputs) => inputs,
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::from(2);
        }
    };
    report_exit(&config, run_durable(&config, &inputs, working_dir).await)
}

/// `resume`: continue the run recorded in `folder`, whose settings
/// resolved to `config`.
pub async fn resume(config: RunConfig, folder: RunFolder) -> ExitCode {
    let inputs = match RunInputs::from_config(&config) {
        Ok(inputs) => inputs,
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::from(2);
        }
    };
    report_exit(&config, resume_durable(&config, &inputs, folder).await)
}

/// `cleanup`: delete the spaces the ended run recorded in `folder` created
/// and did not delete, each retried, recording each deletion in its journal.
/// Exit 0 when the run holds no space afterwards, 1 when one is left.
pub async fn cleanup(config: RunConfig, folder: RunFolder) -> ExitCode {
    report_exit(&config, cleanup_spaces(&config, folder).await)
}

async fn cleanup_spaces(config: &RunConfig, folder: RunFolder) -> Result<ExitCode, String> {
    let id = folder.identity().id();
    let (state, _) = crate::run::replay(&folder.journal_path())
        .map_err(|error| format!("could not read the run journal: {error}"))?;
    let spaces = state.spaces_left().to_vec();
    if spaces.is_empty() {
        println!("eval: run {id} holds no spaces");
        return Ok(ExitCode::SUCCESS);
    }
    let writer = RunWriter::reopen_ended(folder, config.redactor().clone())
        .await
        .map_err(|error| format!("could not reopen run {id}: {error}"))?;
    let release = release_recorded(config, &writer, spaces).await;
    writer
        .close()
        .await
        .map_err(|error| format!("could not record the deletions: {error}"))?;
    let release = release?;
    for line in release.lines() {
        println!("{}", config.redactor().text(&line));
    }
    Ok(if release.complete() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

async fn release_recorded(
    config: &RunConfig,
    writer: &RunWriter,
    spaces: Vec<CreatedSpace>,
) -> Result<SpaceRelease, String> {
    let (service, _) = checked_service(config).await?;
    let target = TargetSource::from_config(config).map_err(|error| error.to_string())?;
    let journal = writer.journal();
    Ok(release_spaces(
        &target,
        &service,
        spaces,
        Some(&journal),
        DeleteRetry::RUN_END,
    )
    .await)
}

fn report_exit(config: &RunConfig, result: Result<ExitCode, String>) -> ExitCode {
    match result {
        Ok(exit) => exit,
        Err(error) => {
            eprintln!("error: {}", config.redactor().diagnostic(&error));
            ExitCode::from(1)
        }
    }
}

async fn run_durable(
    config: &RunConfig,
    inputs: &RunInputs,
    working_dir: &Path,
) -> Result<ExitCode, String> {
    let prepared = tokio::select! {
        biased;
        signal = tokio::signal::ctrl_c() => {
            signal.map(|()| None).map_err(|error| format!("could not listen for interrupts: {error}"))
        }
        prepared = preflight(config, inputs) => prepared.map(Some),
    };
    let mut datasets = prepared
        .as_ref()
        .ok()
        .and_then(Option::as_ref)
        .map_or_else(Vec::new, |(_, dataset, _)| dataset.bundles().to_vec());
    for bundle in &mut datasets {
        bundle.path = config.redactor().text(&bundle.path);
    }
    let builds = tokio::task::spawn_blocking(BuildIdentity::from_env)
        .await
        .map_err(|error| error.to_string())?
        .map_err(|error| error.to_string())?;
    let connection = config.connection();
    let resolved = config
        .view()
        .resolved_toml(working_dir)
        .map_err(|error| error.to_string())?;
    let writer = RunWriter::start(
        config.files().runs_dir().to_owned(),
        RunSpec {
            suite: config.benchmark().id().into(),
            profile_sha256: config.profile_sha256(),
            tenant: (
                config.redactor().text(connection.namespace().as_str()),
                connection.service_space(),
            ),
            datasets,
            builds,
        },
        resolved,
        config.redactor().clone(),
    )
    .await
    .map_err(|error| format!("could not create run folder: {error}"))?;
    println!(
        "  run        {}",
        config.redactor().text(&writer.path().display().to_string())
    );

    let result = match prepared {
        Ok(Some((service, dataset, pools))) => {
            execute_prepared(config, inputs, &writer, service, &dataset, pools).await
        }
        Ok(None) => Ok(ExitCode::from(130)),
        Err(error) => Err(error),
    };
    finish_run(writer, result).await
}

async fn resume_durable(
    config: &RunConfig,
    inputs: &RunInputs,
    folder: RunFolder,
) -> Result<ExitCode, String> {
    let dataset = prepare_dataset(config.benchmark(), inputs.settings())
        .await
        .map_err(|error| format!("dataset selection failed: {error}"))?;
    if !folder.identity().matches_dataset(dataset.bundles()) {
        return Err("dataset bytes differ from the original run".into());
    }
    check_dataset(config, dataset.bundles())?;
    let writer = RunWriter::resume(folder, config.redactor().clone())
        .await
        .map_err(|error| error.to_string())?;
    let result = tokio::select! {
        biased;
        signal = interruption(&writer) => signal,
        service = checked_service(config) => match service {
            Ok((service, pools)) => {
                execute_prepared(config, inputs, &writer, service, &dataset, pools).await
            }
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
    config: &RunConfig,
    inputs: &RunInputs,
    writer: &RunWriter,
    service: CheckedService,
    dataset: &PreparedDataset,
    pools: PoolLimits,
) -> Result<ExitCode, String> {
    check_dataset(config, dataset.bundles())?;
    let result = tokio::select! {
        biased;
        signal = interruption(writer) => return signal,
        result = execute(config, inputs, service, dataset, writer.journal(), pools) => result,
    };
    let report = writer
        .publish_report(result?)
        .await
        .map_err(|error| error.to_string())?;
    verify_report(config, dataset, &report)?;
    Ok(ExitCode::SUCCESS)
}

/// A profiled run scores only the dataset bytes the profile pins.
fn check_dataset(config: &RunConfig, bundles: &[DatasetBundle]) -> Result<(), String> {
    if config.profile().is_none() {
        return Ok(());
    }
    let expected = config
        .dataset_pin()
        .ok_or("the profile does not pin this dataset")?;
    if !matches!(bundles, [bundle] if bundle.sha256 == expected) {
        return Err("dataset bytes differ from the selected profile SHA-256".into());
    }
    Ok(())
}

async fn preflight(
    config: &RunConfig,
    inputs: &RunInputs,
) -> Result<(CheckedService, PreparedDataset, PoolLimits), String> {
    let (service, pools) = checked_service(config).await?;
    let dataset = prepare_dataset(config.benchmark(), inputs.settings())
        .await
        .map_err(|error| format!("dataset selection failed: {error}"))?;
    Ok((service, dataset, pools))
}

async fn execute(
    config: &RunConfig,
    inputs: &RunInputs,
    service: CheckedService,
    dataset: &PreparedDataset,
    journal: Journal,
    pools: PoolLimits,
) -> Result<BenchmarkReport, String> {
    let benchmark = config.benchmark();
    println!(
        "brain-eval {} ({})",
        benchmark.display_name(),
        benchmark.id()
    );
    println!("  server     {}", config.connection().endpoint());
    if let Some(path) = dataset.datasets_path() {
        println!(
            "  datasets   {}",
            config.redactor().text(&path.display().to_string())
        );
    }
    println!(
        "  reports    {}",
        config
            .redactor()
            .text(&config.files().output_dir().display().to_string())
    );

    let runner = EvalRunner::new(inputs, service)
        .map_err(|error| format!("could not configure eval runner: {error}"))?
        .with_journal(journal)
        .with_pools(pools);
    let result = runner.run_prepared(benchmark.as_ref(), dataset).await;
    if deletes_spaces(config) {
        for line in runner.release_spaces().await.lines() {
            eprintln!("{}", config.redactor().text(&line));
        }
    }
    result.map_err(|error| format!("eval run failed: {error}"))
}

/// Whether the run deletes the spaces it created once it ends, whether it
/// succeeded or failed. An interrupted run keeps them so it can resume.
fn deletes_spaces(config: &RunConfig) -> bool {
    matches!(config.target(), RunTarget::Fresh(fresh) if fresh.deletes_spaces())
}

/// Select the dataset on a blocking worker, inside the caller's span.
async fn prepare_dataset(
    benchmark: &Arc<dyn Benchmark>,
    config: &RunSettings,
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
