//! Plan and execute a bounded eval with either an owned or external server.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use brain_eval::bench::config::EvalArm;
use brain_eval::bench::core::benchmark::{Benchmark, EvalError};
use brain_eval::bench::report::shape::RepetitionBlockReason;
use brain_eval::bench::report::{BenchmarkReport, CompetitorBaselines};
use brain_eval::bench::runner::PreparedDataset;
use brain_eval::bench::{EvalRunner, RunConfig};
use brain_eval::client::auth::DEFAULT_NAMESPACE;
use brain_eval::client::server::{DockerProviderBinding, DockerServerOpts, ServerHandle};
use brain_eval::client::Secret;

use super::console::{print_cost_preface, print_summary};
use super::resolve_benchmark;
use super::run_args::{ExternalArgs, LocalArgs, RunArgs, RunTarget, RUN_USAGE};

pub async fn run_command(input: &[String]) -> ExitCode {
    if input.len() == 1 && matches!(input[0].as_str(), "--help" | "-h") {
        print!("{RUN_USAGE}");
        return ExitCode::SUCCESS;
    }
    let args = match RunArgs::parse(input) {
        Ok(args) => args,
        Err(error) => {
            eprintln!("error: {error}\nSee brain-eval run --help.");
            return ExitCode::from(2);
        }
    };
    let Some((benchmark, competitors)) = resolve_benchmark(args.benchmark()) else {
        eprintln!("error: unknown benchmark\nSee brain-eval run --help.");
        return ExitCode::from(2);
    };
    match execute(&args, Arc::from(benchmark), competitors).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(RunError::Interrupted) => {
            eprintln!("eval interrupted");
            ExitCode::from(130)
        }
        Err(RunError::Failed(message)) => {
            eprintln!("error: {message}");
            ExitCode::from(1)
        }
    }
}

#[derive(Debug, thiserror::Error)]
enum RunError {
    #[error("eval interrupted")]
    Interrupted,
    #[error("{0}")]
    Failed(String),
}

impl From<String> for RunError {
    fn from(message: String) -> Self {
        Self::Failed(message)
    }
}

async fn execute(
    args: &RunArgs,
    benchmark: Arc<dyn Benchmark>,
    competitors: CompetitorBaselines,
) -> Result<(), RunError> {
    let endpoint = match args.target() {
        RunTarget::External(external) => external.endpoint(),
        RunTarget::Local(_) => SocketAddr::from(([127, 0, 0, 1], 0)),
    };
    let mut config = RunConfig::default_for(endpoint)
        .requiring_write_drain()
        .with_question_window(args.question_ids().map(<[String]>::to_vec), args.offset());
    config.max_questions = args.max_questions();
    config.max_results = args.top_k();
    config.only_conversation = args.only_conversation().map(str::to_owned);
    config.question_types = args.question_types().map(<[String]>::to_vec);
    config.repetitions = args.repetitions();
    config.concurrency = args.concurrency();
    config.arms = vec![EvalArm::Measured];
    config.retrieval_only = args.retrieval_only();
    config.output_dir = args
        .output_dir()
        .map_or_else(|| PathBuf::from("eval-reports"), PathBuf::from);

    if benchmark.requires_datasets_dir() {
        if let Some(path) = args.datasets_dir() {
            config = config.with_datasets_dir(path.to_path_buf());
        }
    }
    let dataset = prepare_dataset(&benchmark, &config)
        .await
        .map_err(|error| format!("dataset selection failed: {error}"))?;
    println!(
        "brain-eval {} ({})",
        benchmark.display_name(),
        benchmark.id()
    );
    match args.target() {
        RunTarget::Local(local) => {
            println!(
                "  server     local Docker, brain:{}",
                local.image_tag().unwrap_or("latest")
            );
        }
        RunTarget::External(external) => println!("  server     {}", external.endpoint()),
    }
    if let Some(path) = dataset.datasets_path() {
        println!("  datasets   {}", path.display());
    }
    println!("  reports    {}", config.output_dir.display());
    print_cost_preface(&dataset, &config);
    if args.dry_run() {
        return Ok(());
    }

    match args.target() {
        RunTarget::Local(local) => {
            let binding = provider_binding(local)?;
            let mut opts = DockerServerOpts {
                container_name: format!("brain-eval-{}", uuid::Uuid::now_v7().simple()),
                data_port: 0,
                admin_port: 0,
                metrics_port: 0,
                ..DockerServerOpts::default()
            };
            if let Some(image_tag) = local.image_tag() {
                opts.image_tag = image_tag.to_owned();
            }
            if let Some(models_volume) = local.models_volume() {
                opts.models_volume = models_volume.to_owned();
            }
            let namespace = args.namespace().unwrap_or(DEFAULT_NAMESPACE).to_owned();
            let mut start =
                std::pin::pin!(ServerHandle::start_bound_docker(opts, binding, namespace));
            let server = tokio::select! {
                result = &mut start => result.map_err(|error| format!("could not start the local server: {error}"))?,
                result = tokio::signal::ctrl_c() => {
                    result.map_err(|error| format!("could not listen for interrupts: {error}"))?;
                    if let Ok(server) = start.await {
                        server.stop().await;
                    }
                    return Err(RunError::Interrupted);
                }
            };
            println!("  listening  {}", server.endpoint());
            let result = run_benchmark(
                config.with_server(&server),
                benchmark.as_ref(),
                competitors,
                &dataset,
            )
            .await;
            let stopped = server.stop_graceful().await;
            if !stopped {
                eprintln!("error: local server stop or removal failed");
                result?;
                return Err("local server teardown failed".to_owned().into());
            }
            result
        }
        RunTarget::External(external) => {
            let config = external_config(config, external, args.namespace())?;
            run_benchmark(config, benchmark.as_ref(), competitors, &dataset).await
        }
    }
}

pub async fn prepare_dataset(
    benchmark: &Arc<dyn Benchmark>,
    config: &RunConfig,
) -> Result<PreparedDataset, EvalError> {
    let benchmark = Arc::clone(benchmark);
    let config = config.clone();
    tokio::task::spawn_blocking(move || PreparedDataset::load(benchmark.as_ref(), &config))
        .await
        .map_err(|error| EvalError::Pipeline(format!("dataset selection worker failed: {error}")))?
}

fn provider_binding(args: &LocalArgs) -> Result<DockerProviderBinding, RunError> {
    DockerProviderBinding::from_env(
        args.embed_key_env(),
        args.llm_key_env(),
        args.llm_model(),
        args.embedding_base_url(),
        args.llm_base_url(),
    )
    .map_err(|error| RunError::Failed(error.to_string()))
}

fn external_config(
    config: RunConfig,
    args: &ExternalArgs,
    namespace: Option<&str>,
) -> Result<RunConfig, RunError> {
    let name = args.admin_key_env();
    let secret = std::env::var(name)
        .ok()
        .filter(|value| !value.trim().is_empty() && value.trim() == value)
        .map(Secret::new)
        .ok_or_else(|| format!("set {name} to the external server's admin token"))?;
    let mut config = config.with_server(&ServerHandle::external(args.endpoint()));
    config.admin_secret = Some(secret);
    if let Some(port) = args.admin_port() {
        config.admin_port = port;
    }
    if let Some(port) = args.metrics_port() {
        config = config.with_drain_metrics_port(port);
    }
    if let Some(namespace) = namespace {
        config.namespace = namespace.to_owned();
    }
    Ok(config)
}

async fn run_benchmark(
    config: RunConfig,
    benchmark: &dyn Benchmark,
    competitors: CompetitorBaselines,
    dataset: &PreparedDataset,
) -> Result<(), RunError> {
    let retrieval_only = config.retrieval_only;
    let runner = EvalRunner::new(config, competitors);
    let report = tokio::select! {
        result = runner.run_prepared(benchmark, dataset) => result.map_err(|error| format!("eval run failed: {error}"))?,
        result = tokio::signal::ctrl_c() => {
            result.map_err(|error| format!("could not listen for interrupts: {error}"))?;
            return Err(RunError::Interrupted);
        }
    };
    print_summary(&report);
    verify_run(&report, dataset.instances().len(), retrieval_only).map_err(RunError::Failed)
}

fn verify_run(
    report: &BenchmarkReport,
    expected: usize,
    retrieval_only: bool,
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
    if !report.drain.as_ref().is_some_and(|drain| drain.flushed) {
        return Err("the write pipeline did not settle; see the report".into());
    }
    if completion.incomplete_derivation != 0 {
        return Err("write derivation did not complete; see the report".into());
    }
    if let Some(blocker) = completion.repetition_evidence().and_then(|evidence| {
        evidence
            .blockers()
            .iter()
            .find(|blocker| execution_failed(blocker.reason()))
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

fn execution_failed(reason: &RepetitionBlockReason) -> bool {
    matches!(
        reason,
        RepetitionBlockReason::FailedTasks { .. }
            | RepetitionBlockReason::MissingTasks { .. }
            | RepetitionBlockReason::DuplicatedTasks { .. }
            | RepetitionBlockReason::FailedIngest { .. }
            | RepetitionBlockReason::IncompleteDerivation { .. }
            | RepetitionBlockReason::UnsettledDrain { .. }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn dry_run_requires_no_provider_keys() {
        let args = [
            "smoke",
            "--dry-run",
            "--embed-key-env",
            "BRAIN_EVAL_TEST_UNUSED_EMBED_KEY",
            "--llm-key-env",
            "BRAIN_EVAL_TEST_UNUSED_LLM_KEY",
        ]
        .map(str::to_owned);
        assert_eq!(run_command(&args).await, ExitCode::SUCCESS);
    }

    #[tokio::test]
    async fn dry_run_fails_when_the_selection_is_empty() {
        let args = ["smoke", "--dry-run", "--only-conversation", "no-such-id"].map(str::to_owned);
        assert_eq!(run_command(&args).await, ExitCode::from(1));
    }

    #[test]
    fn repetition_execution_failures_are_distinct_from_comparability() {
        assert!(execution_failed(&RepetitionBlockReason::FailedTasks {
            count: 1
        }));
        assert!(execution_failed(&RepetitionBlockReason::UnsettledDrain {
            verdict: None
        }));
        assert!(!execution_failed(&RepetitionBlockReason::UnobservedBuild));
    }
}
