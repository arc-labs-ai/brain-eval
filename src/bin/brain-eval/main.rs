//! `brain-eval` — run a benchmark against a live `brain-server`.
//!
//! ```text
//! brain-eval smoke                       # zero-config Recall@1 canary
//! brain-eval smoke --endpoint 127.0.0.1:9090
//! brain-eval dmr                         # file-backed; see BRAIN_EVAL_DATASETS_DIR
//! brain-eval longmemeval-s
//! brain-eval locomo
//! ```
//!
//! Env vars (parsed by [`RunConfig::from_env`]) still apply:
//! `BRAIN_EVAL_ENDPOINT`, `BRAIN_EVAL_MAX_QUESTIONS`, `BRAIN_EVAL_TOP_K`,
//! `BRAIN_EVAL_OUTPUT_DIR`, `BRAIN_EVAL_FORMATS`. An explicit
//! `--endpoint` flag overrides `BRAIN_EVAL_ENDPOINT`.

mod args;
mod commands;
mod console;
mod lanes;
mod meta_judge;
mod run;
mod run_args;
mod run_config;

use std::net::SocketAddr;
use std::process::ExitCode;
use std::sync::Arc;

use brain_eval::bench::core::benchmark::{Benchmark, EvalError};
use brain_eval::bench::datasets::{
    beam::BeamBenchmark, dmr::DmrBenchmark, lexical_stress::LexicalStressBenchmark,
    locomo::LocomoBenchmark, longmemeval::LongMemEvalS,
    paraphrase_stress::ParaphraseStressBenchmark, rule_execution::RuleExecutionBenchmark,
    smoke::SmokeBenchmark, supersession_stress::SupersessionStressBenchmark,
};
use brain_eval::bench::report::{
    beam_competitor_baselines, dmr_competitor_baselines, lexical_stress_competitor_baselines,
    locomo_competitor_baselines, longmemeval_s_competitor_baselines,
    paraphrase_stress_competitor_baselines, rule_execution_competitor_baselines,
    smoke_competitor_baselines, supersession_stress_competitor_baselines, CompetitorBaselines,
};
use brain_eval::bench::{EvalRunner, RunConfig};

use crate::args::{
    parse_bool_flag, parse_endpoint_flag, parse_only_conversation_flag, resolve_endpoint,
};
use crate::commands::{
    acceptance_cmd, matrix_cmd, namespace_wide_cmd, probe_cmd, reclaim_latency_cmd, soak_cmd,
    summary_cmd,
};
use crate::console::{print_cost_preface, print_summary, print_usage};
use crate::meta_judge::meta_judge_cmd;

pub const DEFAULT_ENDPOINT: &str = "127.0.0.1:9090";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    dispatch(&args)
}

fn dispatch(args: &[String]) -> ExitCode {
    let plan = match args {
        [command, input @ ..] if command == "run" => {
            if matches!(input, [flag] if matches!(flag.as_str(), "--help" | "-h")) {
                print!("{}", run_args::RUN_USAGE);
                return ExitCode::SUCCESS;
            }
            match run_config::resolve(input) {
                Ok(plan) if plan.offline() => {
                    println!("{}", plan.safe_projection());
                    return ExitCode::SUCCESS;
                }
                Ok(plan) => Some(plan),
                Err(error) => {
                    eprintln!("error: {error}\nSee brain-eval run --help.");
                    return ExitCode::from(2);
                }
            }
        }
        _ => None,
    };

    init_tracing();

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("error: failed to build tokio runtime: {e}");
            return ExitCode::from(1);
        }
    };
    let status = match plan {
        Some(plan) => rt.block_on(run::run_command(plan)),
        None => rt.block_on(dispatch_async(args)),
    };
    if status == ExitCode::from(130) {
        rt.shutdown_background();
    }
    status
}

/// Install the tracing subscriber. Without this, every `tracing::warn!`/
/// `info!`/`debug!` call in the library is silently dropped by the
/// default no-op dispatcher — this is the one place that turns those
/// calls into actual diagnostics. Writes to stderr so it never interleaves
/// with the report output on stdout. `RUST_LOG` controls verbosity
/// (defaults to `info` when unset or invalid).
fn init_tracing() {
    use tracing_subscriber::{fmt, EnvFilter};

    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();
}

/// A subcommand that is not a dataset benchmark.
///
/// Split out of [`dispatch_async`]'s dispatch so the name → command mapping is a
/// unit-testable function rather than a `match` arm reachable only by running
/// the whole binary. A command that is wired but unreachable (the state
/// `meta-judge` was in: implemented, re-exported, and callable from nowhere)
/// is the failure this guards against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SystemCommand {
    /// Stage-by-stage want-vs-got probe.
    Probe,
    /// v1.0 acceptance suite.
    Acceptance,
    /// Open-loop recall/encode latency during reclamation.
    ReclaimLatency,
    /// Sustained-workload soak.
    Soak,
    /// Offline dataset matrix.
    Matrix,
    /// Cross-space recall scope check.
    NamespaceWide,
    /// Recompute metrics from a streamed partial-results file.
    Summary,
    /// Meta-evaluate a judge against a gold label set.
    MetaJudge,
    /// Retrieval-only per-lane measurement over an ingested space.
    Lanes,
}

/// Classify a subcommand name. `None` ⇒ treat it as a benchmark name.
fn system_command(name: &str) -> Option<SystemCommand> {
    Some(match name {
        "probe" => SystemCommand::Probe,
        "acceptance" => SystemCommand::Acceptance,
        "soak" => SystemCommand::Soak,
        "reclaim-latency" => SystemCommand::ReclaimLatency,
        "matrix" | "dataset-matrix" => SystemCommand::Matrix,
        "namespace-wide" | "nswide" => SystemCommand::NamespaceWide,
        "summary" | "report" => SystemCommand::Summary,
        "meta-judge" | "judge-meta" => SystemCommand::MetaJudge,
        "lanes" => SystemCommand::Lanes,
        _ => return None,
    })
}

/// Resolve a benchmark name to its implementation and its competitor table.
/// `None` ⇒ no such benchmark.
///
/// Split out of [`dispatch_async`]'s dispatch for the same reason
/// [`system_command`] was: every name [`print_usage`] advertises has to
/// resolve here, and a cross-check can only assert that against a function.
fn resolve_benchmark(name: &str) -> Option<(Box<dyn Benchmark>, CompetitorBaselines)> {
    Some(match name {
        "smoke" => (Box::new(SmokeBenchmark), smoke_competitor_baselines),
        "lexical-stress" => (
            Box::new(LexicalStressBenchmark),
            lexical_stress_competitor_baselines,
        ),
        "paraphrase-stress" => (
            Box::new(ParaphraseStressBenchmark),
            paraphrase_stress_competitor_baselines,
        ),
        "supersession-stress" => (
            Box::new(SupersessionStressBenchmark),
            supersession_stress_competitor_baselines,
        ),
        "rule-execution" => (
            Box::new(RuleExecutionBenchmark),
            rule_execution_competitor_baselines,
        ),
        "dmr" => (Box::new(DmrBenchmark), dmr_competitor_baselines),
        "longmemeval-s" | "longmemeval" | "lme" => {
            (Box::new(LongMemEvalS), longmemeval_s_competitor_baselines)
        }
        "locomo" => (Box::new(LocomoBenchmark), locomo_competitor_baselines),
        // `beam/beam-100K.jsonl` is produced by `scripts/convert-beam.py` and
        // not by `scripts/fetch-datasets.sh`, so `load` fails naming that
        // path wherever nobody has run the converter.
        "beam" => (Box::new(BeamBenchmark), beam_competitor_baselines),
        _ => return None,
    })
}

async fn dispatch_async(args: &[String]) -> ExitCode {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        println!("{}", commands::reclaim_usage());
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        "--version" | "-V" if args.len() == 1 => {
            println!("brain-eval {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        _ => {}
    }

    let benchmark_name = args[0].as_str();
    let endpoint_override = parse_endpoint_flag(&args[1..]);

    // System / offline commands that don't run a dataset eval.
    match system_command(benchmark_name) {
        Some(SystemCommand::ReclaimLatency) => return reclaim_latency_cmd(&args[1..]).await,
        Some(SystemCommand::Probe) => {
            // `probe` alone → single controlled pair; `probe <benchmark>` →
            // staged per-stage run over that benchmark.
            let staged = args.get(1).filter(|a| !a.starts_with("--")).cloned();
            // Connect to a running server by default (the `just docker-serve`
            // Brain on the persistent `brain-data` volume, at DEFAULT_ENDPOINT
            // 127.0.0.1:9090, or `--endpoint` / BRAIN_EVAL_ENDPOINT). Spinning
            // up a throwaway `brain:latest` container writes to an anonymous
            // volume that vanishes on teardown, so it is now opt-in only —
            // `--self-boot` or BRAIN_EVAL_SELF_BOOT=1 — never the default.
            let self_boot = parse_bool_flag(&args[1..], "--self-boot")
                || matches!(
                    std::env::var("BRAIN_EVAL_SELF_BOOT").ok().as_deref(),
                    Some("1" | "true" | "yes" | "on")
                );
            let external_endpoint = if self_boot {
                None
            } else {
                Some(resolve_endpoint(endpoint_override))
            };
            return probe_cmd(staged.as_deref(), external_endpoint).await;
        }
        Some(SystemCommand::Acceptance) => {
            let full =
                parse_bool_flag(&args[1..], "--full") || parse_bool_flag(&args[1..], "--scale");
            return acceptance_cmd(resolve_endpoint(endpoint_override), full).await;
        }
        Some(SystemCommand::Soak) => {
            // Same flag as `acceptance`: `--full` selects the
            // reference-hardware config rather than the dev-box smoke.
            let reference =
                parse_bool_flag(&args[1..], "--full") || parse_bool_flag(&args[1..], "--reference");
            return soak_cmd(resolve_endpoint(endpoint_override), reference).await;
        }
        Some(SystemCommand::Matrix) => return matrix_cmd(),
        Some(SystemCommand::NamespaceWide) => {
            return namespace_wide_cmd(resolve_endpoint(endpoint_override)).await
        }
        // Recompute a full report from a streamed partial-results file —
        // recovers metrics from a run that was interrupted mid-flight.
        Some(SystemCommand::Summary) => return summary_cmd(&args[1..]),
        // Measure the judge itself against human labels. No server, no
        // dataset — just a gold file and the judge under test.
        Some(SystemCommand::MetaJudge) => return meta_judge_cmd(&args[1..]).await,
        Some(SystemCommand::Lanes) => {
            return lanes::lanes_cmd(&args[1..], resolve_endpoint(endpoint_override)).await
        }
        None => {}
    }

    // Resolve the benchmark + its competitor table.
    let (benchmark, competitors) = match resolve_benchmark(benchmark_name) {
        Some(pair) => pair,
        None => {
            eprintln!("error: unknown benchmark '{benchmark_name}'");
            print_usage();
            println!("{}", commands::reclaim_usage());
            return ExitCode::from(2);
        }
    };

    // Build config: env first, then apply the --endpoint override.
    let default_endpoint: SocketAddr = match DEFAULT_ENDPOINT.parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: bad default endpoint: {e}");
            return ExitCode::from(1);
        }
    };
    let mut config = match RunConfig::from_env(default_endpoint) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: bad BRAIN_EVAL_ENDPOINT: {e}");
            return ExitCode::from(1);
        }
    };
    if let Some(ep) = endpoint_override {
        config.endpoint = ep;
    }
    // `--only-conversation <id>` / `--verify-memory-list` override the
    // env-derived config, so the flag wins over BRAIN_EVAL_*.
    if let Some(id) = parse_only_conversation_flag(&args[1..]) {
        config.only_conversation = Some(id);
    }
    if parse_bool_flag(&args[1..], "--verify-memory-list") {
        config.verify_memory_list = true;
    }

    let runner = EvalRunner::new(config.clone(), competitors);
    if let Err(error) = runner.check_scoring_configuration() {
        eprintln!("error: {error}");
        return ExitCode::from(1);
    }
    let benchmark: Arc<dyn Benchmark> = Arc::from(benchmark);
    let dataset = match run::prepare_dataset(&benchmark, &config).await {
        Ok(dataset) => dataset,
        Err(EvalError::NotAResult(message)) => return not_a_result_exit(&message),
        Err(error) => {
            eprintln!("error: dataset selection failed: {error}");
            return ExitCode::from(1);
        }
    };

    println!(
        "brain-eval :: {} ({})",
        benchmark.display_name(),
        benchmark.id()
    );
    println!("  endpoint : {}", config.endpoint);
    // Which directory answered, and whether anything selected it — the run
    // reports its corpus before it reports a number.
    if let Some(path) = dataset.datasets_path() {
        println!("  datasets : {}", path.display());
    }
    print_cost_preface(&dataset, &config);
    println!();

    match runner.run_prepared(benchmark.as_ref(), &dataset).await {
        Ok(report) => {
            print_summary(&report);
            let all_ingests_failed = report.meta.task_completeness.ingest_failed_conversations > 0
                && report.meta.task_completeness.failed == report.meta.instance_count;
            if all_ingests_failed {
                not_a_result_exit(
                    "every conversation ingest failed; accuracy is unavailable and the run is not a result",
                )
            } else if report.is_unstable() {
                eprintln!("error: stability gate failed; unstable figures must not be quoted");
                ExitCode::from(1)
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(EvalError::NotAResult(message)) => not_a_result_exit(&message),
        Err(e) => {
            eprintln!("error: eval run failed: {e}");
            ExitCode::from(1)
        }
    }
}

/// Report a run that completed its control flow but cannot yield a benchmark
/// result, using the same non-zero exit path for every such precondition.
pub fn not_a_result_exit(message: &str) -> ExitCode {
    eprintln!("error: {message}");
    ExitCode::from(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_benchmark_non_scoring_modes_ignore_model_environment() {
        use std::process::Command;

        const CASE: &str = "BRAIN_EVAL_CLI_NON_SCORING_TEST_CASE";
        const TEST: &str = "tests::bare_benchmark_non_scoring_modes_ignore_model_environment";
        const INVALID: &str = "gpt-5-private-model-marker";
        if let Ok(mode) = std::env::var(CASE) {
            let mut args = vec![
                "smoke",
                "--endpoint",
                "127.0.0.1:0",
                "--only-conversation",
                "missing-conversation-for-scoring-policy-test",
            ];
            if mode == "memory-list" {
                args.push("--verify-memory-list");
            }
            let args = args.into_iter().map(str::to_owned).collect::<Vec<_>>();
            assert_eq!(super::dispatch(&args), ExitCode::from(1));
            return;
        }

        for mode in ["retrieval-only", "memory-list"] {
            for use_overrides in [true, false] {
                let mut command = Command::new(std::env::current_exe().unwrap());
                command
                    .args(["--exact", TEST, "--nocapture"])
                    .env_clear()
                    .env(CASE, mode)
                    .env("BRAIN__LLM__MODEL", INVALID);
                if mode == "retrieval-only" {
                    command.env("BRAIN_EVAL_RETRIEVAL_ONLY", "1");
                }
                if use_overrides {
                    command
                        .env("BRAIN_EVAL_JUDGE_MODEL", INVALID)
                        .env("BRAIN_EVAL_SYNTH_MODEL", INVALID);
                }
                let output = command.output().unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(output.status.success() && stdout.contains("1 passed"));
                assert!(stderr.contains("no questions selected from"), "{mode}");
                assert!(!stderr.contains("Eval requires a GPT-6 OpenAI model ID"));
                assert!(!stderr.contains(INVALID) && !stdout.contains(INVALID));
                assert!(!stdout.contains("brain-eval ::"));
            }
        }
    }

    #[test]
    fn run_args_reject_invalid_models_before_work() {
        use std::process::Command;

        const CASE: &str = "BRAIN_EVAL_CLI_POLICY_TEST_CASE";
        const TEST: &str = "tests::run_args_reject_invalid_models_before_work";
        const INVALID: &str = "gpt-5-private-model-marker";
        if let Ok(case) = std::env::var(CASE) {
            let args: &[&str] = match case.as_str() {
                "run-judge" | "run-synth" => &[
                    "run",
                    "smoke",
                    "--dry-run",
                    "--endpoint",
                    "127.0.0.1:9090",
                    "--namespace",
                    "eval",
                    "--service-space-id",
                    "00000000-0000-0000-0000-000000000001",
                    "--data-token-env",
                    "BRAIN_EVAL_TEST_DATA_TOKEN",
                    "--retrieval-only",
                    if case == "run-judge" {
                        "--judge-model=gpt-5-private-model-marker"
                    } else {
                        "--synth-model=gpt-5-private-model-marker"
                    },
                ],
                "benchmark" => &["smoke", "--endpoint", "127.0.0.1:0"],
                "probe-self-boot" => &["probe", "smoke", "--self-boot"],
                "probe-endpoint" => &["probe", "smoke", "--endpoint", "127.0.0.1:0"],
                "meta-judge" => &["meta-judge", "missing-gold-for-policy-test.jsonl"],
                _ => panic!("unknown test case"),
            };
            let args = args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>();
            let status = if case.starts_with("run-") { 2 } else { 1 };
            assert_eq!(super::dispatch(&args), ExitCode::from(status));
            return;
        }

        for (case, judge, synth) in [
            ("run-judge", "gpt-6.2-sol", "gpt-6.2-sol"),
            ("run-synth", "gpt-6.2-sol", "gpt-6.2-sol"),
            ("benchmark", INVALID, "gpt-6.2-sol"),
            ("benchmark", "gpt-6.2-sol", INVALID),
            ("probe-self-boot", INVALID, "gpt-6.2-sol"),
            ("probe-endpoint", INVALID, "gpt-6.2-sol"),
            ("meta-judge", INVALID, "gpt-6.2-sol"),
        ] {
            let output = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", TEST, "--nocapture"])
                .env_clear()
                .env(CASE, case)
                .env("BRAIN_EVAL_TEST_DATA_TOKEN", "fixture-token")
                .env("BRAIN_EVAL_JUDGE_MODEL", judge)
                .env("BRAIN_EVAL_SYNTH_MODEL", synth)
                .env("PATH", "")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{case}"
            );
            assert!(
                stderr.contains("Eval requires a GPT-6 OpenAI model ID"),
                "{case}"
            );
            if case.starts_with("probe-") {
                assert!(
                    stderr.contains("error: probe judge configuration:"),
                    "{case}"
                );
            }
            assert!(
                !stderr.contains(INVALID) && !stdout.contains(INVALID),
                "{case}"
            );
            assert!(!stdout.contains("brain-eval "), "{case}");
        }
    }

    #[test]
    fn meta_judge_is_dispatched_and_benchmarks_are_not_system_commands() {
        // The gap this closes: the meta-judge machinery existed and no name
        // reached it.
        assert_eq!(system_command("meta-judge"), Some(SystemCommand::MetaJudge));
        assert_eq!(system_command("judge-meta"), Some(SystemCommand::MetaJudge));
        // The pre-existing system commands still classify the same way.
        assert_eq!(system_command("probe"), Some(SystemCommand::Probe));
        assert_eq!(
            system_command("acceptance"),
            Some(SystemCommand::Acceptance)
        );
        assert_eq!(system_command("soak"), Some(SystemCommand::Soak));
        assert_eq!(system_command("matrix"), Some(SystemCommand::Matrix));
        assert_eq!(
            system_command("dataset-matrix"),
            Some(SystemCommand::Matrix)
        );
        assert_eq!(
            system_command("namespace-wide"),
            Some(SystemCommand::NamespaceWide)
        );
        assert_eq!(system_command("nswide"), Some(SystemCommand::NamespaceWide));
        assert_eq!(system_command("summary"), Some(SystemCommand::Summary));
        assert_eq!(system_command("report"), Some(SystemCommand::Summary));
        assert_eq!(system_command("lanes"), Some(SystemCommand::Lanes));
        // A dataset benchmark must fall through to the benchmark table.
        assert_eq!(system_command("locomo"), None);
        assert_eq!(system_command("smoke"), None);
        assert_eq!(system_command("meta"), None);
    }

    #[test]
    fn every_advertised_benchmark_resolves_to_an_implementation() {
        use crate::console::{advertised_benchmarks, USAGE};

        // The gap this closes: `beam` was printed under `benchmarks:` and
        // appeared in no dispatch, so the one command the help text promised
        // exited 2.
        for name in advertised_benchmarks(USAGE) {
            assert!(
                resolve_benchmark(name).is_some(),
                "usage advertises benchmark '{name}', which the dispatch does not resolve: \
                 `brain-eval {name}` exits 2 with \"unknown benchmark\""
            );
            // A benchmark name must not also classify as a system command;
            // system commands are dispatched first and the table is never
            // reached.
            assert_eq!(
                system_command(name),
                None,
                "'{name}' is advertised as a benchmark but dispatches as a system command"
            );
        }
        assert!(resolve_benchmark("beam").is_some());
        assert!(resolve_benchmark("no-such-benchmark").is_none());
    }

    /// `beam` was dispatched with `smoke_competitor_baselines`. Both tables
    /// are empty, so nothing in a report moved — but the two are empty for
    /// unrelated reasons, and the one the dispatch cited was the wrong one:
    /// the smoke corpus is Brain's own synthetic canary, while BEAM is a
    /// published benchmark whose published figures are simply not traceable.
    /// Every other file-backed dataset names its own table, and that name is
    /// where the reason lives.
    #[test]
    fn beam_dispatches_its_own_competitor_table() {
        let (_, beam) = resolve_benchmark("beam").expect("beam resolves");
        assert!(
            std::ptr::fn_addr_eq(beam, beam_competitor_baselines as CompetitorBaselines),
            "`beam` must dispatch beam_competitor_baselines"
        );
        assert!(
            !std::ptr::fn_addr_eq(beam, smoke_competitor_baselines as CompetitorBaselines),
            "`beam` is borrowing the smoke corpus's competitor table, and with it the \
             rationale that the corpus is Brain's own fixture"
        );
        assert!(beam().is_empty(), "no BEAM figure here is traceable");
    }

    /// `rule-execution` was dispatched with `smoke_competitor_baselines` too.
    /// Both tables are empty, so nothing in a report moved — but the smoke
    /// table's doc names the smoke corpus, and rule-execution is a different
    /// fixture with a different reason for having no published number.
    #[test]
    fn rule_execution_dispatches_its_own_competitor_table() {
        let (_, rules) = resolve_benchmark("rule-execution").expect("rule-execution resolves");
        assert!(
            std::ptr::fn_addr_eq(
                rules,
                rule_execution_competitor_baselines as CompetitorBaselines
            ),
            "`rule-execution` must dispatch rule_execution_competitor_baselines"
        );
        assert!(
            !std::ptr::fn_addr_eq(rules, smoke_competitor_baselines as CompetitorBaselines),
            "`rule-execution` is borrowing the smoke corpus's competitor table, and with it \
             the rationale that the corpus is Brain's own smoke fixture"
        );
        assert!(
            rules().is_empty(),
            "a compiled-in fixture has no published number"
        );
    }
}

#[cfg(test)]
mod integration_routing_tests {
    use super::*;

    #[test]
    fn command_routing_reclaim_and_beam_keep_separate_paths() {
        assert_eq!(
            system_command("reclaim-latency"),
            Some(SystemCommand::ReclaimLatency)
        );
        assert_eq!(system_command("beam"), None);
        assert!(resolve_benchmark("beam").is_some());
        assert!(commands::reclaim_usage().contains("--recall-space"));
        assert!(commands::reclaim_usage().contains("--max-p99-ratio 1.2"));
    }
}
