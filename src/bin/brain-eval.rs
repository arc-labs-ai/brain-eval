//! `brain-eval` — run a benchmark against a live `brain-server`.
//!
//! ```text
//! brain-eval smoke                       # zero-config Recall@1 canary
//! brain-eval smoke --endpoint 127.0.0.1:9090
//! brain-eval dmr                         # needs BRAIN_EVAL_DATASETS_DIR
//! brain-eval longmemeval-s
//! brain-eval locomo
//! ```
//!
//! Env vars (parsed by [`RunConfig::from_env`]) still apply:
//! `BRAIN_EVAL_ENDPOINT`, `BRAIN_EVAL_MAX_QUESTIONS`, `BRAIN_EVAL_TOP_K`,
//! `BRAIN_EVAL_OUTPUT_DIR`, `BRAIN_EVAL_FORMATS`. An explicit
//! `--endpoint` flag overrides `BRAIN_EVAL_ENDPOINT`.

use std::net::SocketAddr;
use std::process::ExitCode;

use brain_eval::bench::config::{
    estimate_ingest_minutes, MEASURED_INGEST_THROUGHPUT_MEMORIES_PER_MINUTE,
};
use brain_eval::bench::core::benchmark::{Benchmark, EvalError};
use brain_eval::bench::core::instance::EvalInstance;
use brain_eval::bench::datasets::{
    beam::BeamBenchmark, dmr::DmrBenchmark, lexical_stress::LexicalStressBenchmark,
    locomo::LocomoBenchmark, longmemeval::LongMemEvalS,
    paraphrase_stress::ParaphraseStressBenchmark, rule_execution::RuleExecutionBenchmark,
    smoke::SmokeBenchmark, supersession_stress::SupersessionStressBenchmark,
};
use brain_eval::bench::report::{
    dmr_competitor_baselines, lexical_stress_competitor_baselines, locomo_competitor_baselines,
    longmemeval_s_competitor_baselines, paraphrase_stress_competitor_baselines,
    smoke_competitor_baselines, supersession_stress_competitor_baselines, CompetitorBaselines,
};
use brain_eval::bench::{datasets_dir, EvalRunner, RunConfig};
use brain_eval::blackbox::acceptance::{run_acceptance, AcceptanceConfig};
use brain_eval::blackbox::soak::{run_soak, SoakConfig};

const DEFAULT_ENDPOINT: &str = "127.0.0.1:9090";

fn main() -> ExitCode {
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
    rt.block_on(async_main())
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
/// Split out of [`async_main`]'s dispatch so the name → command mapping is a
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
}

/// Classify a subcommand name. `None` ⇒ treat it as a benchmark name.
fn system_command(name: &str) -> Option<SystemCommand> {
    Some(match name {
        "probe" => SystemCommand::Probe,
        "acceptance" => SystemCommand::Acceptance,
        "soak" => SystemCommand::Soak,
        "matrix" | "dataset-matrix" => SystemCommand::Matrix,
        "namespace-wide" | "nswide" => SystemCommand::NamespaceWide,
        "summary" | "report" => SystemCommand::Summary,
        "meta-judge" | "judge-meta" => SystemCommand::MetaJudge,
        _ => return None,
    })
}

async fn async_main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return ExitCode::SUCCESS;
    }

    let benchmark_name = args[0].as_str();
    let endpoint_override = parse_endpoint_flag(&args[1..]);

    // System / offline commands that don't run a dataset eval.
    match system_command(benchmark_name) {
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
        Some(SystemCommand::Soak) => return soak_cmd(resolve_endpoint(endpoint_override)).await,
        Some(SystemCommand::Matrix) => return matrix_cmd(),
        Some(SystemCommand::NamespaceWide) => {
            return brain_eval::blackbox::namespace_wide::run_namespace_wide(resolve_endpoint(
                endpoint_override,
            ))
            .await
        }
        // Recompute a full report from a streamed partial-results file —
        // recovers metrics from a run that was interrupted mid-flight.
        Some(SystemCommand::Summary) => return summary_cmd(&args[1..]),
        // Measure the judge itself against human labels. No server, no
        // dataset — just a gold file and the judge under test.
        Some(SystemCommand::MetaJudge) => return meta_judge_cmd(&args[1..]).await,
        None => {}
    }

    // Resolve the benchmark + its competitor table.
    let (benchmark, competitors): (Box<dyn Benchmark>, CompetitorBaselines) = match benchmark_name {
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
        "rule-execution" => (Box::new(RuleExecutionBenchmark), smoke_competitor_baselines),
        "dmr" => (Box::new(DmrBenchmark), dmr_competitor_baselines),
        "longmemeval-s" | "longmemeval" | "lme" => {
            (Box::new(LongMemEvalS), longmemeval_s_competitor_baselines)
        }
        "locomo" => (Box::new(LocomoBenchmark), locomo_competitor_baselines),
        other => {
            eprintln!("error: unknown benchmark '{other}'");
            print_usage();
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

    let datasets_path = if benchmark.requires_datasets_dir() {
        match datasets_dir() {
            Some(path) => path,
            None => {
                eprintln!("error: dataset directory is not configured");
                return ExitCode::from(1);
            }
        }
    } else {
        std::path::PathBuf::from(".")
    };
    let loaded_instances = match benchmark.load(&datasets_path) {
        Ok(instances) => instances,
        Err(error) => {
            eprintln!("error: dataset load failed: {error}");
            return ExitCode::from(1);
        }
    };
    let selected_instances = select_instances(&loaded_instances, &config);

    println!(
        "brain-eval :: {} ({})",
        benchmark.display_name(),
        benchmark.id()
    );
    println!("  endpoint : {}", config.endpoint);
    print_cost_preface(loaded_instances.len(), &selected_instances, &config);
    println!();

    match EvalRunner::new(config, competitors)
        .run(benchmark.as_ref())
        .await
    {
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

/// Apply the same selection order as the runner so the preflight describes
/// the resolved run rather than the unfiltered dataset.
fn select_instances(instances: &[EvalInstance], config: &RunConfig) -> Vec<EvalInstance> {
    let filtered = instances.iter().filter(|instance| {
        config
            .question_types
            .as_ref()
            .is_none_or(|types| types.iter().any(|t| t == instance.question_type.tag()))
            && config
                .only_conversation
                .as_ref()
                .is_none_or(|conversation| {
                    instance.conversation_id.as_deref() == Some(conversation.as_str())
                })
    });
    match config.max_questions {
        Some(limit) => filtered.take(limit).cloned().collect(),
        None => filtered.cloned().collect(),
    }
}

/// Print a compact, non-interactive estimate before the runner starts work.
fn print_cost_preface(full_instance_count: usize, instances: &[EvalInstance], config: &RunConfig) {
    use std::collections::BTreeMap;

    let mut conversations: BTreeMap<String, &EvalInstance> = BTreeMap::new();
    for instance in instances {
        let key = instance
            .conversation_id
            .clone()
            .unwrap_or_else(|| instance.question_id.clone());
        conversations.entry(key).or_insert(instance);
    }
    let turn_counts: Vec<usize> = conversations
        .values()
        .map(|instance| {
            instance
                .sessions
                .iter()
                .map(|session| session.turns.len())
                .sum()
        })
        .collect();
    let has_turn_information = conversations
        .values()
        .all(|instance| !instance.sessions.is_empty());
    let memories = has_turn_information.then(|| turn_counts.iter().sum::<usize>());
    let fraction = if full_instance_count == 0 {
        0.0
    } else {
        instances.len() as f64 / full_instance_count as f64 * 100.0
    };

    println!("  cost estimate:");
    println!(
        "    instances : {} / {} ({fraction:.1}% of benchmark)",
        instances.len(),
        full_instance_count
    );
    match memories {
        Some(count) => {
            let estimate = estimate_ingest_minutes(
                count,
                conversations.len(),
                config.concurrency,
            );
            match estimate {
                Some(minutes) => println!(
                    "    ingest    : {count} memories, {} conversations, wait={} — estimated {minutes:.1} min (estimate; measured ceiling {MEASURED_INGEST_THROUGHPUT_MEMORIES_PER_MINUTE:.0} memories/min)",
                    conversations.len(),
                    config.ingest_wait.id()
                ),
                None => println!(
                    "    ingest    : {count} memories, {} conversations, wait={} — duration unavailable",
                    conversations.len(),
                    config.ingest_wait.id()
                ),
            }
        }
        None => println!(
            "    ingest    : turn information unavailable, {} conversations, wait={} — duration omitted",
            conversations.len(),
            config.ingest_wait.id()
        ),
    }

    let read_multiplier = instances.len() * config.repetitions * config.arms.len();
    let llm_calls = if config.retrieval_only {
        (0, 0, 0)
    } else {
        (read_multiplier, read_multiplier, read_multiplier)
    };
    println!(
        "    read LLM  : synthesis {}, answer judge {}, support judge {}{}",
        llm_calls.0,
        llm_calls.1,
        llm_calls.2,
        if config.retrieval_only {
            " (retrieval-only)"
        } else {
            ""
        }
    );
    let full_trace = std::env::var("BRAIN_EVAL_FULL_TRACE")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false);
    println!(
        "    full trace: {}{}",
        if full_trace { "on" } else { "off" },
        if full_trace {
            " (adds server round-trips)"
        } else {
            ""
        }
    );
}

/// Report a run that completed its control flow but cannot yield a benchmark
/// result, using the same non-zero exit path for every such precondition.
fn not_a_result_exit(message: &str) -> ExitCode {
    eprintln!("error: {message}");
    ExitCode::from(1)
}

/// `brain-eval matrix` — inspect every dataset without a server or ingestion.
fn matrix_cmd() -> ExitCode {
    let datasets_dir = match resolve_datasets_dir() {
        Ok(path) => path,
        Err(error) => {
            eprintln!("error: dataset matrix failed: {error}");
            return ExitCode::from(1);
        }
    };
    match brain_eval::bench::datasets::matrix::inspect(&datasets_dir) {
        Ok(rows) => {
            print!("{}", brain_eval::bench::datasets::matrix::render(&rows));
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("error: dataset matrix failed: {error}");
            ExitCode::from(1)
        }
    }
}

fn resolve_datasets_dir() -> Result<std::path::PathBuf, String> {
    if let Some(path) = std::env::var_os("BRAIN_EVAL_DATASETS_DIR") {
        return Ok(std::path::PathBuf::from(path));
    }
    default_datasets_dir()
}

fn default_datasets_dir() -> Result<std::path::PathBuf, String> {
    let home = std::env::home_dir().ok_or_else(|| {
        "cannot determine the home directory; set BRAIN_EVAL_DATASETS_DIR".to_owned()
    })?;
    if !home.is_absolute() {
        return Err("the home directory is not absolute; set BRAIN_EVAL_DATASETS_DIR".to_owned());
    }
    Ok(home.join("brain-eval-datasets"))
}

/// Resolve the endpoint: explicit `--endpoint` flag, else
/// `BRAIN_EVAL_ENDPOINT`, else the default.
fn resolve_endpoint(override_: Option<SocketAddr>) -> SocketAddr {
    override_
        .or_else(|| {
            std::env::var("BRAIN_EVAL_ENDPOINT")
                .ok()
                .and_then(|s| s.parse().ok())
        })
        .unwrap_or_else(|| {
            DEFAULT_ENDPOINT
                .parse()
                .expect("invariant: default endpoint literal parses")
        })
}

/// `brain-eval probe` — one controlled write + one controlled read, with
/// a stage-by-stage "what we wanted vs what we got" table. The system
/// smoke test before a full eval: confirms the pipeline works end to end
/// and that the per-stage journal (`brain_debug::stage`) is wired.
/// `probe` — targets an already-running server by default (DEFAULT_ENDPOINT
/// `127.0.0.1:9090`, i.e. the `just docker-serve` Brain on the persistent
/// `brain-data` volume; override with `--endpoint` / `BRAIN_EVAL_ENDPOINT`).
/// Self-booting a throwaway `brain:latest` container (full pipeline, models
/// from the `brain-models` volume, LLM key from `BRAIN__LLM__API_KEY`, torn
/// down after) is opt-in only — `--self-boot` / `BRAIN_EVAL_SELF_BOOT=1` —
/// so a run never silently writes to an anonymous volume.
///
/// `benchmark = None` → single controlled write+read (a correctness gate).
/// `Some(name)` → staged per-stage run; the report is the deliverable, so
/// it exits 0 whatever the per-question verdicts. `BRAIN_EVAL_MAX_QUESTIONS`
/// caps it (the runner ingests a conversation before asking its questions
/// and stops at the cap). File-backed benchmarks need
/// `BRAIN_EVAL_DATASETS_DIR`.
async fn probe_cmd(benchmark: Option<&str>, external_endpoint: Option<SocketAddr>) -> ExitCode {
    use brain_eval::client::{DockerServerOpts, KeyMinter, ServerHandle};

    // Validate the benchmark name before booting anything.
    let bench: Option<Box<dyn Benchmark>> = match benchmark {
        None => None,
        Some("smoke") => Some(Box::new(SmokeBenchmark)),
        Some("locomo") => Some(Box::new(LocomoBenchmark)),
        Some("beam") => Some(Box::new(BeamBenchmark)),
        Some("longmemeval-s" | "longmemeval" | "lme") => Some(Box::new(LongMemEvalS)),
        Some("dmr") => Some(Box::new(DmrBenchmark)),
        Some(other) => {
            eprintln!(
                "probe: unknown benchmark '{other}' (supported: smoke, locomo, beam, longmemeval-s, dmr)"
            );
            return ExitCode::from(2);
        }
    };

    // Reads-only reuse: BRAIN_EVAL_REUSE_SPACE=<uuid> targets an
    // already-ingested space (skip the write). Pair with --endpoint against
    // a kept server.
    let reuse_space: Option<[u8; 16]> = std::env::var("BRAIN_EVAL_REUSE_SPACE")
        .ok()
        .and_then(|s| uuid::Uuid::parse_str(s.trim()).ok())
        .map(uuid::Uuid::into_bytes);
    // Keep a self-booted server up afterward (so a later reads-only run can
    // reuse the ingest) instead of tearing it down.
    let keep = matches!(
        std::env::var("BRAIN_EVAL_KEEP_SERVER").ok().as_deref(),
        Some("1" | "true" | "yes" | "on")
    );

    // Resolve the server: external (named) or self-boot Docker. Also the
    // metrics-plane address, used to drain the async write pipeline before
    // reading.
    let (endpoint, minter, mut handle, metrics_addr) = match external_endpoint {
        Some(ep) => {
            // Metrics plane defaults to 9091 on the same host; override with
            // BRAIN_EVAL_DRAIN_ADMIN_PORT (mirrors the dataset runner).
            let port = std::env::var("BRAIN_EVAL_DRAIN_ADMIN_PORT")
                .ok()
                .and_then(|p| p.parse::<u16>().ok())
                .unwrap_or(9091);
            let metrics = SocketAddr::new(ep.ip(), port);
            (ep, KeyMinter::from_external_env(ep), None, metrics)
        }
        None => {
            println!("brain-eval :: booting brain:latest in Docker (no --endpoint given)…");
            // Default arena (256MiB) is ample — even a 400-turn conversation
            // plus HyPE question vectors uses <10MB of arena. Keeping it small
            // leaves headroom for the embed + GLiNER models under Docker
            // Desktop's memory ceiling.
            let opts = DockerServerOpts::default();
            // The image publishes its metrics plane (9091) at 19091 on the host.
            let metrics: SocketAddr = "127.0.0.1:19091"
                .parse()
                .expect("invariant: literal metrics addr parses");
            match ServerHandle::start_docker(opts).await {
                Ok(h) => (h.endpoint(), h.key_minter(), Some(h), metrics),
                Err(e) => {
                    eprintln!("error: could not boot docker server: {e}");
                    eprintln!(
                        "  need: BRAIN__LLM__API_KEY set, the `brain:latest` image, and the `brain-models` volume"
                    );
                    return ExitCode::from(1);
                }
            }
        }
    };

    // Keep the self-booted container alive after the run when asked.
    if keep {
        if let Some(h) = handle.as_mut() {
            h.keep_alive();
        }
    }

    let is_staged = bench.is_some();
    let result = match bench {
        None => brain_eval::bench::probe::run_probe(&minter, endpoint).await,
        Some(b) => {
            let max_q = std::env::var("BRAIN_EVAL_MAX_QUESTIONS")
                .ok()
                .and_then(|s| s.parse().ok());
            brain_eval::bench::probe::staged::run_staged(
                &minter,
                endpoint,
                Some(metrics_addr),
                reuse_space,
                b.as_ref(),
                max_q,
            )
            .await
        }
    };

    // Tear down a self-booted container — unless keep_alive() was set, in
    // which case stop() is a no-op and we print how to reuse/clean it up.
    if let Some(h) = handle {
        h.stop().await;
        if keep {
            println!();
            println!("server kept for reuse (data lives only while it runs):");
            println!(
                "  reads-only re-run: BRAIN_EVAL_REUSE_SPACE=<space printed above> \\
    BRAIN_EVAL_ADMIN_SECRET=eval-admin-secret BRAIN_EVAL_ADMIN_PORT=19092 \\
    BRAIN_EVAL_DRAIN_ADMIN_PORT=19091 … probe <bench> --endpoint 127.0.0.1:18080"
            );
            println!("  stop when done:    docker rm -f brain-eval-server");
        }
    }

    match result {
        Ok(true) => ExitCode::SUCCESS,
        // Staged report is the deliverable — completing is success.
        Ok(false) if is_staged => ExitCode::SUCCESS,
        Ok(false) => {
            eprintln!("probe: FAIL — a stage did not produce the expected result");
            ExitCode::from(1)
        }
        Err(e) => {
            eprintln!("error: probe failed: {e}");
            ExitCode::from(1)
        }
    }
}

/// Select the acceptance config: `--full`/`--scale` picks the
/// reference-hardware full-scale config (1M memories, with the storage and
/// chaos gates wired on); the default is the dev-box smoke config. Split out
/// so the flag→config mapping is unit-testable without a live server.
fn acceptance_config(endpoint: SocketAddr, full: bool) -> AcceptanceConfig {
    if full {
        AcceptanceConfig::full_scale(endpoint)
    } else {
        AcceptanceConfig::smoke(endpoint)
    }
}

/// `brain-eval acceptance` — run the v1.0 acceptance suite and gate on it.
/// Correctness gates must pass everywhere; performance gates are
/// informational off reference hardware. `BRAIN_EVAL_RESTART_RECOVERY=1`
/// adds the (slower, docker-booting) restart-recovery gate. `--full`
/// (alias `--scale`) selects the reference-hardware full-scale config,
/// which additionally reaches the storage-footprint and kill-during-write
/// chaos gates — far too heavy for an emulated dev container.
async fn acceptance_cmd(endpoint: SocketAddr, full: bool) -> ExitCode {
    println!(
        "brain-eval :: v1.0 acceptance{}",
        if full { " (full-scale)" } else { "" }
    );
    println!("  endpoint : {endpoint}");
    println!();

    let mut cfg = acceptance_config(endpoint, full);
    // The env var opts smoke into the restart-recovery gate; it must not
    // turn OFF the gate that `full_scale` already enables.
    cfg.run_restart_recovery = cfg.run_restart_recovery
        || std::env::var("BRAIN_EVAL_RESTART_RECOVERY").as_deref() == Ok("1");

    let report = run_acceptance(cfg).await;
    print!("{}", report.to_text());

    if report.all_pass() {
        println!("acceptance: PASS (all gates, including performance)");
        ExitCode::SUCCESS
    } else if report.correctness_pass() {
        println!(
            "acceptance: correctness PASS; performance gates need reference \
             hardware (16c/64GB/NVMe) to be meaningful — see the report above"
        );
        ExitCode::SUCCESS
    } else {
        eprintln!("acceptance: FAIL — a correctness gate did not pass");
        ExitCode::from(1)
    }
}

/// `brain-eval soak` — sustained workload + drift sampling.
/// `BRAIN_EVAL_SOAK_SECS` sets the duration (default 5 s smoke).
async fn soak_cmd(endpoint: SocketAddr) -> ExitCode {
    let secs: u64 = std::env::var("BRAIN_EVAL_SOAK_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    println!("brain-eval :: soak ({secs}s)");
    println!("  endpoint : {endpoint}");
    println!();

    let mut cfg = SoakConfig::smoke();
    cfg.duration = std::time::Duration::from_secs(secs);

    match run_soak(endpoint, &cfg).await {
        Ok(report) => {
            print!("{}", report.to_text());
            if report.healthy() {
                ExitCode::SUCCESS
            } else {
                eprintln!("soak: FAIL — errors or recall drift detected");
                ExitCode::from(1)
            }
        }
        Err(e) => {
            eprintln!("error: soak run failed: {e}");
            ExitCode::from(1)
        }
    }
}

/// Pull `--endpoint HOST:PORT` (or `--endpoint=HOST:PORT`) out of the
/// trailing args. Returns `None` when absent; exits the process is left
/// to the caller — a malformed value is reported and treated as absent
/// so the env/default still applies.
fn parse_endpoint_flag(rest: &[String]) -> Option<SocketAddr> {
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        let raw = if let Some(v) = arg.strip_prefix("--endpoint=") {
            Some(v.to_owned())
        } else if arg == "--endpoint" {
            it.next().cloned()
        } else {
            None
        };
        if let Some(v) = raw {
            match v.parse::<SocketAddr>() {
                Ok(a) => return Some(a),
                Err(e) => {
                    eprintln!("warning: ignoring bad --endpoint '{v}': {e}");
                    return None;
                }
            }
        }
    }
    None
}

/// Pull `--only-conversation ID` (or `--only-conversation=ID`) out of the
/// trailing args. Returns `None` when absent.
fn parse_only_conversation_flag(rest: &[String]) -> Option<String> {
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        if let Some(v) = arg.strip_prefix("--only-conversation=") {
            return Some(v.to_owned());
        } else if arg == "--only-conversation" {
            return it.next().cloned();
        }
    }
    None
}

/// True when a bare boolean flag (e.g. `--verify-memory-list`) is present in
/// the trailing args.
fn parse_bool_flag(rest: &[String], flag: &str) -> bool {
    rest.iter().any(|a| a == flag)
}

/// `brain-eval summary <partial.jsonl>` — recompute the full metrics
/// from a streamed per-question results file. The runner streams every
/// graded question to `<output_dir>/<id>-<ts>.partial.jsonl` as it goes,
/// so even an interrupted run leaves a complete record to summarize.
fn summary_cmd(rest: &[String]) -> ExitCode {
    let Some(path) = rest.iter().find(|a| !a.starts_with("--")) else {
        eprintln!("usage: brain-eval summary <partial.jsonl>");
        return ExitCode::from(2);
    };
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: cannot read {path}: {e}");
            return ExitCode::from(1);
        }
    };
    let mut results = Vec::new();
    let mut unparseable = 0usize;
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<brain_eval::bench::core::outcome::QuestionResult>(line) {
            Ok(r) => results.push(r),
            Err(_) => unparseable += 1,
        }
    }
    if results.is_empty() {
        eprintln!("error: no parseable question results in {path}");
        return ExitCode::from(1);
    }
    // `&[]` for the conversation-write records is CORRECT and must stay. A
    // `.partial.jsonl` carries per-question write counters that are amortised
    // copies of one conversation's writes — every question in a conversation
    // repeats the same totals — so summing them inflates the figure by the
    // question-per-conversation factor. That was a real bug: a 419-turn
    // conversation shared by 199 questions reported `total_attempted: 83381`.
    // There is no per-conversation record in this file to pass instead.
    let metrics = brain_eval::bench::score::metrics::compute_full_metrics(&results, &[]);
    println!("=== summary :: {path} ===");
    println!(
        "parsed    : {} graded questions ({unparseable} unparseable lines skipped)",
        results.len()
    );
    print_metrics(&metrics);
    // With no records, `write_quality` is all zeros with a `None` store rate —
    // which a reader takes for a measured zero. Say it was not measured, in
    // the same `unavailable` terms the rest of the report uses for a figure
    // the inputs could not supply.
    println!(
        "write-q   : unavailable   (a partial-results file carries no per-conversation write \
         records, so attempted/stored/dedup and their rates are not measured here — not zero. \
         Read them from the run's own report.)"
    );
    ExitCode::SUCCESS
}

// ---------------------------------------------------------------------------
// meta-judge
// ---------------------------------------------------------------------------

/// How many judge calls `meta-judge` keeps in flight. Gold sets are small
/// (tens to a few hundred items), so this exists to stop a 500-item set taking
/// twenty minutes — not to push throughput. Kept modest because a meta-eval is
/// a credibility check: tripping a provider rate limit would convert real
/// disagreement data into heuristic fallbacks.
///
/// Only the LLM path is concurrent, so this is dead code without the feature
/// that builds that path — and CI denies warnings.
#[cfg(feature = "live-llm")]
const META_JUDGE_CONCURRENCY: usize = 4;

const META_JUDGE_USAGE: &str = "usage: brain-eval meta-judge <gold.jsonl> [--heuristic] [--json]\n\
     \x20            [--min-agreement F --min-kappa F --max-bias F]";

/// Which judge a `meta-judge` run measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MetaJudgeTarget {
    /// The configured LLM judge — the one whose verdicts headline the reports,
    /// and therefore the one whose agreement with humans is unmeasured until
    /// this command is run. Needs `--features live-llm` and a provider key.
    Llm,
    /// The heuristic judge. Offline, free, always available — so this is the
    /// path that exercises the command without spending anything.
    Heuristic,
}

impl MetaJudgeTarget {
    /// Can this judge emit `Verdict::Partial` at all?
    ///
    /// Neither can: the `v3` LLM verdict prompt returns correct or incorrect,
    /// and the heuristic judge's half-credit bucket was removed once it was
    /// measured (landing in it moved the odds ~9 points against a 67% base
    /// rate, while 0.5 asserts 50%). So a gold `partial` label caps exact
    /// agreement against *either* target.
    ///
    /// A predicate rather than an unconditional branch, because the thing the
    /// ceiling depends on is the judge's verdict range, not which judge it is —
    /// a three-way judge would have to flip this, not find the branch.
    const fn is_binary(self) -> bool {
        match self {
            Self::Llm | Self::Heuristic => true,
        }
    }
}

/// Pass/fail thresholds for a run. All three or none: `JudgeMetaReport::passes`
/// takes all three and there is no defensible default for any of them, so
/// filling in the two a caller omitted would be inventing a bar.
#[derive(Debug, Clone, Copy, PartialEq)]
struct MetaJudgeGate {
    min_agreement: f64,
    min_kappa: f64,
    max_bias: f64,
}

/// Parsed `meta-judge` arguments.
#[derive(Debug, Clone, PartialEq)]
struct MetaJudgeArgs {
    gold_path: String,
    target: MetaJudgeTarget,
    json: bool,
    gate: Option<MetaJudgeGate>,
}

/// Parse `meta-judge`'s arguments. Pure, so the flag handling is testable
/// without a gold file or a key.
///
/// Stricter than the other subcommands' flag parsing: an unknown flag is an
/// error rather than being ignored. `meta-judge` has one positional argument,
/// and silently ignoring `--min-kappa=0.6` (say, misspelled) would report an
/// ungated run as a passing one.
fn parse_meta_judge_args(rest: &[String]) -> Result<MetaJudgeArgs, String> {
    const THRESHOLD_FLAGS: [&str; 3] = ["--min-agreement", "--min-kappa", "--max-bias"];

    let mut gold_path: Option<String> = None;
    let mut target = MetaJudgeTarget::Llm;
    let mut json = false;
    let mut thresholds: [Option<f64>; 3] = [None; 3];

    let mut index = 0;
    while index < rest.len() {
        let arg = rest[index].as_str();
        index += 1;
        match arg {
            "--heuristic" => target = MetaJudgeTarget::Heuristic,
            "--llm" => target = MetaJudgeTarget::Llm,
            "--json" => json = true,
            _ => {
                let (name, inline) = match arg.split_once('=') {
                    Some((name, value)) => (name, Some(value.to_owned())),
                    None => (arg, None),
                };
                if let Some(slot) = THRESHOLD_FLAGS.iter().position(|flag| *flag == name) {
                    let raw = match inline {
                        Some(value) => value,
                        None => {
                            let next = rest
                                .get(index)
                                .ok_or_else(|| format!("{name} needs a value"))?;
                            index += 1;
                            next.clone()
                        }
                    };
                    let value: f64 = raw
                        .parse()
                        .map_err(|_| format!("{name}: `{raw}` is not a number"))?;
                    thresholds[slot] = Some(value);
                } else if arg.starts_with("--") {
                    return Err(format!(
                        "unknown flag `{arg}` (meta-judge grades a file; it needs no server)"
                    ));
                } else if gold_path.is_some() {
                    return Err(format!(
                        "unexpected argument `{arg}`: one gold file at a time"
                    ));
                } else {
                    gold_path = Some(arg.to_owned());
                }
            }
        }
    }

    let gold_path = gold_path.ok_or_else(|| "a gold label file is required".to_owned())?;
    let gate = match thresholds {
        [Some(min_agreement), Some(min_kappa), Some(max_bias)] => Some(MetaJudgeGate {
            min_agreement,
            min_kappa,
            max_bias,
        }),
        [None, None, None] => None,
        _ => {
            return Err(
                "the gate needs all three of --min-agreement, --min-kappa and --max-bias; \
                 there is no defensible default for the ones left out"
                    .to_owned(),
            )
        }
    };

    Ok(MetaJudgeArgs {
        gold_path,
        target,
        json,
        gate,
    })
}

/// `brain-eval meta-judge <gold.jsonl>` — run the judge over a human-labeled
/// set and report how far it agrees.
///
/// This measures the judge, not the system: no server, no dataset, no ingest.
/// Every accuracy figure this rig publishes is the judge's opinion, and until
/// this command has been run over real human labels there is no evidence that
/// opinion tracks a human's.
async fn meta_judge_cmd(rest: &[String]) -> ExitCode {
    use brain_eval::bench::score::meta_judge::{meta_evaluate, GoldItem, LabeledVerdict};

    let args = match parse_meta_judge_args(rest) {
        Ok(args) => args,
        Err(error) => {
            eprintln!("error: meta-judge: {error}");
            eprintln!("{META_JUDGE_USAGE}");
            return ExitCode::from(2);
        }
    };

    let text = match std::fs::read_to_string(&args.gold_path) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("error: meta-judge: cannot read {}: {error}", args.gold_path);
            return ExitCode::from(1);
        }
    };
    let items: Vec<GoldItem> = match brain_eval::bench::score::meta_judge::parse_gold_set(&text) {
        Ok(items) => items,
        Err(error) => {
            eprintln!("error: meta-judge: {}: {error}", args.gold_path);
            return ExitCode::from(1);
        }
    };

    println!("brain-eval :: judge meta-evaluation");
    println!("  gold file : {} ({} items)", args.gold_path, items.len());
    println!();

    let graded = match args.target {
        MetaJudgeTarget::Heuristic => Ok(heuristic_verdicts(&items)),
        MetaJudgeTarget::Llm => llm_verdicts(&items).await,
    };
    let (judge_id, judge_verdicts, heuristic_fallbacks) = match graded {
        Ok(graded) => graded,
        Err(error) => {
            // A missing feature or key is a precondition, not a crash.
            eprintln!("error: meta-judge: {error}");
            return ExitCode::from(1);
        }
    };

    let labels: Vec<LabeledVerdict> = items
        .iter()
        .zip(judge_verdicts.iter())
        .map(|(item, judge)| LabeledVerdict::new(item.gold, *judge))
        .collect();
    let Some(report) = meta_evaluate(&labels) else {
        eprintln!(
            "error: meta-judge: no gradable pairs — the judge returned no verdict for any item"
        );
        return ExitCode::from(1);
    };

    if args.json {
        // The interval travels with the rate in JSON too: a consumer that gets
        // only `exact_agreement` has no way to tell a 3-item run from a
        // 300-item one, which is the misuse the text output guards against.
        let payload = serde_json::json!({
            "gold_file": args.gold_path,
            "judge": judge_id,
            "heuristic_fallbacks": heuristic_fallbacks,
            "report": report,
            "agreement_interval": report.agreement_interval(),
        });
        match serde_json::to_string_pretty(&payload) {
            Ok(json) => println!("{json}"),
            Err(error) => {
                eprintln!("error: meta-judge: cannot serialize the report: {error}");
                return ExitCode::from(1);
            }
        }
    } else {
        print!("{}", report.to_text(&judge_id));
        print!("{}", meta_judge_caveats(&report, args.target));
    }

    // A fallback means some verdicts came from the heuristic judge, not the
    // judge named in the header — so the agreement figure is not that judge's
    // and must not be quoted as it.
    if heuristic_fallbacks > 0 {
        return not_a_result_exit(&format!(
            "{heuristic_fallbacks} of {} verdicts fell back to the heuristic judge (failed or \
             unparseable LLM reply), so the measured agreement is not {judge_id}'s",
            items.len()
        ));
    }

    match args.gate {
        None => ExitCode::SUCCESS,
        Some(gate) => {
            if report.passes(gate.min_agreement, gate.min_kappa, gate.max_bias) {
                println!("gate      : PASS");
                ExitCode::SUCCESS
            } else {
                eprintln!(
                    "meta-judge: FAIL — agreement {:.4} (>= {:.4}), kappa {:.4} (>= {:.4}), \
                     |bias| {:.4} (<= {:.4})",
                    report.exact_agreement,
                    gate.min_agreement,
                    report.cohens_kappa,
                    gate.min_kappa,
                    report.score_bias.abs(),
                    gate.max_bias
                );
                ExitCode::from(1)
            }
        }
    }
}

/// Render the two things a reader must know before quoting the numbers above:
/// how wide the interval on this sample size is, and whether the judge could
/// even have produced the gold labels it was scored against.
///
/// Every figure here is derived from `report`, never from the caller's item
/// list: the report counts graded pairs only, and a ceiling or an interval
/// computed over a different denominator than the rate it qualifies is wrong
/// by exactly the pairs the report dropped.
///
/// Returns the lines rather than printing them, so the claims they make are
/// assertable — these are the two lines most likely to be quoted out of
/// context.
fn meta_judge_caveats(
    report: &brain_eval::bench::score::meta_judge::JudgeMetaReport,
    target: MetaJudgeTarget,
) -> String {
    use brain_eval::bench::core::outcome::Verdict;

    let mut out = String::new();

    // Agreement is `k` matches out of `n` items, i.e. a binomial proportion,
    // and the interval is Wilson's. It is NOT a bootstrap: a gold set the
    // judge agrees with throughout — the first thing anyone runs — gives every
    // resample the same mean, and the collapsed `±0.0000` that printed claims
    // infinite precision from three items. See `meta_judge::wilson_interval`
    // for why Wilson rather than Clopper-Pearson, and for the independence
    // assumption a stratified or single-conversation gold set breaks.
    //
    // Printed as explicit bounds, not `point ± h`: the Wilson interval is
    // asymmetric about the observed rate, and `±` is the notation that made
    // the old output readable as a precision claim.
    if let Some(ci) = report.agreement_interval() {
        out.push_str(&format!(
            "interval  : agreement {:.4}   95% CI [{:.4}, {:.4}] \
             (Wilson score interval on a binomial proportion, {}/{} graded items)\n",
            ci.point, ci.lower, ci.upper, ci.successes, ci.n
        ));
    }

    // Both judges are binary — correct or incorrect, never partial — so a gold
    // `partial` cannot be matched exactly however good the judge is. Reported
    // as a ceiling rather than left to be mistaken for judge error.
    if target.is_binary() {
        let partials = report.gold_label_count(Verdict::Partial);
        if partials > 0 {
            #[allow(clippy::cast_precision_loss)]
            let ceiling = 1.0 - partials as f64 / report.n as f64;
            out.push_str(&format!(
                "ceiling   : {partials} of {} graded gold labels are `partial`, and this judge \
                 is binary (correct/incorrect only) — exact agreement cannot exceed \
                 {ceiling:.4}. Read the lenient rate for these, or label them \
                 correct/incorrect.\n",
                report.n
            ));
        }
    }
    out
}

/// Grade every gold item with the heuristic judge. Offline and free, so this
/// is the path that exercises `meta-judge` end to end with no key — and the
/// heuristic judge's own agreement is worth knowing, since it is what every
/// LLM judge failure silently falls back to.
fn heuristic_verdicts(
    items: &[brain_eval::bench::score::meta_judge::GoldItem],
) -> (
    String,
    Vec<brain_eval::bench::core::outcome::Verdict>,
    usize,
) {
    let verdicts = items
        .iter()
        .map(|item| {
            brain_eval::bench::score::judge_answer_heuristic(
                &item.id,
                item.question_type,
                &item.reference_answer,
                &item.system_answer,
            )
            .verdict
        })
        .collect();
    ("heuristic".to_owned(), verdicts, 0)
}

/// Grade every gold item with the configured LLM judge — the one whose
/// verdicts headline the reports. `Err` is a precondition failure (no feature,
/// no key), reported as such rather than panicking.
#[cfg(feature = "live-llm")]
async fn llm_verdicts(
    items: &[brain_eval::bench::score::meta_judge::GoldItem],
) -> Result<
    (
        String,
        Vec<brain_eval::bench::core::outcome::Verdict>,
        usize,
    ),
    String,
> {
    use futures::StreamExt;

    use brain_eval::bench::score::llm_judge::LlmJudge;

    let judge = LlmJudge::from_env().ok_or_else(|| {
        "no LLM judge is configured: set BRAIN__LLM__API_KEY (and optionally \
         BRAIN_EVAL_JUDGE_MODEL), or pass --heuristic to meta-evaluate the heuristic judge \
         offline"
            .to_owned()
    })?;

    // `buffered`, not `buffer_unordered`: the verdicts are zipped back onto
    // the gold items positionally, so the order is load-bearing.
    let verdicts = futures::stream::iter(items.iter().map(|item| {
        let judge = &judge;
        async move {
            judge
                .judge(
                    &item.id,
                    item.question_type,
                    &item.question,
                    &item.reference_answer,
                    &item.system_answer,
                )
                .await
                .verdict
        }
    }))
    .buffered(META_JUDGE_CONCURRENCY)
    .collect::<Vec<_>>()
    .await;

    Ok((judge.describe(), verdicts, judge.heuristic_fallback_count()))
}

/// Without the `live-llm` feature there is no LLM judge in this binary at all.
/// A clear precondition error, because the alternative — quietly measuring the
/// heuristic judge and labelling it `llm:…` — is exactly the kind of claim
/// this command exists to prevent.
#[cfg(not(feature = "live-llm"))]
#[allow(clippy::unused_async)]
async fn llm_verdicts(
    _items: &[brain_eval::bench::score::meta_judge::GoldItem],
) -> Result<
    (
        String,
        Vec<brain_eval::bench::core::outcome::Verdict>,
        usize,
    ),
    String,
> {
    Err(
        "this binary was built without the `live-llm` feature, so it contains no LLM judge to \
         measure. Rebuild with `cargo build --bin brain-eval --features live-llm`, or pass \
         --heuristic to meta-evaluate the heuristic judge offline."
            .to_owned(),
    )
}

fn print_summary(report: &brain_eval::bench::report::BenchmarkReport) {
    println!("=== {} ===", report.meta.benchmark_name);
    print_metrics(&report.metrics);
}

/// Render the headline metrics, the answer-shape breakdown (one memory
/// vs a set vs honest abstention — how the router actually behaves), and
/// the committed-answer precision (the hard invariant: never confidently
/// wrong).
fn print_metrics(m: &brain_eval::bench::score::metrics::EvalMetrics) {
    let format_accuracy = |value: Option<f64>, precision: usize| {
        value.map_or_else(
            || "unavailable".to_owned(),
            |value| format!("{value:.precision$}"),
        )
    };
    println!("questions : {}", m.total_questions);
    println!(
        "accuracy  : {}   ({}/{}/{} correct/partial/incorrect)",
        format_accuracy(m.accuracy, 4),
        m.correct,
        m.partial,
        m.incorrect
    );
    let s = &m.answer_shape;
    println!(
        "shape     : single {} (acc {}) | many {} (acc {}) | abstained {} (acc {}) | errored {}",
        s.single,
        format_accuracy(s.single_accuracy, 3),
        s.many,
        format_accuracy(s.many_accuracy, 3),
        s.abstained,
        format_accuracy(s.abstained_accuracy, 3),
        s.errored,
    );
    println!(
        "precision : {}   ({} committed answers; fraction never scored incorrect)",
        s.committed_precision
            .map_or_else(|| "unavailable".to_owned(), |value| format!("{value:.4}")),
        s.committed
    );
    // Headline retrieval metric: did Brain surface the supporting context?
    // (LLM-judged, semantic — see Kamalloo 2023 / NoLiMa.)
    if let Some(c) = &m.context_recall {
        println!(
            "ctx-recall: {:.4}   ({}/{} answer-supporting; LLM-judged headline)",
            c.supported_rate, c.n_supported, c.n_judged
        );
    } else {
        println!("ctx-recall: n/a    (no LLM judge configured — run with --features live-llm)");
    }
    // Substring recall@k is a DEPRECATED diagnostic kept only to contrast
    // with ctx-recall; it rewards lexical overlap, not retrieval.
    if let Some(r) = &m.retrieval {
        println!(
            "recall@k  : @1 {:.4}   @5 {:.4}   @10 {:.4}   (DEPRECATED substring diagnostic)",
            r.recall_at_1, r.recall_at_5, r.recall_at_10
        );
        // MRR is rank-based rather than lexical, so it stays informative
        // where the recall@k line above has already saturated.
        println!("mrr       : {:.4}", r.mrr);
    }
    println!(
        "latency   : write p50/p95 {}/{}    read p50/p95 {}/{}",
        m.latency
            .write_p50_ms
            .map_or_else(|| "unavailable".to_owned(), |v| format!("{v} ms")),
        m.latency
            .write_p95_ms
            .map_or_else(|| "unavailable".to_owned(), |v| format!("{v} ms")),
        m.latency
            .read_p50_ms
            .map_or_else(|| "unavailable".to_owned(), |v| format!("{v} ms")),
        m.latency
            .read_p95_ms
            .map_or_else(|| "unavailable".to_owned(), |v| format!("{v} ms")),
    );
}

fn print_usage() {
    eprintln!(
        "usage: brain-eval <benchmark> [--endpoint HOST:PORT]\n\
         \n\
         benchmarks:\n\
         \x20 smoke           compiled-in Aurora corpus (zero config; Recall@1 canary)\n\
         \x20 lexical-stress  compiled-in no-overlap set (proves semantic, not substring, retrieval)\n\
         \x20 paraphrase-stress    compiled-in generated no-overlap triples + distractors (anti-overfit)\n\
         \x20 supersession-stress  compiled-in generated OLD->NEW updates (current-vs-prior direction)\n\
         \x20 rule-execution     compiled-in seeded rules + distractors (context execution)\n\
         \x20 dmr             DMR / MemGPT (needs BRAIN_EVAL_DATASETS_DIR)\n\
         \x20 longmemeval-s   LongMemEval-S (needs BRAIN_EVAL_DATASETS_DIR)\n\
         \x20 locomo          LoCoMo (needs BRAIN_EVAL_DATASETS_DIR)\n\
         \x20 beam            BEAM-100K (needs BRAIN_EVAL_DATASETS_DIR)\n\
         \n\
         system commands:\n\
         \x20 probe [bench]   stage-by-stage want-vs-got; self-boots brain:latest in Docker\n\
         \x20                 (no bench = one controlled write+read; bench = smoke|locomo|beam|longmemeval-s|dmr)\n\
         \x20                 needs BRAIN__LLM__API_KEY; file datasets need BRAIN_EVAL_DATASETS_DIR;\n\
         \x20                 BRAIN_EVAL_MAX_QUESTIONS caps it; --endpoint targets an external server\n\
         \x20 acceptance      v1.0 acceptance suite (latency/throughput/recall/scenarios)\n\
         \x20                 --full (alias --scale) runs the reference-scale config\n\
         \x20                 (1M memories; adds the storage-footprint + chaos gates)\n\
         \x20                 BRAIN_EVAL_RESTART_RECOVERY=1 adds the restart-recovery gate\n\
         \x20 soak            sustained workload + drift sampling (BRAIN_EVAL_SOAK_SECS)\n\
         \x20 matrix          offline dataset availability, counts, types, and capabilities\n\
         \x20 namespace-wide  cross-space RECALL scope check (namespace-wide hits > space-scoped)\n\
         \x20 summary <file>  recompute metrics from a streamed .partial.jsonl\n\
         \x20                 (recover results from an interrupted run)\n\
         \x20 meta-judge <gold.jsonl>\n\
         \x20                 measure the JUDGE against human labels: agreement, lenient\n\
         \x20                 agreement, Cohen's kappa, signed bias, 3x3 confusion\n\
         \x20                 --heuristic grades with the heuristic judge (offline, no key);\n\
         \x20                 the default needs --features live-llm + BRAIN__LLM__API_KEY\n\
         \x20                 --json emits the report; --min-agreement/--min-kappa/--max-bias\n\
         \x20                 (all three) gate the exit code. No server, no dataset.\n\
         \n\
         env: BRAIN_EVAL_ENDPOINT, BRAIN_EVAL_MAX_QUESTIONS, BRAIN_EVAL_TOP_K,\n\
         \x20    BRAIN_EVAL_OUTPUT_DIR, BRAIN_EVAL_FORMATS, BRAIN_EVAL_QUESTION_TYPES,\n\
         \x20    BRAIN_EVAL_NO_DRAIN, BRAIN_EVAL_DRAIN_ADMIN_PORT, BRAIN_EVAL_INGEST_WAIT\n\
         \n\
         auth (external server only; the docker-boot harness sets these itself):\n\
         \x20    BRAIN_EVAL_ADMIN_SECRET   required to mint data-plane keys via the admin plane\n\
         \x20    BRAIN_EVAL_ADMIN_PORT     admin listener port (default 9092)\n\
         \x20    BRAIN_EVAL_NAMESPACE      tenant the run writes under (default eval)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ep() -> SocketAddr {
        DEFAULT_ENDPOINT
            .parse()
            .expect("default endpoint literal parses")
    }

    #[test]
    fn full_flag_selects_full_scale_with_storage_and_chaos_gates() {
        let cfg = acceptance_config(ep(), true);
        // The full-scale config is the only one that reaches these gates.
        assert!(cfg.run_storage, "full-scale must enable the storage gate");
        assert!(cfg.run_chaos, "full-scale must enable the chaos gate");
        // Sanity: it is the reference-scale ingest, not the smoke ingest.
        assert_eq!(cfg.scale.ingest_n, 1_000_000);
    }

    #[test]
    fn default_no_flag_is_smoke_without_storage_or_chaos() {
        let cfg = acceptance_config(ep(), false);
        assert!(!cfg.run_storage, "smoke must not run the storage gate");
        assert!(!cfg.run_chaos, "smoke must not run the chaos gate");
        assert_eq!(cfg.scale.ingest_n, 200);
    }

    #[test]
    fn full_and_scale_aliases_both_parse() {
        assert!(parse_bool_flag(&["--full".to_string()], "--full"));
        assert!(parse_bool_flag(&["--scale".to_string()], "--scale"));
    }

    fn argv(args: &[&str]) -> Vec<String> {
        args.iter().map(|a| (*a).to_owned()).collect()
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
        // A dataset benchmark must fall through to the benchmark table.
        assert_eq!(system_command("locomo"), None);
        assert_eq!(system_command("smoke"), None);
        assert_eq!(system_command("meta"), None);
    }

    #[test]
    fn meta_judge_usage_is_reachable_from_the_help_text() {
        // The usage block is the only discovery path for a subcommand.
        assert!(META_JUDGE_USAGE.contains("meta-judge"));
    }

    #[test]
    fn meta_judge_args_defaults_to_the_llm_judge() {
        let args = parse_meta_judge_args(&argv(&["gold/labels.jsonl"])).expect("one path");
        assert_eq!(args.gold_path, "gold/labels.jsonl");
        assert_eq!(args.target, MetaJudgeTarget::Llm);
        assert!(!args.json);
        assert!(args.gate.is_none(), "no gate unless asked for");
    }

    #[test]
    fn meta_judge_args_parse_flags_in_either_form() {
        let args = parse_meta_judge_args(&argv(&[
            "--heuristic",
            "g.jsonl",
            "--json",
            "--min-agreement=0.8",
            "--min-kappa",
            "0.6",
            "--max-bias=0.05",
        ]))
        .expect("well-formed");
        assert_eq!(args.gold_path, "g.jsonl");
        assert_eq!(args.target, MetaJudgeTarget::Heuristic);
        assert!(args.json);
        let gate = args.gate.expect("all three thresholds given");
        assert!((gate.min_agreement - 0.8).abs() < 1e-9);
        assert!((gate.min_kappa - 0.6).abs() < 1e-9);
        assert!((gate.max_bias - 0.05).abs() < 1e-9);
    }

    #[test]
    fn meta_judge_args_reject_a_partial_gate() {
        // Filling in the two thresholds a caller omitted would invent a bar
        // and report an ungated run as a pass.
        let error = parse_meta_judge_args(&argv(&["g.jsonl", "--min-agreement", "0.8"]))
            .expect_err("partial gate");
        assert!(error.contains("all three"), "{error}");
    }

    #[test]
    fn meta_judge_args_reject_bad_input() {
        assert!(parse_meta_judge_args(&[])
            .expect_err("no path")
            .contains("gold label file"));
        assert!(parse_meta_judge_args(&argv(&["a.jsonl", "b.jsonl"]))
            .expect_err("two paths")
            .contains("one gold file"));
        // An unknown flag must not be silently ignored.
        assert!(
            parse_meta_judge_args(&argv(&["g.jsonl", "--endpoint=1.2.3.4:9090"]))
                .expect_err("no endpoint for meta-judge")
                .contains("unknown flag")
        );
        assert!(parse_meta_judge_args(&argv(&["g.jsonl", "--min-kappa"]))
            .expect_err("flag without value")
            .contains("needs a value"));
        assert!(
            parse_meta_judge_args(&argv(&["g.jsonl", "--max-bias", "soon"]))
                .expect_err("not a number")
                .contains("not a number")
        );
    }

    #[test]
    fn meta_judge_threshold_value_is_not_mistaken_for_the_path() {
        // `0.8` is a bare token that follows a flag — taking the first
        // non-`--` argument as the path would read the gold file as "0.8".
        let args = parse_meta_judge_args(&argv(&[
            "--min-agreement",
            "0.8",
            "--min-kappa",
            "0.6",
            "--max-bias",
            "0.05",
            "gold.jsonl",
        ]))
        .expect("well-formed");
        assert_eq!(args.gold_path, "gold.jsonl");
    }

    /// Build a report from gold/judge verdict pairs.
    fn meta_report(
        pairs: &[(
            brain_eval::bench::core::outcome::Verdict,
            brain_eval::bench::core::outcome::Verdict,
        )],
    ) -> brain_eval::bench::score::meta_judge::JudgeMetaReport {
        use brain_eval::bench::score::meta_judge::{meta_evaluate, LabeledVerdict};
        let labels: Vec<LabeledVerdict> = pairs
            .iter()
            .map(|&(gold, judge)| LabeledVerdict::new(gold, judge))
            .collect();
        meta_evaluate(&labels).expect("non-empty")
    }

    #[test]
    fn a_small_perfect_gold_set_does_not_claim_infinite_precision() {
        // The regression: the bootstrap over three identical 0/1 indicators
        // reported `agreement 1.0000 ±0.0000`, which claims a judge validated
        // to the fourth decimal from three items. Three agreeing items cannot
        // rule out a judge that agrees two times in three.
        use brain_eval::bench::core::outcome::Verdict::{Correct, Incorrect, Partial};

        let report = meta_report(&[
            (Correct, Correct),
            (Partial, Partial),
            (Incorrect, Incorrect),
        ]);
        let text = meta_judge_caveats(&report, MetaJudgeTarget::Heuristic);
        assert!(!text.contains("±"), "no symmetric half-width: {text}");
        assert!(
            !text.contains("0.0000]"),
            "the lower bound is not 0: {text}"
        );
        assert!(text.contains("[0.4385, 1.0000]"), "{text}");
        // Named in the output, not left for the reader to assume.
        assert!(text.contains("Wilson"), "{text}");
        assert!(text.contains("binomial"), "{text}");
        assert!(text.contains("3/3 graded items"), "{text}");
    }

    #[test]
    fn a_single_disagreeing_item_does_not_claim_zero_agreement() {
        use brain_eval::bench::core::outcome::Verdict::{Correct, Incorrect};

        let report = meta_report(&[(Correct, Incorrect)]);
        let text = meta_judge_caveats(&report, MetaJudgeTarget::Llm);
        assert!(text.contains("agreement 0.0000"), "{text}");
        assert!(
            !text.contains("[0.0000, 0.0000]") && !text.contains("±"),
            "one miss is not proof of 0% agreement: {text}"
        );
    }

    #[test]
    fn the_partial_ceiling_applies_to_the_heuristic_judge_too() {
        // The heuristic judge's half-credit bucket was removed, so it is as
        // binary as the LLM prompt and a gold `partial` caps exact agreement
        // against it as well. Gating the note on `Llm` hid that.
        use brain_eval::bench::core::outcome::Verdict::{Correct, Incorrect, Partial};

        let report = meta_report(&[(Correct, Correct), (Partial, Correct), (Partial, Incorrect)]);
        for target in [MetaJudgeTarget::Heuristic, MetaJudgeTarget::Llm] {
            let text = meta_judge_caveats(&report, target);
            // 2 of 3 gold labels are `partial`, so exact agreement <= 1/3.
            assert!(
                text.contains("2 of 3 graded gold labels are `partial`"),
                "{target:?}: {text}"
            );
            assert!(text.contains("cannot exceed 0.3333"), "{target:?}: {text}");
        }
    }

    #[test]
    fn the_ceiling_denominator_is_the_graded_pairs_not_the_input_items() {
        // An ungraded judge verdict leaves the report's `n` below the caller's
        // item count. A ceiling over the larger denominator would understate
        // the cap — here 1 - 1/2 = 0.5000 rather than the true 1 - 1/1.
        use brain_eval::bench::core::outcome::Verdict::{NotJudged, Partial};

        let report = meta_report(&[(Partial, Partial), (Partial, NotJudged)]);
        assert_eq!(report.n, 1);
        let text = meta_judge_caveats(&report, MetaJudgeTarget::Llm);
        assert!(
            text.contains("1 of 1 graded gold labels are `partial`"),
            "{text}"
        );
        assert!(text.contains("cannot exceed 0.0000"), "{text}");
    }

    #[test]
    fn default_datasets_path_is_absolute_and_has_no_tilde_component() {
        let path = default_datasets_dir().expect("the test environment has a home directory");
        assert!(path.is_absolute());
        assert!(!path
            .components()
            .any(|component| component == std::path::Component::Normal("~".as_ref())));
    }
}
