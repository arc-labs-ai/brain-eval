//! The system subcommands: `matrix`, `probe`, `acceptance`, `soak`,
//! `namespace-wide` and `summary`.
//!
//! Every suite in `blackbox` returns its report and this module turns that
//! report into an exit code, so the gate a command enforces is stated in the
//! binary rather than buried in the suite.

use std::io::{self, Write as _};
use std::net::SocketAddr;
use std::process::ExitCode;
use std::time::Duration;

use brain_eval::bench::core::benchmark::Benchmark;
use brain_eval::bench::datasets::{
    beam::BeamBenchmark, dmr::DmrBenchmark, locomo::LocomoBenchmark, longmemeval::LongMemEvalS,
    smoke::SmokeBenchmark,
};
use brain_eval::bench::probe::staged::{run_prepared_staged, PreparedStagedProbe};
use brain_eval::blackbox::acceptance::{run_acceptance, AcceptanceConfig};
use brain_eval::blackbox::namespace_wide::run_namespace_wide;
use brain_eval::blackbox::scale::{prepare_reclaim_corpus, run_reclaim_latency};
use brain_eval::blackbox::soak::{run_soak, SoakConfig};
use brain_eval::client::{admin::AdminClient, auth::KeyMinter, ServerHandle};

use crate::args::{resolve_endpoint, ReclaimLatencyArgs, ReclaimMode};
use crate::console::print_metrics;

/// `brain-eval matrix` — inspect every dataset without a server or ingestion.
///
/// An `UNAVAILABLE` row names the path it looked at, so the resolved root is
/// printed above the table: a row is only evidence of a missing dataset once
/// the reader knows which directory was consulted.
pub fn matrix_cmd() -> ExitCode {
    let datasets_dir = match brain_eval::bench::datasets_dir() {
        Ok(resolved) => resolved,
        Err(error) => {
            eprintln!("error: dataset matrix failed: {error}");
            return ExitCode::from(1);
        }
    };
    println!("datasets: {datasets_dir}");
    match brain_eval::bench::datasets::matrix::inspect(datasets_dir.path()) {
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

/// `brain-eval probe` — one controlled write + one controlled read, with
/// a stage-by-stage "what we wanted vs what we got" table. The system
/// smoke test before a full eval: confirms the pipeline works end to end
/// and that the per-stage journal (`brain_debug::stage`) is wired.
/// `probe` — targets an already-running server by default (DEFAULT_ENDPOINT
/// `127.0.0.1:9090`, i.e. the `just docker-serve` Brain on the persistent
/// `brain-data` volume; override with `--endpoint` / `BRAIN_EVAL_ENDPOINT`).
/// External servers must have LLM credentials registered for the namespaces
/// the run writes to. Use `--self-boot` / `BRAIN_EVAL_SELF_BOOT=1` to boot a
/// throwaway `brain:latest` container. Set `BRAIN_EMBED_OPENAI_KEY` for
/// embeddings and `BRAIN__LLM__API_KEY` for namespace registration.
/// [`ServerHandle::start_docker`] registers the LLM key through an in-container
/// loopback relay on one extra published port. The key stays out of the
/// container's environment and launch arguments.
///
/// `benchmark = None` → single controlled write+read (a correctness gate).
/// `Some(name)` → staged per-stage run; the report is the deliverable, so
/// it exits 0 whatever the per-question verdicts. `BRAIN_EVAL_MAX_QUESTIONS`
/// caps it (the runner ingests a conversation before asking its questions
/// and stops at the cap). A file-backed benchmark resolves its datasets
/// directory exactly as a benchmark run does, so a probe and a run read the
/// same corpus.
pub async fn probe_cmd(benchmark: Option<&str>, external_endpoint: Option<SocketAddr>) -> ExitCode {
    use brain_eval::client::DockerServerOpts;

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

    let staged = match bench {
        Some(benchmark) => match PreparedStagedProbe::from_env() {
            Ok(prepared) => Some((benchmark, prepared)),
            Err(error) => {
                eprintln!("error: probe {error}");
                return ExitCode::from(1);
            }
        },
        None => None,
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
            println!("brain-eval :: booting brain:latest in Docker (--self-boot)…");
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
                        "  need: BRAIN_EMBED_OPENAI_KEY for embeddings, BRAIN__LLM__API_KEY for namespace registration, the `brain:latest` image, and the `brain-models` volume"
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

    let is_staged = staged.is_some();
    let result = match staged {
        None => brain_eval::bench::probe::run_probe(&minter, endpoint).await,
        Some((benchmark, prepared)) => {
            let max_q = std::env::var("BRAIN_EVAL_MAX_QUESTIONS")
                .ok()
                .and_then(|s| s.parse().ok());
            run_prepared_staged(
                prepared,
                &minter,
                endpoint,
                Some(metrics_addr),
                reuse_space,
                benchmark.as_ref(),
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
            println!("  stop when done:    docker rm -fv brain-eval-server");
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
pub async fn acceptance_cmd(endpoint: SocketAddr, full: bool) -> ExitCode {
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

/// `brain-eval namespace-wide` — ingest one namespace across several spaces
/// and compare space-scoped against namespace-wide recall.
///
/// The gate is that namespace-wide strictly beats space-scoped: it must unlock
/// the sibling-space answers the baseline cannot reach. Equal scores exit
/// non-zero even when every question was answered, because nothing was then
/// shown to be unlocked.
pub async fn namespace_wide_cmd(endpoint: SocketAddr) -> ExitCode {
    println!("brain-eval :: namespace-wide RECALL scenario");
    println!("  endpoint  : {endpoint}");
    println!();

    let report = match run_namespace_wide(endpoint).await {
        Ok(report) => report,
        Err(error) => {
            eprintln!("namespace-wide scenario failed: {error}");
            return ExitCode::from(1);
        }
    };
    print!("{}", report.to_text());

    if report.passed() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

/// The `--full` / `BRAIN_EVAL_SOAK_SECS` → [`SoakConfig`] mapping. Split out
/// so the selection is unit-testable without a live server, as
/// [`acceptance_config`] is.
///
/// The duration override applies to whichever config was selected and
/// changes nothing else: a shortened reference run keeps the strict
/// thresholds.
fn soak_config(reference: bool, secs: Option<u64>) -> SoakConfig {
    let mut cfg = if reference {
        SoakConfig::reference_48h()
    } else {
        SoakConfig::smoke()
    };
    if let Some(secs) = secs {
        cfg.duration = Duration::from_secs(secs);
    }
    cfg
}

/// How many samples a config's duration yields at its sampling interval —
/// what the drift and leak guards have to compare.
fn planned_samples(cfg: &SoakConfig) -> u64 {
    cfg.duration.as_secs() / cfg.sample_every.as_secs().max(1)
}

/// `brain-eval soak` — sustained workload + drift sampling.
///
/// `--full` (alias `--reference`) selects the 48 h reference-hardware
/// config: the committed recall@1 floor, the ≤10%-over-48h RSS target, and
/// 5-minute sampling. The default is the dev-box smoke, whose floor and
/// tolerances are calibrated for a five-second run and gate nothing over a
/// long one.
///
/// `BRAIN_EVAL_SOAK_SECS` overrides the selected config's duration, so the
/// strict thresholds can be exercised briefly. The drift and leak guards
/// compare samples against each other and report PASS when a run gave them
/// too few to compare, so a shortened reference run says on stdout how many
/// samples it will take and that a pass is not a stability result.
pub async fn soak_cmd(endpoint: SocketAddr, reference: bool) -> ExitCode {
    let secs: Option<u64> = std::env::var("BRAIN_EVAL_SOAK_SECS")
        .ok()
        .and_then(|s| s.parse().ok());
    let cfg = soak_config(reference, secs);
    let samples = planned_samples(&cfg);

    println!(
        "brain-eval :: soak ({}s{})",
        cfg.duration.as_secs(),
        if reference {
            ", reference thresholds"
        } else {
            ""
        }
    );
    println!("  endpoint : {endpoint}");
    println!(
        "  samples  : {samples} at one per {}s",
        cfg.sample_every.as_secs()
    );
    if reference && secs.is_some() {
        println!(
            "  note     : this run keeps the reference thresholds over {}s, which takes \
             {samples} sample(s). The latency-drift and RSS-leak guards compare samples \
             against each other and report PASS when a run gave them too few, so a pass \
             here is not a stability result — only the recall@1 floor is fully gated.",
            cfg.duration.as_secs()
        );
    }
    println!();

    let server = ServerHandle::external(endpoint);
    match run_soak(&server, &cfg).await {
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

/// `brain-eval summary <partial.jsonl>` — recompute the full metrics
/// from a streamed per-question results file. The runner streams every
/// graded question to `<output_dir>/<id>-<ts>.partial.jsonl` as it goes,
/// so even an interrupted run leaves a complete record to summarize.
pub fn summary_cmd(rest: &[String]) -> ExitCode {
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

/// Usage for the reclaim command, including all resolved defaults.
pub fn reclaim_usage() -> &'static str {
    "usage: brain-eval reclaim-latency [--endpoint HOST:PORT] \
             (--prepare [--memories N] [--spaces K] | --recall-space UUID [options])\n\
             Preparation defaults: --memories 200000 --spaces 8\n\
             Rates (requests/s): --recall-rate 100 --encode-rate 0\n\
             An encode-on run measures write latency and never passes.\n\
             Durations (seconds): --warmup-secs 60 --baseline-secs 120 --reclaim-secs 120 \
             --cooldown-secs 60 --reclaim-every-secs 1 --metrics-timeout-secs 30\n\
             --reclaim-every-secs also sets the late-start limit for the reclaim phase's opening metrics snapshot.\n\
             Total in-flight limit (also capped per connection): --max-in-flight 64\n\
             Other options: --max-p99-ratio 1.2 \
             --json\n\
             --metrics-endpoint HOST:PORT (default: data-plane IP and BRAIN_EVAL_METRICS_PORT, or port 9091)"
}

pub async fn reclaim_latency_cmd(args: &[String]) -> ExitCode {
    if args
        .iter()
        .any(|arg| matches!(arg.as_str(), "--help" | "-h"))
    {
        println!("{}", reclaim_usage());
        return ExitCode::SUCCESS;
    }

    let options = match ReclaimLatencyArgs::parse(args) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::from(2);
        }
    };
    let endpoint = resolve_endpoint(options.endpoint());
    let minter = KeyMinter::from_external_env(endpoint);
    let space = match options.mode() {
        ReclaimMode::Prepare { memories, spaces } => {
            let space = uuid::Uuid::from_bytes(brain_db_sdk::new_id());
            if let Err(error) =
                writeln!(io::stdout(), "recall space {space}").and_then(|()| io::stdout().flush())
            {
                eprintln!("error: could not print recall space: {error}");
                return ExitCode::from(1);
            }
            return match prepare_reclaim_corpus(endpoint, &minter, space, memories, spaces).await {
                Ok(()) => {
                    println!("recall space {space}");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("error: corpus preparation failed: {error}");
                    ExitCode::from(1)
                }
            };
        }
        ReclaimMode::Measure { recall_space } => recall_space,
    };

    let admin = AdminClient::from_external_env(endpoint);
    let json = options.json();
    let config = options.into_config(endpoint);
    match run_reclaim_latency(endpoint, &minter, &admin, space, &config).await {
        Ok(report) => {
            if json {
                match serde_json::to_string_pretty(&report) {
                    Ok(json) => println!("{json}"),
                    Err(error) => {
                        eprintln!("error: could not serialize reclaim latency report: {error}");
                        return ExitCode::from(1);
                    }
                }
            } else {
                print!("{}", report.to_text());
            }
            if report.verdict().is_pass() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(error) => {
            eprintln!("error: reclaim latency run failed: {error}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DEFAULT_ENDPOINT;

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
    fn the_reference_soak_is_gated_strictly_and_the_smoke_is_not() {
        let smoke = soak_config(false, None);
        let reference = soak_config(true, None);

        // The defect this closes: a long soak inherited the smoke's floor and
        // tolerances, which are calibrated for a five-second run.
        assert!(
            reference.recall_floor > smoke.recall_floor,
            "reference floor {} must be stricter than the smoke's {}",
            reference.recall_floor,
            smoke.recall_floor
        );
        assert!(
            reference.max_latency_drift < smoke.max_latency_drift,
            "reference drift tolerance {} must be tighter than the smoke's {}",
            reference.max_latency_drift,
            smoke.max_latency_drift
        );
        assert!(
            reference.max_rss_growth < smoke.max_rss_growth,
            "reference RSS tolerance {} must be tighter than the smoke's {}",
            reference.max_rss_growth,
            smoke.max_rss_growth
        );
        assert_eq!(reference.duration, Duration::from_secs(48 * 60 * 60));
        assert_eq!(smoke.duration, Duration::from_secs(5));
    }

    #[test]
    fn the_duration_override_does_not_relax_the_reference_thresholds() {
        let reference = soak_config(true, None);
        let shortened = soak_config(true, Some(300));

        assert_eq!(shortened.duration, Duration::from_secs(300));
        assert_eq!(shortened.recall_floor, reference.recall_floor);
        assert_eq!(shortened.max_rss_growth, reference.max_rss_growth);
        assert_eq!(shortened.max_latency_drift, reference.max_latency_drift);
        assert_eq!(shortened.sample_every, reference.sample_every);
        // And the override still applies to the smoke.
        assert_eq!(soak_config(false, Some(7)).duration, Duration::from_secs(7));
    }

    #[test]
    fn a_shortened_reference_run_cannot_sample_enough_to_judge_a_trend() {
        // Why `soak_cmd` prints the sample count and the caveat: 300 s at one
        // sample per 5 minutes is a single sample, and the drift and leak
        // guards report PASS when a run gave them too few to compare.
        assert_eq!(planned_samples(&soak_config(true, Some(300))), 1);
        assert_eq!(planned_samples(&soak_config(true, None)), 576);
        assert_eq!(planned_samples(&soak_config(false, None)), 5);
    }
}
