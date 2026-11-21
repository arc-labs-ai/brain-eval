//! The system subcommands: `matrix`, `probe`, `acceptance`, `soak` and
//! `summary`.

use std::net::SocketAddr;
use std::process::ExitCode;

use brain_eval::bench::core::benchmark::Benchmark;
use brain_eval::bench::datasets::{
    beam::BeamBenchmark, dmr::DmrBenchmark, locomo::LocomoBenchmark, longmemeval::LongMemEvalS,
    smoke::SmokeBenchmark,
};
use brain_eval::blackbox::acceptance::{run_acceptance, AcceptanceConfig};
use brain_eval::blackbox::soak::{run_soak, SoakConfig};

use crate::args::resolve_datasets_dir;
use crate::console::print_metrics;

/// `brain-eval matrix` — inspect every dataset without a server or ingestion.
pub(crate) fn matrix_cmd() -> ExitCode {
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
pub(crate) async fn probe_cmd(
    benchmark: Option<&str>,
    external_endpoint: Option<SocketAddr>,
) -> ExitCode {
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
pub(crate) async fn acceptance_cmd(endpoint: SocketAddr, full: bool) -> ExitCode {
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
pub(crate) async fn soak_cmd(endpoint: SocketAddr) -> ExitCode {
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

/// `brain-eval summary <partial.jsonl>` — recompute the full metrics
/// from a streamed per-question results file. The runner streams every
/// graded question to `<output_dir>/<id>-<ts>.partial.jsonl` as it goes,
/// so even an interrupted run leaves a complete record to summarize.
pub(crate) fn summary_cmd(rest: &[String]) -> ExitCode {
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
}
