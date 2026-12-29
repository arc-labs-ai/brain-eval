//! `diag probe`: the single controlled probe or a staged benchmark probe.

use std::net::SocketAddr;
use std::process::ExitCode;

use brain_eval::bench::core::benchmark::Benchmark;
use brain_eval::bench::datasets::{
    beam::BeamBenchmark, dmr::DmrBenchmark, locomo::LocomoBenchmark, longmemeval::LongMemEvalS,
    smoke::SmokeBenchmark,
};
use brain_eval::bench::probe::staged::{run_prepared_staged, PreparedStagedProbe};
use brain_eval::cli::ProbeArgs;
use brain_eval::client::server::finish_probe;
use brain_eval::client::{auth::KeyMinter, ServerHandle};
use brain_eval::config::process_environment;

/// `brain-eval diag probe` — one controlled write and one controlled read,
/// with a stage-by-stage "what we wanted vs what we got" table: the system
/// smoke test before a full eval.
///
/// It targets a running server (`--endpoint`, default `127.0.0.1:9090`),
/// whose namespaces must have LLM credentials registered. `--self-boot`
/// boots a throwaway `brain:latest` container instead; it needs
/// `BRAIN_EMBED_OPENAI_KEY` for embeddings and `BRAIN__LLM__API_KEY` for
/// namespace registration, which [`ServerHandle::start_docker`] registers
/// through an in-container loopback relay, never the container environment.
/// A self-booted probe exits 1 if removal cannot be confirmed;
/// `--keep-server` leaves the container running for reuse.
///
/// Without BENCH it is a single controlled write and read (a correctness
/// gate). With BENCH it is a staged per-stage run whose report is the
/// deliverable, so it exits 0 whatever the per-question verdicts;
/// `--max-questions` caps it.
pub async fn probe_cmd(args: &ProbeArgs) -> ExitCode {
    use brain_eval::client::DockerServerOpts;

    let environment = process_environment();

    // Validate the benchmark name before booting anything.
    let bench: Option<Box<dyn Benchmark>> = match args.bench() {
        None => None,
        Some("smoke") => Some(Box::new(SmokeBenchmark)),
        Some("locomo") => Some(Box::new(LocomoBenchmark)),
        Some("beam") => Some(Box::new(BeamBenchmark)),
        Some("longmemeval-s") => Some(Box::new(LongMemEvalS)),
        Some("dmr") => Some(Box::new(DmrBenchmark)),
        Some(other) => {
            eprintln!(
                "probe: unknown benchmark '{other}' (supported: smoke, locomo, beam, longmemeval-s, dmr)"
            );
            return ExitCode::from(2);
        }
    };

    let staged = match bench {
        Some(benchmark) => match PreparedStagedProbe::from_environment(&environment) {
            Ok(prepared) => Some((benchmark, prepared)),
            Err(error) => {
                eprintln!("error: probe {error}");
                return ExitCode::from(1);
            }
        },
        None => None,
    };

    let reuse_space = args.reuse_space();
    let keep = args.keep_server();

    // Resolve the server: external (named) or self-boot Docker. Also the
    // metrics-plane address, used to drain the async write pipeline before
    // reading.
    let (endpoint, minter, mut handle, metrics_addr) = match args.endpoint() {
        Some(ep) => {
            let metrics = SocketAddr::new(ep.ip(), args.metrics_port());
            (ep, KeyMinter::external(ep, &environment), None, metrics)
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
            match ServerHandle::start_docker(opts, &environment).await {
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
            let max_q = args.max_questions();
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

    if keep && handle.is_some() {
        println!();
        println!("server kept for reuse (data lives only while it runs):");
        println!(
            "  reads-only re-run: BRAIN_EVAL_ADMIN_SECRET=eval-admin-secret BRAIN_EVAL_ADMIN_PORT=19092 \\
    brain-eval diag probe <bench> --endpoint 127.0.0.1:18080 --metrics-port 19091 \\
    --reuse-space <space printed above>"
        );
        println!("  stop when done:    docker rm -fv brain-eval-server");
    }

    finish_probe(if keep { None } else { handle }, result, is_staged).await
}
