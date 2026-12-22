//! End-to-end test of the full `EvalRunner` against a live `brain-server`,
//! acting through a service principal the admin plane mints. External mode
//! uses `BRAIN_EVAL_ENDPOINT` and a matching admin bearer secret, and the
//! namespace must already hold its LLM credential:
//!
//! ```bash
//! BRAIN_EVAL_ENDPOINT=127.0.0.1:9090 \
//! BRAIN_EVAL_ADMIN_SECRET=dev-admin-token \
//! BRAIN_EVAL_ADMIN_PORT=9092 \
//!   cargo test -p brain-eval --test all suites::runner_e2e:: -- --ignored --nocapture
//! ```
//!
//! With `BRAIN_EVAL_ENDPOINT` unset, the suite boots `brain:latest`.
//! Docker mode requires Docker, the image, the `brain-models` volume,
//! `BRAIN_EMBED_OPENAI_KEY`, and `BRAIN__LLM__API_KEY`.
//!
//! Unlike `basic_e2e` (which drives the harness directly), this runs
//! the complete runner: load → group → ingest-once → recall →
//! synthesize → judge → aggregate, on the compiled-in smoke corpus.
//! It asserts the run is structurally sound and prints the headline
//! numbers (Recall@1 / @5 / accuracy) so a human reading `--nocapture`
//! sees Brain's actual retrieval quality. A hard target lives in the
//! regression tier (follow-up); this tier proves the real vertical
//! works and produces non-degenerate numbers.

use std::time::Duration;

use brain_eval::client::server::{DockerServerOpts, ServerHandle};

use brain_eval::bench::datasets::smoke::SmokeBenchmark;
use brain_eval::config::RunConfig;
use brain_eval::engine::{checked_service, EvalRunner, RunInputs};

/// Container defaults for Docker mode.
fn server_opts() -> DockerServerOpts {
    DockerServerOpts {
        container_name: "brain-eval-runner".to_string(),
        data_port: 38092,
        metrics_port: 39112,
        admin_port: 39122,
        health_timeout: Duration::from_secs(180),
        ..DockerServerOpts::default()
    }
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "external mode requires BRAIN_EVAL_ENDPOINT and its admin secret; Docker mode requires brain:latest, brain-models, and both provider keys"]
async fn smoke_benchmark_runs_against_live_server() {
    let server =
        ServerHandle::from_env_or_docker(server_opts(), &brain_eval::config::process_environment())
            .await
            .expect("server should be reachable (external) or boot and become healthy (docker)");
    let addr = server.endpoint();

    let binding = server
        .service_binding()
        .await
        .expect("the admin plane mints a service principal");
    let reports = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("runner-e2e-reports");
    let config = RunConfig::for_server(&binding)
        .set("select.limit", "all")
        .set("read.top_k", "100")
        .set("repeat.count", "3")
        .set("output.dir", reports.display().to_string())
        .build()
        .expect("the run settings resolve");
    let (service, pools) = checked_service(&config)
        .await
        .expect("the service principal passes preflight");
    let inputs = RunInputs::from_config(&config).expect("the run inputs resolve");

    let report = EvalRunner::new(&inputs, service)
        .expect("the runner binds the service")
        .with_pools(pools)
        .run(&SmokeBenchmark)
        .await
        .expect("smoke benchmark should run end-to-end against the server");

    let m = &report.metrics;
    assert_eq!(m.total_questions, 12, "all 12 smoke questions ran");
    assert_eq!(m.graded_questions, 12, "all smoke questions were graded");
    assert_eq!(m.ingestion_errors, 0, "no ingest failures expected");
    assert_eq!(m.retrieval_errors, 0, "no recall failures expected");

    let r = m
        .retrieval
        .as_ref()
        .expect("retrieval stats present (the corpus is non-empty)");
    let accuracy = m
        .accuracy
        .map_or_else(|| "unavailable".to_owned(), |value| format!("{value:.4}"));

    eprintln!("=== smoke @ {addr} ===");
    eprintln!("accuracy  : {accuracy}");
    eprintln!("mrr       : {:.4}", r.mrr);

    // The smoke corpus is tiny and each gold is distinctive, so a
    // healthy substrate should surface every gold within the top 5. The
    // rank inside the top 5 depends on the server's rerank config, so MRR is
    // printed, not gated.
    let in_top_five = report
        .per_question
        .iter()
        .filter(|q| {
            let gold = q.ground_truth.to_lowercase();
            q.retrieved_memory_contents
                .iter()
                .take(5)
                .any(|memory| memory.to_lowercase().contains(&gold))
        })
        .count();
    assert!(
        in_top_five * 10 >= report.per_question.len() * 9,
        "at least 90% of smoke golds should rank in the top 5, got {in_top_five}/{}",
        report.per_question.len(),
    );
}
