//! Typed-graph scenarios against a live `brain-server`.
//!
//! External mode uses `BRAIN_EVAL_ENDPOINT` and a matching admin bearer
//! secret. Set `BRAIN_EVAL_ADMIN_PORT` to the external server's admin port:
//!
//! ```bash
//! BRAIN_EVAL_ENDPOINT=127.0.0.1:9090 \
//! BRAIN_EVAL_ADMIN_SECRET=dev-admin-token \
//! BRAIN_EVAL_ADMIN_PORT=9092 \
//!   cargo test -p brain-eval --test all suites::typed_graph_external:: -- --ignored --nocapture
//! ```
//!
//! With `BRAIN_EVAL_ENDPOINT` unset, the suite boots `brain:latest`.
//! Docker mode requires Docker, the image, the `brain-models` volume,
//! `BRAIN_EMBED_OPENAI_KEY`, and `BRAIN__LLM__API_KEY`.

#![cfg(not(miri))]

use std::time::Duration;

use brain_eval::client::server::{DockerServerOpts, ServerHandle};

use brain_eval::blackbox::system::run_typed_graph_scenarios;

/// Container defaults for Docker mode.
fn server_opts() -> DockerServerOpts {
    DockerServerOpts {
        container_name: "brain-eval-tg-external".to_string(),
        data_port: 38093,
        metrics_port: 39113,
        admin_port: 39123,
        health_timeout: Duration::from_secs(180),
        ..DockerServerOpts::default()
    }
}

#[tokio::test]
#[ignore = "external mode requires BRAIN_EVAL_ENDPOINT and its admin secret; Docker mode requires brain:latest, brain-models, and both provider keys"]
async fn typed_graph_scenarios_against_external_server() {
    let server =
        ServerHandle::from_env_or_docker(server_opts(), &brain_eval::config::process_environment())
            .await
            .expect("server should be reachable (external) or boot and become healthy (docker)");

    let outcomes = run_typed_graph_scenarios(&server).await;

    assert!(
        !outcomes.is_empty(),
        "expected typed-graph scenarios to run"
    );
    let mut failed = Vec::new();
    for o in &outcomes {
        println!(
            "  [{}] {} — {}",
            if o.passed { "PASS" } else { "FAIL" },
            o.name,
            o.detail
        );
        if !o.passed {
            failed.push(o.name);
        }
    }
    assert!(
        failed.is_empty(),
        "typed-graph scenarios failed: {failed:?}"
    );
}
