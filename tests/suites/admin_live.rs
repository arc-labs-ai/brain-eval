//! Operator-admin acceptance scenarios ("E7"): the historical audit log
//! (`GET /v1/audit`), derived-index rebuild
//! (`POST /v1/rebuild[-ann]`), and metrics-family completeness (`/metrics`).
//!
//! External mode uses `BRAIN_EVAL_ENDPOINT` and requires a reachable admin
//! and metrics plane. Set the matching admin bearer secret and ports:
//!
//! ```bash
//! BRAIN_EVAL_ENDPOINT=127.0.0.1:9090 \
//! BRAIN_EVAL_ADMIN_SECRET=dev-admin-token \
//! BRAIN_EVAL_ADMIN_PORT=9092 \
//! BRAIN_EVAL_METRICS_PORT=9091 \
//!   cargo test -p brain-eval --test all suites::admin_live:: -- --ignored --nocapture
//! ```
//!
//! With `BRAIN_EVAL_ENDPOINT` unset, the suite boots `brain:latest` and
//! configures the admin and metrics endpoints itself. Docker mode requires
//! Docker, the image, the `brain-models` volume, `BRAIN_EMBED_OPENAI_KEY`,
//! and `BRAIN__LLM__API_KEY`.

#![cfg(not(miri))]

use std::time::Duration;

use brain_eval::client::server::{DockerServerOpts, ServerHandle};

use brain_eval::blackbox::system::run_admin_scenarios;

/// Container defaults for Docker mode.
fn server_opts() -> DockerServerOpts {
    DockerServerOpts {
        container_name: "brain-eval-admin".to_string(),
        data_port: 38090,
        metrics_port: 39110,
        admin_port: 39120,
        health_timeout: Duration::from_secs(180),
        ..DockerServerOpts::default()
    }
}

#[tokio::test]
#[ignore = "external mode requires BRAIN_EVAL_ENDPOINT and reachable admin and metrics planes; Docker mode requires brain:latest, brain-models, and both provider keys"]
async fn admin_scenarios_against_external_server() {
    let server =
        ServerHandle::from_env_or_docker(server_opts(), &brain_eval::config::process_environment())
            .await
            .expect("server should be reachable (external) or boot and become healthy (docker)");

    let outcomes = run_admin_scenarios(&server).await;

    assert!(!outcomes.is_empty(), "expected admin scenarios to run");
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
    assert!(failed.is_empty(), "admin scenarios failed: {failed:?}");
}
