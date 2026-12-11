//! Phase 2 smoke test — a small scale run against a live server.
//!
//! Set `BRAIN_EVAL_ENDPOINT` and the matching admin settings to attach to a
//! running server. With the endpoint unset, this test boots a disposable
//! `brain:<tag>` container and requires Docker, the `brain-models` volume,
//! `BRAIN_EMBED_OPENAI_KEY` and `BRAIN__LLM__API_KEY`. The image tag is
//! `BRAIN_EVAL_IMAGE_TAG` (default `latest`).
//!
//! ```bash
//! BRAIN_EVAL_ENDPOINT=127.0.0.1:18080 \
//! BRAIN_EVAL_ADMIN_SECRET=dev-admin-token \
//! BRAIN_EVAL_ADMIN_PORT=9092 \
//!   cargo test -p brain-eval --test all suites::scale_smoke:: -- --ignored --nocapture
//! ```
//!
//! It exercises the load generator, the latency probes, and the report math
//! against a real server. It asserts the report is *well-formed* — NOT that
//! the thresholds pass, since an emulated dev container is far slower than
//! the reference hardware the targets assume. Sustained ops/s is the
//! concurrent probe's measurement, covered by `throughput_live`.

#![cfg(not(miri))]

use brain_eval::blackbox::scale::{run_scale, ScaleConfig, Targets};
use brain_eval::client::harness::BrainEvalHarness;
use brain_eval::client::new_id;
use brain_eval::client::server::{DockerServerOpts, ServerHandle};
use std::time::Duration;

/// Resolve the test server, using these ports when it boots a container.
async fn server() -> ServerHandle {
    let tag = std::env::var("BRAIN_EVAL_IMAGE_TAG").unwrap_or_else(|_| "latest".to_string());
    ServerHandle::from_env_or_docker(DockerServerOpts {
        image_tag: tag,
        container_name: "brain-eval-scale-smoke".to_string(),
        data_port: 38134,
        metrics_port: 39104,
        // Distinct from the 19092 default, which collides with any other
        // live container still up.
        admin_port: 39134,
        health_timeout: Duration::from_secs(180),
        ..DockerServerOpts::default()
    })
    .await
    .expect("server should be reachable (external) or boot and become healthy (docker)")
}

#[tokio::test]
#[ignore = "live test with BRAIN_EVAL_ENDPOINT or Docker fallback (see module docs)"]
async fn scale_smoke_produces_a_well_formed_report() {
    let server = server().await;
    let harness =
        BrainEvalHarness::connect_minted(&server.key_minter(), server.endpoint(), new_id())
            .await
            .expect("connect to booted server");

    let cfg = ScaleConfig {
        ingest_n: 200,
        probe_n: 50,
        top_k: 10,
    };
    let report = run_scale(harness.client(), &cfg, &Targets::default())
        .await
        .expect("scale run");

    println!("{}", report.to_text());

    assert_eq!(report.ingested, cfg.ingest_n, "all memories should ingest");
    assert_eq!(report.latency.len(), 2, "encode + recall latency");
    for l in &report.latency {
        assert_eq!(l.samples, cfg.probe_n);
        assert!(l.p50_ms >= 0.0 && l.p99_ms >= l.p50_ms, "p99 >= p50 >= 0");
    }

    harness.close().await.expect("clean close");
}
