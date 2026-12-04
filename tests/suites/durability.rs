//! Durability scenarios for crash recovery and graceful shutdown.
//!
//! Each test boots `brain:<tag>` twice on its own persistent volume.
//! The tests require Docker, the image, the `brain-models` volume,
//! `BRAIN_EMBED_OPENAI_KEY`, and `BRAIN__LLM__API_KEY`.
//! Set `BRAIN_EVAL_IMAGE_TAG` to select a tag other than `latest`.
//!
//! ```bash
//! cargo test -p brain-eval --test all durability:: -- --ignored --nocapture
//! ```

#![cfg(not(miri))]

use std::time::Duration;

use brain_eval::blackbox::system::{graceful_shutdown_drain, restart_recovery};
use brain_eval::client::server::DockerServerOpts;

#[tokio::test]
#[ignore = "requires Docker, brain:<tag>, brain-models, BRAIN_EMBED_OPENAI_KEY, and BRAIN__LLM__API_KEY"]
async fn restart_recovery_no_data_loss() {
    let tag = std::env::var("BRAIN_EVAL_IMAGE_TAG").unwrap_or_else(|_| "latest".to_string());
    let opts = DockerServerOpts {
        image_tag: tag,
        container_name: "brain-eval-recovery".to_string(),
        data_port: 38130,
        metrics_port: 39132,
        admin_port: 39130,
        data_volume: Some("brain-eval-recovery-data".to_string()),
        health_timeout: Duration::from_secs(180),
        ..DockerServerOpts::default()
    };

    let outcome = restart_recovery(opts).await;
    println!(
        "  [{}] {} — {}",
        if outcome.passed { "PASS" } else { "FAIL" },
        outcome.name,
        outcome.detail
    );
    assert!(outcome.passed, "{}", outcome.detail);
}

/// Graceful-shutdown-drain scaffold: no data loss after a SIGTERM stop; the
/// derivation-drain behaviour is advisory (observed, not gated). Distinct
/// ports/name/volume from `restart_recovery` so the two can run back to back.
#[tokio::test]
#[ignore = "requires Docker, brain:<tag>, brain-models, BRAIN_EMBED_OPENAI_KEY, and BRAIN__LLM__API_KEY"]
async fn graceful_shutdown_drains_without_loss() {
    let tag = std::env::var("BRAIN_EVAL_IMAGE_TAG").unwrap_or_else(|_| "latest".to_string());
    let opts = DockerServerOpts {
        image_tag: tag,
        container_name: "brain-eval-drain".to_string(),
        data_port: 38131,
        metrics_port: 39133,
        admin_port: 39131,
        data_volume: Some("brain-eval-drain-data".to_string()),
        health_timeout: Duration::from_secs(180),
        ..DockerServerOpts::default()
    };

    let outcome = graceful_shutdown_drain(opts).await;
    let tag = if outcome.advisory {
        "OBSERVE"
    } else if outcome.passed {
        "PASS"
    } else {
        "FAIL"
    };
    println!("  [{tag}] {} — {}", outcome.name, outcome.detail);
    // Only a broken safe invariant (data loss) fails the run; the drain
    // observation is advisory.
    assert!(outcome.passed || outcome.advisory, "{}", outcome.detail);
}
