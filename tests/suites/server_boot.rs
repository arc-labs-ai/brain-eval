//! Phase 1 integration test for [`ServerHandle::start_docker`].
//!
//! Boots the production image (`brain:<tag>`) in a container, waits for
//! its healthcheck, verifies that a write produces HyPE question vectors,
//! recalls the write, then tears the container down.
//!
//! `#[ignore]`d: needs Docker, a `brain:<tag>` image, the `brain-models`
//! volume, `BRAIN_EMBED_OPENAI_KEY`, and `BRAIN__LLM__API_KEY`. Run explicitly:
//!
//! ```bash
//! cargo test --test all suites::server_boot::start_docker_boots_a_usable_server -- --ignored --nocapture
//! ```
//!
//! Override the image tag with `BRAIN_EVAL_IMAGE_TAG` (default `latest`).

#![cfg(not(miri))]

use std::time::Duration;

use brain_db_sdk::{wire::types::LlmCredentialGetRequest, Auth, BrainClient, CallOptions};
use brain_eval::client::drain::drain_write_path;
use brain_eval::client::harness::BrainEvalHarness;
use brain_eval::client::server::{DockerServerOpts, ServerHandle};

#[tokio::test]
#[ignore = "requires Docker, a brain:<tag> image, the brain-models volume, BRAIN_EMBED_OPENAI_KEY, and BRAIN__LLM__API_KEY"]
async fn start_docker_boots_a_usable_server() {
    let tag = std::env::var("BRAIN_EVAL_IMAGE_TAG").unwrap_or_else(|_| "latest".to_string());
    // Non-default ports so the test never collides with a `just
    // serve-local` / `brain-local` container already on 18080/19091.
    let opts = DockerServerOpts {
        image_tag: tag,
        container_name: "brain-eval-boot-test".to_string(),
        data_port: 28080,
        metrics_port: 29091,
        admin_port: 29092,
        health_timeout: Duration::from_secs(180),
        ..DockerServerOpts::default()
    };

    let server = ServerHandle::start_docker(opts)
        .await
        .expect("server should boot and become healthy");
    let relay_endpoint = server
        .credential_endpoint()
        .expect("docker server should publish the credential relay");
    let token = server
        .key_minter()
        .mint(*uuid::Uuid::new_v4().as_bytes())
        .await
        .expect("mint an eval namespace key");
    let relay = BrainClient::connect(relay_endpoint, Auth::Token(token.into_bytes()))
        .await
        .expect("connect through the credential relay");
    let credential = relay
        .get_llm_credential(
            &LlmCredentialGetRequest { act_as: None },
            &CallOptions::default(),
        )
        .await
        .expect("read the eval namespace credential")
        .value
        .credential
        .expect("the eval namespace must have a registered credential");
    let expected_model = std::env::var("BRAIN__LLM__MODEL")
        .ok()
        .filter(|model| !model.trim().is_empty())
        .unwrap_or_else(|| "gpt-4o-mini".to_owned());
    assert_eq!(credential.model, expected_model);
    relay.close().await.expect("close the relay client");

    // Drive a real round-trip through the harness against the booted server.
    // Mint a data-plane key through the booted server's admin plane.
    let space_id = *uuid::Uuid::new_v4().as_bytes();
    let harness =
        BrainEvalHarness::connect_minted(&server.key_minter(), server.endpoint(), space_id)
            .await
            .expect("connect to booted server");

    let request =
        brain_db_sdk::EncodeBuilder::new("the sky over Lisbon turned amber at dusk").build();
    harness
        .client()
        .encode(&request, &CallOptions::default())
        .await
        .expect("encode against booted server");

    let drain = drain_write_path(server.metrics_endpoint(), "server_boot").await;
    drain
        .require_settled()
        .expect("write pipeline should settle before recall");
    // This fresh container has one write, so its HyPE vectors belong to it.
    assert!(
        drain.hype_written > 0,
        "expected the namespace provider to generate at least one indexed HyPE question"
    );

    let recall = harness
        .recall("amber dusk over Lisbon", 5)
        .await
        .expect("recall against booted server");
    assert!(
        !recall.memories.is_empty(),
        "expected the just-encoded memory to be recallable"
    );

    harness.close().await.expect("clean harness close");
    server.stop().await;
}
