//! Phase 1 integration test for [`ServerHandle::start_docker`].
//!
//! Boots the production image (`brain:<tag>`) in a container, waits for
//! its healthcheck, drives one encode → recall round-trip through the
//! eval harness, then tears the container down.
//!
//! `#[ignore]`d: needs Docker, a `brain:<tag>` image, `BRAIN_EMBED_OPENAI_KEY`,
//! and `BRAIN__LLM__API_KEY`. Run explicitly:
//!
//! ```bash
//! cargo test --test server_boot -- --ignored --nocapture
//! ```
//!
//! Override the image tag with `BRAIN_EVAL_IMAGE_TAG` (default `latest`).

#![cfg(not(miri))]

use std::time::Duration;

use brain_db_sdk::{new_id, wire::types::LlmCredentialGetRequest, Auth, BrainClient};
use brain_eval::client::drain::wait_for_write_flush;
use brain_eval::client::harness::BrainEvalHarness;
use brain_eval::client::server::{DockerServerOpts, ServerHandle};

#[tokio::test]
#[ignore = "requires Docker, a brain:<tag> image, BRAIN_EMBED_OPENAI_KEY, and BRAIN__LLM__API_KEY"]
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
        .mint(new_id())
        .await
        .expect("mint an eval namespace key");
    let relay = BrainClient::connect(relay_endpoint, Auth::Token(token.into_bytes()))
        .await
        .expect("connect through the credential relay");
    let credential = relay
        .get_llm_credential(&LlmCredentialGetRequest { act_as: None })
        .await
        .expect("read the eval namespace credential")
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
    let space_id = brain_db_sdk::new_id();
    let harness =
        BrainEvalHarness::connect_minted(&server.key_minter(), server.endpoint(), space_id)
            .await
            .expect("connect to booted server");

    let request =
        brain_db_sdk::EncodeBuilder::new("the sky over Lisbon turned amber at dusk").build();
    harness
        .client()
        .encode(&request)
        .await
        .expect("encode against booted server");

    // ENCODE acks when the memory is durable, not when it is retrievable:
    // the extractor and statement-embed workers still have to run before the
    // graph reaches the read indexes. Without this barrier the recall below
    // races them and the assertion fails on timing rather than on behaviour.
    let drain = wait_for_write_flush(server.metrics_endpoint(), "server_boot").await;
    assert!(
        drain.flushed,
        "write pipeline did not settle within the barrier's cap; \
         recall below would be racing the extractor"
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
