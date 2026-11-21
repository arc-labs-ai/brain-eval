//! Live trust guards for the two failure modes that can invalidate every
//! evaluation number: retrieval metrics ignoring wrong evidence, and writes
//! multiplying during request retries.
//!
//! Run with the `live` nextest profile and `--run-ignored ignored-only`.
//! The mutation guard needs `BRAIN_EVAL_ARMS=measured,none,oracle,shuffled`.

use std::time::Duration;

use brain_db_sdk::wire::types::{
    EncodeRequest, MemoryListDirWire, MemoryListRequest, MemoryListSortWire,
    MemoryListTimeAxisWire, WaitMode,
};
use brain_db_sdk::EncodeBuilder;
use brain_eval::bench::config::{EvalArm, RunConfig};
use brain_eval::bench::datasets::smoke::SmokeBenchmark;
use brain_eval::bench::report::smoke_competitor_baselines;
use brain_eval::bench::score::retrieval::RetrievalStats;
use brain_eval::bench::EvalRunner;
use brain_eval::client::server::{DockerServerOpts, ServerHandle};

fn server_opts(name: &str, data_port: u16, metrics_port: u16, admin_port: u16) -> DockerServerOpts {
    let tag = std::env::var("BRAIN_EVAL_IMAGE_TAG").unwrap_or_else(|_| "latest".to_string());
    DockerServerOpts {
        image_tag: tag,
        container_name: format!("brain-eval-guards-{name}"),
        data_port,
        metrics_port,
        admin_port,
        health_timeout: Duration::from_secs(180),
        ..DockerServerOpts::default()
    }
}

fn retrieval_at_1(stats: Option<&RetrievalStats>) -> f64 {
    stats.map_or(0.0, |retrieval| retrieval.recall_at_1)
}

/// Wrong retrieved evidence must collapse the retrieval signal to the
/// no-memory floor; otherwise the benchmark can reward irrelevant context.
#[tokio::test]
#[ignore = "requires a running brain-server; set BRAIN_EVAL_ENDPOINT and BRAIN_EVAL_ARMS"]
async fn shuffled_retrieval_is_at_floor_and_below_measured() {
    let server = ServerHandle::from_env_or_docker(server_opts("mutation", 38110, 39210, 39220))
        .await
        .expect("server should be reachable (external) or boot and become healthy (docker)");
    let endpoint = server.endpoint();

    let mut config = RunConfig::from_env(endpoint).expect("BRAIN_EVAL_* configuration is valid");
    config.retrieval_only = true;
    config.max_questions = Some(12);
    config.repetitions = 1;
    config.concurrency = 1;
    config.reporters.clear();
    assert!(
        config.arms.contains(&EvalArm::Measured)
            && config.arms.contains(&EvalArm::None)
            && config.arms.contains(&EvalArm::Oracle)
            && config.arms.contains(&EvalArm::Shuffled),
        "set BRAIN_EVAL_ARMS=measured,none,oracle,shuffled so all retrieval controls run"
    );

    let report = EvalRunner::new(config, smoke_competitor_baselines)
        .run(&SmokeBenchmark)
        .await
        .expect("smoke benchmark should complete");

    let measured = report
        .arms
        .iter()
        .find(|arm| arm.arm == EvalArm::Measured)
        .expect("measured arm report");
    let floor = report
        .arms
        .iter()
        .find(|arm| arm.arm == EvalArm::None)
        .expect("none arm report");
    let shuffled = report
        .arms
        .iter()
        .find(|arm| arm.arm == EvalArm::Shuffled)
        .expect("shuffled arm report");

    let measured_score = retrieval_at_1(measured.metrics.retrieval.as_ref());
    let floor_score = retrieval_at_1(floor.metrics.retrieval.as_ref());
    let shuffled_score = retrieval_at_1(shuffled.metrics.retrieval.as_ref());
    assert!(
        shuffled_score <= measured_score,
        "wrong memories must not beat measured retrieval: shuffled={shuffled_score:.4}, measured={measured_score:.4}"
    );
    assert!(
        shuffled_score <= floor_score + 0.15,
        "wrong memories must stay near the no-memory floor: shuffled={shuffled_score:.4}, floor={floor_score:.4}"
    );

    let _ = server.stop().await;
}

fn memory_list_request() -> MemoryListRequest {
    MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Asc,
        limit: 100,
        cursor: Vec::new(),
        kinds: Vec::new(),
        include_tombstoned: false,
        time_axis: MemoryListTimeAxisWire::Created,
        from_unix_nanos: 0,
        to_unix_nanos: 0,
        salience_min: 0.0,
        salience_max: 1.0,
        text_contains: String::new(),
        act_as: None,
    }
}

async fn memory_count(client: &brain_db_sdk::BrainClient) -> usize {
    client
        .memory_list(&memory_list_request())
        .await
        .expect("memory list should succeed")
        .len()
}

/// Replayed writes must be one durable row, while a new request ID must still
/// create a new row; this protects tenant indexes from retry storms and also
/// prevents an implementation that rejects every write from passing.
#[tokio::test]
#[ignore = "requires a running brain-server; set BRAIN_EVAL_ENDPOINT"]
async fn encode_retry_storm_is_idempotent_by_request_id() {
    let server = ServerHandle::from_env_or_docker(server_opts("idempotency", 38111, 39211, 39221))
        .await
        .expect("server should be reachable (external) or boot and become healthy (docker)");
    let space_id = brain_db_sdk::new_id();
    let harness = brain_eval::client::harness::BrainEvalHarness::connect_minted(
        &server.key_minter(),
        server.endpoint(),
        space_id,
    )
    .await
    .expect("connect to server");
    let client = harness.client();
    assert_eq!(
        memory_count(client).await,
        0,
        "fresh tenant space must be empty"
    );

    let text = "The retry-protection ledger uses a violet seal for account 73.";
    let request_id = brain_db_sdk::new_id();
    let request = EncodeRequest {
        text: text.to_string(),
        session_id: 0,
        request_id,
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: WaitMode::Derived,
        allow_duplicates: true,
    };

    let first = client
        .encode(&request)
        .await
        .expect("first encode should succeed");
    for _ in 0..31 {
        let replay = client
            .encode(&request)
            .await
            .expect("replayed encode should succeed");
        assert_eq!(
            replay.memory_id, first.memory_id,
            "the same request ID and payload must return the original memory ID"
        );
    }
    assert_eq!(
        memory_count(client).await,
        1,
        "32 identical writes must yield one memory"
    );

    let second_request = EncodeBuilder::new(text)
        .wait(WaitMode::Derived)
        .allow_duplicates(true)
        .build();
    assert_ne!(second_request.request_id, request_id);
    let second = client
        .encode(&second_request)
        .await
        .expect("a new request ID should create a second memory");
    assert_ne!(
        second.memory_id, first.memory_id,
        "new request ID must create a new memory"
    );
    assert_eq!(
        memory_count(client).await,
        2,
        "new request ID must increase tenant count"
    );

    harness.close().await.expect("clean close");
    let _ = server.stop().await;
}
