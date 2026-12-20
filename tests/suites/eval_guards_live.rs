//! Live trust guards for the two failure modes that can invalidate every
//! evaluation number: retrieval metrics ignoring wrong evidence, and writes
//! multiplying during request retries.
//!
//! Run with the `live` nextest profile and `--run-ignored ignored-only`.

use std::time::Duration;

use brain_db_sdk::wire::types::{
    EncodeRequest, MemoryListDirWire, MemoryListRequest, MemoryListSortWire, MemoryListStateWire,
    WaitMode,
};
use brain_db_sdk::CallOptions;
use brain_eval::bench::config::EvalArm;
use brain_eval::bench::datasets::smoke::SmokeBenchmark;
use brain_eval::bench::score::retrieval::RetrievalStats;
use brain_eval::client::server::{DockerServerOpts, ServerHandle};
use brain_eval::config::RunConfig;
use brain_eval::engine::{checked_service, EvalRunner, RunInputs};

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
#[ignore = "requires an external brain-server or Docker fallback with the model volume and both provider keys"]
async fn shuffled_retrieval_is_at_floor_and_below_measured() {
    let server = ServerHandle::from_env_or_docker(
        server_opts("mutation", 38110, 39210, 39220),
        &brain_eval::config::process_environment(),
    )
    .await
    .expect("server should be reachable (external) or boot and become healthy (docker)");
    let binding = server
        .service_binding()
        .await
        .expect("the admin plane mints a service principal");
    let reports = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("eval-guards-reports");
    let config = RunConfig::for_server(&binding)
        .set("scoring.mode", "retrieval")
        .set("select.limit", "12")
        .set("read.top_k", "100")
        .set("scheduler.fallback", "1")
        .set("run.arms", "none,oracle,shuffled")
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
        q: None,
        state: MemoryListStateWire::Current,
        pipeline: None,
        speaker: None,
        entity: None,
        session: None,
        ids: Vec::new(),
        ingested_from: None,
        ingested_to: None,
        act_as: None,
    }
}

async fn memory_count(client: &brain_db_sdk::BrainClient) -> usize {
    client
        .memory_list(&memory_list_request(), &CallOptions::default())
        .await
        .expect("memory list should succeed")
        .value
        .items
        .len()
}

/// Replayed writes must be one durable row, while a new idempotency key must still
/// create a new row; this protects tenant indexes from retry storms and also
/// prevents an implementation that rejects every write from passing.
#[tokio::test]
#[ignore = "requires a running brain-server; set BRAIN_EVAL_ENDPOINT"]
async fn encode_retry_storm_is_idempotent_by_idempotency_key() {
    let server = ServerHandle::from_env_or_docker(
        server_opts("idempotency", 38111, 39211, 39221),
        &brain_eval::config::process_environment(),
    )
    .await
    .expect("server should be reachable (external) or boot and become healthy (docker)");
    let space_id = *uuid::Uuid::new_v4().as_bytes();
    let harness = server
        .connect_fresh(space_id)
        .await
        .expect("connect to server");
    let client = harness.client();
    assert_eq!(
        memory_count(client).await,
        0,
        "fresh tenant space must be empty"
    );

    let text = "The retry-protection ledger uses a violet seal for account 73.";
    let options = CallOptions::for_retry();
    let request = EncodeRequest {
        text: text.to_string(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: None,
        wait: WaitMode::Ack,
        allow_duplicates: true,
    };

    let first = client
        .encode(&request, &options)
        .await
        .expect("first encode should succeed");
    for _ in 0..31 {
        let replay = client
            .encode(&request, &options)
            .await
            .expect("replayed encode should succeed");
        assert_eq!(
            replay.value.memory_id, first.value.memory_id,
            "the same idempotency key and payload must return the original memory ID"
        );
    }
    assert_eq!(
        memory_count(client).await,
        1,
        "32 identical writes must yield one memory"
    );

    let second = client
        .encode(&request, &CallOptions::for_retry())
        .await
        .expect("a new idempotency key should create a second memory");
    assert_ne!(
        second.value.memory_id, first.value.memory_id,
        "new idempotency key must create a new memory"
    );
    assert_eq!(
        memory_count(client).await,
        2,
        "new idempotency key must increase tenant count"
    );

    harness.close().await.expect("clean close");
    let _ = server.stop().await;
}
