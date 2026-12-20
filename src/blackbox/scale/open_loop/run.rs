//! Corpus preparation and the reclaim-latency benchmark run.

use std::net::SocketAddr;
use std::time::Duration;

use brain_db_sdk::retry::{with_retry, RetryPolicy};
use brain_db_sdk::wire::types::{ExtractionMode, SpaceCreateRequest};
use brain_db_sdk::CallOptions;
use brain_db_sdk::{
    Auth, BrainClient, BrainError, ClientConfig, EncodeBuilder, ForgetBuilder, RecallBuilder,
};
use futures::future::try_join_all;
use tokio::time::Instant;
use uuid::Uuid;

use super::super::LoadGenerator;
use super::reclaim::{measure_reclaim, scrape_boundary};
use super::report::PhaseReport;
use super::schedule::{drive, issue_with_admission_retry, Connections, Issue, Timeline, Verb};
use super::{OpenLoopConfig, OpenLoopError, OpenLoopReport, MEASURED_PHASES, REQUEST_TIMEOUT};
use crate::client::admin::AdminClient;
use crate::client::auth::KeyMinter;

const RUN_NOW: &str = "/v1/workers/frame_reclaim/run-now";
const PREPARE_RETRY: RetryPolicy = RetryPolicy {
    max_attempts: 60,
    base_delay: Duration::from_millis(100),
    max_delay: Duration::from_secs(10),
    max_total_wait: Duration::from_secs(600),
};

async fn connect(
    endpoint: SocketAddr,
    minter: &KeyMinter,
    space: Uuid,
) -> Result<BrainClient, OpenLoopError> {
    let token = minter.mint(*space.as_bytes()).await?;
    let mut config = ClientConfig::new(Auth::Token(token.into_bytes()));
    config.request_timeout = Some(REQUEST_TIMEOUT);
    Ok(BrainClient::connect_with(endpoint, config).await?)
}

/// Load a fresh corpus and hard-forget every second memory in each space.
/// The supplied recall space contains both live and dead frames for reclaim.
pub async fn prepare_reclaim_corpus(
    endpoint: SocketAddr,
    minter: &KeyMinter,
    recall_space: Uuid,
    memories: usize,
    spaces: usize,
) -> Result<(), OpenLoopError> {
    if spaces == 0 || memories / 2 < spaces {
        return Err(OpenLoopError::Config(
            "preparation requires at least one space and at least two memories per space",
        ));
    }
    try_join_all((0..spaces).map(|index| async move {
        let space = if index == 0 {
            recall_space
        } else {
            Uuid::new_v4()
        };
        let client = connect(endpoint, minter, space).await?;
        let prepared = async {
            client
                .create_space(
                    &SpaceCreateRequest {
                        metadata: None,
                        extraction: ExtractionMode::Enabled,
                        act_as: None,
                    },
                    &CallOptions::default(),
                )
                .await?;
            let mut forgotten = Vec::new();
            for (local_index, i) in (index..memories).step_by(spaces).enumerate() {
                let request = EncodeBuilder::new(LoadGenerator::memory(i))
                    .wait_derived()
                    .build();
                let response = with_retry(&PREPARE_RETRY, |options| {
                    let client = &client;
                    let request = &request;
                    async move { client.encode(request, &options).await }
                })
                .await?;
                if local_index % 2 == 1 {
                    forgotten.push(response.value.memory_id);
                }
            }
            for id in forgotten {
                let request = ForgetBuilder::new(id).hard().build();
                with_retry(&PREPARE_RETRY, |options| {
                    let client = &client;
                    let request = &request;
                    async move { client.forget(request, &options).await }
                })
                .await?;
            }
            Ok::<_, BrainError>(())
        }
        .await;
        let closed = client.close().await;
        prepared?;
        closed?;
        Ok::<_, OpenLoopError>(())
    }))
    .await?;
    Ok(())
}

pub fn validate_config(cfg: &OpenLoopConfig) -> Result<(), OpenLoopError> {
    if cfg.recall_rate == 0 || cfg.max_in_flight == 0 {
        return Err(OpenLoopError::Config(
            "recall rate and in-flight bound must be positive",
        ));
    }
    if cfg.baseline.is_zero() || cfg.reclaim.is_zero() || cfg.reclaim_every.is_zero() {
        return Err(OpenLoopError::Config(
            "baseline, reclaim, and reclaim interval must be positive",
        ));
    }
    if cfg.reclaim_every >= cfg.reclaim {
        return Err(OpenLoopError::Config(
            "--reclaim-every-secs must be shorter than --reclaim-secs",
        ));
    }
    if cfg.metrics_timeout.is_zero() {
        return Err(OpenLoopError::Config("metrics timeout must be positive"));
    }
    if !cfg.max_p99_ratio.is_finite() || cfg.max_p99_ratio <= 0.0 {
        return Err(OpenLoopError::Config(
            "p99 ratio limit must be finite and positive",
        ));
    }
    Ok(())
}

/// Benchmark a populated recall space. Writes use a fresh space in the same namespace.
pub async fn run_reclaim_latency(
    endpoint: SocketAddr,
    minter: &KeyMinter,
    admin: &AdminClient,
    recall_space: Uuid,
    cfg: &OpenLoopConfig,
) -> Result<OpenLoopReport, OpenLoopError> {
    validate_config(cfg)?;
    if !admin.has_secret() {
        return Err(OpenLoopError::Config(
            "reclaim requires BRAIN_EVAL_ADMIN_SECRET",
        ));
    }
    let recall = connect(endpoint, minter, recall_space).await?;
    let encode_space = (cfg.encode_rate > 0).then(Uuid::new_v4);
    let encode = match encode_space {
        Some(space) => {
            let client = connect(endpoint, minter, space).await?;
            client
                .create_space(
                    &SpaceCreateRequest {
                        metadata: None,
                        extraction: ExtractionMode::Enabled,
                        act_as: None,
                    },
                    &CallOptions::default(),
                )
                .await?;
            Some(client)
        }
        None => None,
    };
    let stream_limit =
        |client: &BrainClient| client.connection().server_features.max_concurrent_streams;
    let connections = Connections::new(stream_limit(&recall), encode.as_ref().map(stream_limit));
    let timeline = Timeline::new(Instant::now(), cfg)?;
    let op = |issue: Issue| {
        let recall = &recall;
        let encode = encode.as_ref();
        async move {
            match (issue.verb, encode) {
                (Verb::Recall, _) => {
                    let cue = LoadGenerator::cue(issue.sequence as usize);
                    let req = RecallBuilder::new(cue)
                        .max_results(10)
                        .include_text(false)
                        .build();
                    issue_with_admission_retry(|| async {
                        recall
                            .recall(&req, &CallOptions::default())
                            .await
                            .map(|_| ())
                    })
                    .await
                }
                (Verb::Encode, Some(client)) => {
                    let text = format!(
                        "Reclaim latency write {}: {}",
                        issue.sequence,
                        LoadGenerator::memory(issue.sequence as usize)
                    );
                    let req = EncodeBuilder::new(text).build();
                    issue_with_admission_retry(|| async {
                        client
                            .encode(&req, &CallOptions::default())
                            .await
                            .map(|_| ())
                    })
                    .await
                }
                (Verb::Encode, None) => (false, Err("encode stream has no client".into())),
            }
        }
    };
    let (samples, metrics) = tokio::try_join!(
        async { Ok(drive(&timeline, cfg, connections.caps(cfg.max_in_flight), op).await) },
        measure_reclaim(
            &timeline,
            cfg,
            |at, label| scrape_boundary(cfg.metrics_endpoint, at, label, cfg.metrics_timeout),
            async || matches!(admin.post_empty(RUN_NOW).await, Ok(response) if response.is_success()),
        ),
    )?;
    let phases = MEASURED_PHASES.map(|phase| {
        let samples = &samples[phase.index()];
        let metrics = metrics[phase.index()];
        PhaseReport {
            phase,
            recall: samples[Verb::Recall.index()].report(),
            encode: encode_space.map(|_| samples[Verb::Encode.index()].report()),
            rss: metrics.rss,
            reclaim: metrics.reclaim,
            scrape_failures: metrics.scrape_failures,
            scrape_max_ms: metrics.scrape_max_ms,
            opening_snapshot_ms: metrics.opening_snapshot_ms,
            run_now: metrics.run_now,
        }
    });
    recall.close().await?;
    if let Some(client) = encode {
        client.close().await?;
    }
    Ok(OpenLoopReport::new(
        cfg.clone(),
        recall_space,
        encode_space,
        connections,
        phases,
    ))
}
