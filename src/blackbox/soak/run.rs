//! The soak loop and its known-answer recall-drift probe.

use brain_db_sdk::wire::types::EncodeRequest;
use brain_db_sdk::CallOptions;
use brain_db_sdk::{EncodeBuilder, RecallBuilder};
use tokio::time::Instant;

use super::{SoakConfig, SoakReport, SoakSample};
use crate::blackbox::latency::{millis, percentile};
use crate::blackbox::marker::hex16;
use crate::client::harness::{BrainEvalHarness, HarnessError};
use crate::client::metrics::PrometheusMetrics;
use crate::client::server::ServerHandle;

/// Run the soak against `server` for `cfg.duration`.
pub async fn run_soak(server: &ServerHandle, cfg: &SoakConfig) -> Result<SoakReport, HarnessError> {
    let harness = server.connect().await?;
    let salt = hex16(harness.space_id());

    let start = Instant::now();
    let mut next_sample = start + cfg.sample_every;
    let mut samples = Vec::new();
    let mut encodes = 0u64;
    let mut recalls = 0u64;
    let mut errors = 0u64;
    let mut seq = 0usize;
    // Per-window op latencies, drained into each sample's p99.
    let mut window_ms: Vec<f64> = Vec::new();

    while start.elapsed() < cfg.duration {
        // One work batch: interleave encodes and recalls, timing each op.
        for _ in 0..cfg.batch {
            let text = format!("soak {salt} item {seq}: steady-state workload note");
            seq += 1;
            let enc = EncodeBuilder::new(text.as_str()).build();
            let t = Instant::now();
            match harness.client().encode(&enc, &CallOptions::default()).await {
                Ok(_) => {
                    encodes += 1;
                    window_ms.push(millis(t.elapsed()));
                }
                Err(_) => errors += 1,
            }
            let cue = format!("soak {salt} item {}", seq.saturating_sub(1));
            let rec = RecallBuilder::new(cue.as_str())
                .max_results(cfg.top_k)
                .include_text(false)
                .build();
            let t = Instant::now();
            match harness.client().recall(&rec, &CallOptions::default()).await {
                Ok(_) => {
                    recalls += 1;
                    window_ms.push(millis(t.elapsed()));
                }
                Err(_) => errors += 1,
            }
        }

        if Instant::now() >= next_sample {
            let recall_at_1 = drift_probe(&harness, &salt, samples.len(), cfg.top_k).await;
            let p99_ms = percentile(&mut window_ms, 0.99);
            window_ms.clear();
            let rss_bytes = match cfg.metrics_endpoint {
                Some(addr) => PrometheusMetrics::scrape(addr)
                    .await
                    .ok()
                    .and_then(|m| m.get("process_memory_resident_bytes"))
                    .map(|v| v as u64),
                None => None,
            };
            samples.push(SoakSample {
                elapsed_s: start.elapsed().as_secs(),
                cumulative_encodes: encodes,
                cumulative_recalls: recalls,
                cumulative_errors: errors,
                recall_at_1,
                p99_ms,
                rss_bytes,
            });
            next_sample = Instant::now() + cfg.sample_every;
        }
    }

    let _ = harness.close().await;
    Ok(SoakReport {
        samples,
        total_encodes: encodes,
        total_recalls: recalls,
        total_errors: errors,
        recall_floor: cfg.recall_floor,
        max_rss_growth: cfg.max_rss_growth,
        max_latency_drift: cfg.max_latency_drift,
    })
}

/// Marker words the drift references are written around, so each reference
/// carries ordinary prose a retrieval has to discriminate within.
const DRIFT_TOPICS: &[&str] = &[
    "billing", "search", "auth", "ingest", "planner", "indexer", "embedder", "gateway", "cache",
    "router",
];

/// Known-answer markers encoded and queried at one sample point.
pub const PROBE: usize = 10;

/// The marker for probe item `i` of sample `sample`, salted by the
/// connection's space id so reruns don't collide.
///
/// The sample ordinal is part of the marker because text ENCODE dedupes on
/// `(space_id, session_id, BLAKE3(text))`: a marker set reused across
/// samples writes nothing after the first sample, so every later sample
/// would score the memories written in the run's first second instead of
/// measuring recall under the load accumulated since.
pub fn drift_needle(salt: &str, sample: usize, i: usize) -> String {
    format!("zd{salt}drift{sample:06}{i:04}xz")
}

/// The ENCODE one drift reference is written with.
///
/// `wait_derived` is required, not an optimisation: ENCODE acks on the
/// durable WAL sync before async derivation (embed + index insert) runs, so
/// a plain encode followed immediately by its own recall races the indexer
/// and scores 0 for a memory that is in fact stored — the drift signal then
/// reports index lag as quality loss.
pub fn drift_encode(salt: &str, sample: usize, i: usize) -> EncodeRequest {
    let needle = drift_needle(salt, sample, i);
    let text = format!(
        "Drift reference {i} for topic {}: the unique marker is {needle}, set amid ordinary prose so retrieval must discriminate.",
        DRIFT_TOPICS[i % DRIFT_TOPICS.len()]
    );
    EncodeBuilder::new(text.as_str()).wait_derived().build()
}

/// Encode a fresh known-answer set and measure recall@1 over it — the drift
/// signal at sample `sample`.
async fn drift_probe(harness: &BrainEvalHarness, salt: &str, sample: usize, top_k: u32) -> f64 {
    for i in 0..PROBE {
        let enc = drift_encode(salt, sample, i);
        if harness
            .client()
            .encode(&enc, &CallOptions::default())
            .await
            .is_err()
        {
            return 0.0;
        }
    }
    let mut hit_at_1 = 0usize;
    for i in 0..PROBE {
        let needle = drift_needle(salt, sample, i);
        let req = RecallBuilder::new(needle.as_str())
            .max_results(top_k)
            .include_text(true)
            .build();
        if let Ok(answer) = harness.client().recall(&req, &CallOptions::default()).await {
            if answer
                .value
                .memories
                .first()
                .is_some_and(|m| m.text.contains(&needle))
            {
                hit_at_1 += 1;
            }
        }
    }
    hit_at_1 as f64 / PROBE as f64
}
