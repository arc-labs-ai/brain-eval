//! Real concurrent throughput probe ("E3").
//!
//! The original `scale::throughput` derived ops/s from a *sequential*
//! probe — `ops / sum(per-op latency)` — which measures single-connection
//! request/response latency, not the server's achievable throughput. Under
//! group commit a single sequential client can never observe the batching
//! win, so that number was structurally wrong (it can only ever report
//! `1 / mean_latency`).
//!
//! This module drives **N independent connections** concurrently against a
//! single shard for a fixed wall-clock window and reports the achieved
//! aggregate ops/s — the number group commit is designed to lift. All
//! connections bind the **same space id**, so the load lands on one shard
//! (the spec's single-shard throughput target, §19/02) rather than being
//! smeared across the shard set by per-connection space routing.
//!
//! ## Two signals, two gate tiers
//!
//! - **ops/s vs the spec floor** — a *perf* signal. Only meaningful on
//!   quiet reference hardware (16-core / 64 GiB / NVMe); under an emulated
//!   dev container it is reported honestly and will usually miss the floor.
//! - **no protocol/server errors under concurrency** — a *correctness*
//!   signal. The server answering N concurrent clients without a malformed
//!   or error response must hold on any hardware.
//!
//! ## Timeouts are perf, not correctness
//!
//! A request that times out under load is a *slowness* outcome, not a
//! server defect — on emulated hardware the single-core shard executor can
//! make a concurrent blast back up, and some ops legitimately exceed the
//! client deadline. So timeouts are counted separately and folded into the
//! perf picture (they depress ops/s) rather than failing the correctness
//! gate. Only a `Protocol` / `Server` / connection error — the server
//! actually misbehaving — counts as an error.
//!
//! Connection count note: brain-server caps `max_connections_per_ip` at 64
//! and every eval connection shares one source IP, so the default client
//! count is held under that cap. A true 100-client reference run sources
//! connections from multiple hosts (or raises the per-IP cap).

use std::net::SocketAddr;
use std::time::Duration;

use crate::client::auth::KeyMinter;
use crate::client::harness::{BrainEvalHarness, HarnessError};

mod report;
mod verbs;
mod worker;

pub use report::{ConcurrentReport, VerbThroughput};
pub use verbs::TputVerb;

/// Concurrent-throughput run parameters.
#[derive(Debug, Clone)]
pub struct ConcurrentConfig {
    /// Number of concurrent connections (held under the 64/IP server cap).
    pub clients: usize,
    /// Wall-clock window each verb is driven for.
    pub window: Duration,
    /// Which verbs to measure.
    pub verbs: Vec<TputVerb>,
}

impl Default for ConcurrentConfig {
    fn default() -> Self {
        Self {
            // Under the server's `max_connections_per_ip = 64`, leaving
            // headroom for the transient setup connection.
            clients: 48,
            window: Duration::from_secs(3),
            verbs: TputVerb::all(),
        }
    }
}

impl ConcurrentConfig {
    /// A small, fast configuration for a dev-box smoke of the harness.
    #[must_use]
    pub fn smoke() -> Self {
        Self {
            clients: 16,
            window: Duration::from_millis(1500),
            verbs: TputVerb::all(),
        }
    }
}

/// Drive each configured verb concurrently and collect a report. All
/// connections bind one fresh space id so the load lands on one shard.
/// Per-verb failures are folded into the report (never aborting the run),
/// while space provisioning errors abort setup.
pub async fn run_concurrent_throughput(
    minter: &KeyMinter,
    endpoint: SocketAddr,
    cfg: &ConcurrentConfig,
) -> Result<ConcurrentReport, HarnessError> {
    // All connections share one space (one shard slice), so they all present
    // the same minted token.
    let space_id = *uuid::Uuid::new_v4().as_bytes();
    let token = minter.mint(space_id).await?;
    let harness = BrainEvalHarness::connect_with_token(endpoint, space_id, token.clone()).await?;
    harness.create_space().await?;
    harness.close().await?;
    let mut results = Vec::with_capacity(cfg.verbs.len());
    for (i, verb) in cfg.verbs.iter().enumerate() {
        // Let the shard drain the previous verb's in-flight work so each
        // verb's setup starts on a quiet shard.
        if i > 0 {
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        results.push(worker::measure_verb(endpoint, &token, *verb, cfg).await);
    }
    Ok(ConcurrentReport { results })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_clients_under_per_ip_cap() {
        // The server caps connections-per-IP at 64; the default plus the
        // transient setup connection must stay under it.
        assert!(ConcurrentConfig::default().clients < 64);
    }
}
