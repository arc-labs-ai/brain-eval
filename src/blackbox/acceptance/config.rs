//! Acceptance run configuration: the dev-box smoke and the reference full scale.

use std::net::SocketAddr;

use crate::blackbox::scale::{ConcurrentConfig, ScaleConfig};
use crate::client::server::DockerServerOpts;

/// What to run.
#[derive(Debug, Clone)]
pub struct AcceptanceConfig {
    /// Server to run scale / recall / scenarios against.
    pub endpoint: SocketAddr,
    /// Load + probe sizes.
    pub scale: ScaleConfig,
    /// Concurrent-throughput run parameters.
    pub concurrent: ConcurrentConfig,
    /// Recall-quality corpus size.
    pub recall_n: usize,
    /// `top_k` for the recall-quality queries.
    pub recall_top_k: u32,
    /// Run the restart-recovery gate (boots its own server on a volume).
    pub run_restart_recovery: bool,
    /// Boot opts for the restart-recovery server (unique ports / volume).
    pub recovery_opts: DockerServerOpts,
    /// Run the kill-during-write chaos gate (boots its own server on a volume).
    pub run_chaos: bool,
    /// Boot opts for the chaos server (unique ports / volume).
    pub chaos_opts: DockerServerOpts,
    /// Run the storage-footprint gate (boots its own server on a volume).
    pub run_storage: bool,
    /// Boot opts for the storage server (unique ports / volume).
    pub storage_opts: DockerServerOpts,
    /// Memories to ingest for the storage-footprint gate.
    pub storage_n: usize,
    /// Disk-budget ceiling (bytes/memory) for the storage gate; `None` =
    /// informational (the dev-box default).
    pub storage_max_bytes_per_memory: Option<f64>,
}

/// Boot opts for a gate that owns its own server: a unique container name,
/// a unique port triple, and a named data volume.
///
/// `restart_recovery`, `kill_during_write` and `storage_footprint` all
/// refuse opts with no `data_volume` — they kill and re-boot a container and
/// have nothing to read back without one. Every config that can reach those
/// gates must therefore name a volume for each; `DockerServerOpts::default`
/// carries `data_volume: None` and makes the gate fail on arrival.
fn gate_opts(
    name: &str,
    data_port: u16,
    metrics_port: u16,
    admin_port: u16,
    volume: &str,
    arena_capacity: &str,
) -> DockerServerOpts {
    DockerServerOpts {
        container_name: name.to_string(),
        data_port,
        metrics_port,
        admin_port,
        data_volume: Some(volume.to_string()),
        arena_capacity: arena_capacity.to_string(),
        ..DockerServerOpts::default()
    }
}

impl AcceptanceConfig {
    /// A small, fast configuration for a dev-box smoke of the orchestrator.
    ///
    /// The three server-owning gates are off by default but fully
    /// configured, so turning one on — `system acceptance --restart-recovery` turns
    /// on restart-recovery — runs it rather than failing a correctness gate
    /// on a missing volume. Ports and container names are distinct from
    /// [`full_scale`](Self::full_scale)'s so a smoke and a reference run can
    /// share a box.
    #[must_use]
    pub fn smoke(endpoint: SocketAddr) -> Self {
        // The dev-box default arena; the smoke gates write hundreds of
        // memories, not a million.
        let arena = DockerServerOpts::default().arena_capacity;
        Self {
            endpoint,
            scale: ScaleConfig {
                ingest_n: 200,
                probe_n: 50,
                top_k: 10,
            },
            concurrent: ConcurrentConfig::smoke(),
            recall_n: 100,
            recall_top_k: 10,
            run_restart_recovery: false,
            recovery_opts: gate_opts(
                "brain-acc-smoke-recovery",
                28085,
                29095,
                29195,
                "brain-acc-smoke-recovery-data",
                &arena,
            ),
            run_chaos: false,
            chaos_opts: gate_opts(
                "brain-acc-smoke-chaos",
                28086,
                29096,
                29196,
                "brain-acc-smoke-chaos-data",
                &arena,
            ),
            run_storage: false,
            storage_opts: gate_opts(
                "brain-acc-smoke-storage",
                28087,
                29097,
                29197,
                "brain-acc-smoke-storage-data",
                &arena,
            ),
            storage_n: 2_000,
            storage_max_bytes_per_memory: None,
        }
    }

    /// The reference-hardware acceptance config at the spec's primary scale
    /// (1M memories + 500K statements, §19/06). The perf gates carry their
    /// spec meaning here; the storage gate enforces the ~10 KB/memory disk
    /// budget. Meant for a quiet 16-core / 64 GiB / NVMe box — it is far too
    /// heavy for an emulated dev container.
    #[must_use]
    pub fn full_scale(endpoint: SocketAddr) -> Self {
        // 1M slots × 1600 B ≈ 1.6 GiB of arena; size with headroom.
        const ARENA: &str = "2GiB";
        Self {
            endpoint,
            scale: ScaleConfig {
                ingest_n: 1_000_000,
                probe_n: 1_000,
                top_k: 10,
            },
            concurrent: ConcurrentConfig::default(),
            recall_n: 10_000,
            recall_top_k: 10,
            run_restart_recovery: true,
            recovery_opts: gate_opts(
                "brain-acc-recovery",
                28080,
                29091,
                29191,
                "brain-acc-recovery-data",
                ARENA,
            ),
            run_chaos: true,
            chaos_opts: gate_opts(
                "brain-acc-chaos",
                28081,
                29092,
                29192,
                "brain-acc-chaos-data",
                ARENA,
            ),
            run_storage: true,
            storage_opts: gate_opts(
                "brain-acc-storage",
                28082,
                29093,
                29193,
                "brain-acc-storage-data",
                ARENA,
            ),
            storage_n: 1_000_000,
            // Spec disk budget: ~8-10 GB per shard at 1M ⇒ ≤ ~10 KiB/memory.
            storage_max_bytes_per_memory: Some(10.0 * 1024.0),
        }
    }
}
