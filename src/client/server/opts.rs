//! Docker-backed server configuration and model discovery paths.

use std::time::Duration;

/// Knobs for [`super::ServerHandle::start_docker`]. `Default` mirrors
/// `just serve-local`: `brain:latest`, the embedding endpoint, and reranking
/// disabled. The container requires `BRAIN_EMBED_OPENAI_KEY`.
#[derive(Debug, Clone)]
pub struct DockerServerOpts {
    /// Image tag to run (`brain:<tag>`).
    pub image_tag: String,
    /// Container name. Made unique by the caller when running in parallel.
    pub container_name: String,
    /// Host port mapped to the container's data plane (`8080`).
    pub data_port: u16,
    /// Host port mapped to the container's metrics/health plane (`9091`).
    pub metrics_port: u16,
    /// Host port mapped to the container's admin plane (`9092`). The eval
    /// mints data-plane keys through this port. Kept distinct from
    /// `data_port` / `metrics_port`.
    pub admin_port: u16,
    /// Enable the cross-encoder reranker.
    ///
    /// Off by default, and deliberately so: Brain treats an
    /// enabled-but-unloadable capability as a hard shard-spawn failure, and
    /// reranking every read is several times slower. Most live gates neither
    /// measure rerank nor want to pay for it — `soak_live`'s recall floor is
    /// calibrated without it, and turning it on globally dropped that gate to
    /// recall@1 0.200.
    ///
    /// `regression_live` opts in, because its committed baseline was blessed
    /// with the cross-encoder on; comparing a rerank-off run against it is
    /// apples to oranges and fails permanently.
    pub rerank: bool,
    /// Named Docker volume mounted read-only at `/xdg/brain/models`.
    /// Eval CI populates it with GLiNER and reranker weights by default.
    /// Brain discovers GLiNER here when the classifier model path is unset
    /// or empty. Enabling [`Self::rerank`] requires weights in the mounted
    /// `bge-reranker-base` directory.
    pub models_volume: String,
    /// Per-shard arena size (env `BRAIN__SHARD__ARENA_CAPACITY_BYTES`).
    pub arena_capacity: String,
    /// Named docker volume to mount at the server's data dir
    /// (`/var/lib/brain/data`). `None` = ephemeral (data dies with the
    /// container). `Some(name)` persists across container restarts —
    /// required for restart-recovery scenarios. Remove it with
    /// [`super::remove_volume`].
    pub data_volume: Option<String>,
    /// How long to wait for the container's healthcheck to go `healthy`.
    pub health_timeout: Duration,
}

impl Default for DockerServerOpts {
    fn default() -> Self {
        Self {
            image_tag: "latest".to_string(),
            container_name: "brain-eval-server".to_string(),
            data_port: 18080,
            metrics_port: 19091,
            admin_port: 19092,
            rerank: false,
            models_volume: "brain-models".to_string(),
            arena_capacity: "256MiB".to_string(),
            data_volume: None,
            health_timeout: Duration::from_secs(120),
        }
    }
}

/// Container path for the model volume. It matches Brain's XDG lookup
/// directory when the classifier model path is unset or empty.
pub const MODELS_MOUNT: &str = "/xdg/brain/models";
/// Sets the XDG data home so classifier discovery uses [`MODELS_MOUNT`]
/// when the classifier model path is unset or empty.
pub const XDG_ENV: &str = "XDG_DATA_HOME=/xdg";
/// Points the cross-encoder at the reranker in the same mounted volume.
pub const RERANK_DIR_ENV: &str = "BRAIN_RERANK_MODEL_DIR=/xdg/brain/models/bge-reranker-base";

#[cfg(test)]
mod model_discovery_tests {
    use super::{MODELS_MOUNT, XDG_ENV};

    /// Checks that the eval volume mount matches Brain's XDG lookup directory
    /// when the classifier model path is unset or empty.
    #[test]
    fn the_mount_point_is_where_brain_looks_for_models() {
        let xdg = XDG_ENV
            .strip_prefix("XDG_DATA_HOME=")
            .expect("XDG_ENV sets XDG_DATA_HOME");
        assert_eq!(
            MODELS_MOUNT,
            format!("{xdg}/brain/models"),
            "models must mount at $XDG_DATA_HOME/brain/models or discovery misses them"
        );
    }
}
