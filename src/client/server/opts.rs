//! What a docker-backed boot is configured with, and where the model volume
//! mounts so Brain discovers each tier.

use std::time::Duration;

/// Knobs for [`ServerHandle::start_docker`]. `Default` mirrors
/// `just serve-local`: `brain:latest`, embed-only, BGE model from the
/// XDG default path.
///
/// [`ServerHandle::start_docker`]: super::ServerHandle::start_docker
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
    /// Named docker volume holding the model set (embed + classifier; the
    /// gliner), mounted read-only at `/models`. Provisioned by brain-db's
    /// `.devcontainer/bootstrap-model.sh`. The three subdirectories
    /// (`bge-small-en-v1.5`, `gliner-small-v2.1`) are
    /// pointed at via the model env vars.
    pub models_volume: String,
    /// Per-shard arena size (env `BRAIN__SHARD__ARENA_CAPACITY_BYTES`).
    pub arena_capacity: String,
    /// Named docker volume to mount at the server's data dir
    /// (`/var/lib/brain/data`). `None` = ephemeral (data dies with the
    /// container). `Some(name)` persists across container restarts —
    /// required for restart-recovery scenarios. Remove it with
    /// [`remove_volume`].
    ///
    /// [`remove_volume`]: super::remove_volume
    pub data_volume: Option<String>,
    /// How long to wait for the container's healthcheck to go `healthy`.
    pub health_timeout: Duration,
    /// **Development only.** Publish a loopback-peered path to the data
    /// plane and register this namespace's LLM credential through it, so the
    /// model-backed write stages (`Extractor`, `Hype`) can run.
    ///
    /// Brain refuses a plaintext provider key over anything but TLS, mTLS or
    /// a loopback peer, and a published Docker port is not a loopback peer,
    /// so a self-booted container has no credential and every write in its
    /// namespace is refused. See `byok.rs` for what the shim does and
    /// what it costs.
    ///
    /// `false` by default, which is what every suite gets from
    /// `..DockerServerOpts::default()`: a measured run must not take this
    /// path, and `brain-eval probe --self-boot` is the only caller that sets
    /// it.
    pub dev_credential_shim: bool,
    /// Host port the development credential shim is published on, bound to
    /// `127.0.0.1` only. Kept distinct from the other three, and made unique
    /// by the caller when running boots in parallel.
    pub dev_credential_shim_port: u16,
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
            dev_credential_shim: false,
            dev_credential_shim_port: 19093,
        }
    }
}

/// The port Brain's data plane listens on inside the container. The host
/// mapping is [`DockerServerOpts::data_port`]; this is the other end of it,
/// and also what the development credential shim relays to over the
/// container's loopback.
pub(super) const CONTAINER_DATA_PORT: u16 = 8080;

/// Where the model volume is mounted inside the container. Chosen to match
/// Brain's own XDG lookup (`$XDG_DATA_HOME/brain/models/<name>`) so nothing
/// has to pin a model path.
pub(super) const MODELS_MOUNT: &str = "/xdg/brain/models";
/// Points Brain's model discovery at [`MODELS_MOUNT`].
pub(super) const XDG_ENV: &str = "XDG_DATA_HOME=/xdg";
/// The embedder is mandatory, so its directory stays explicit: a missing
/// embed model should fail with that path in the message rather than fall
/// through discovery.
pub(super) const EMBED_DIR_ENV: &str = "BRAIN_EMBED_MODEL_DIR=/xdg/brain/models/bge-small-en-v1.5";
/// Points the cross-encoder at the reranker in the same mounted volume.
pub(super) const RERANK_DIR_ENV: &str =
    "BRAIN_RERANK_MODEL_DIR=/xdg/brain/models/bge-reranker-base";

#[cfg(test)]
mod model_discovery_tests {
    use super::{EMBED_DIR_ENV, MODELS_MOUNT, XDG_ENV};

    /// The mount point and the env vars have to agree, or the classifier
    /// silently goes dark again: Brain looks under
    /// `$XDG_DATA_HOME/brain/models`, and a volume mounted anywhere else is
    /// simply not found. That mismatch is exactly why the tier was inactive
    /// in every self-booting suite, and it is invisible — the server boots
    /// fine and just skips the tier — so it is worth a test rather than a
    /// comment.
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

    /// The embedder is pinned by path, so that path must point inside the
    /// same mount.
    #[test]
    fn the_embed_model_path_is_inside_the_mount() {
        let dir = EMBED_DIR_ENV
            .strip_prefix("BRAIN_EMBED_MODEL_DIR=")
            .expect("EMBED_DIR_ENV sets BRAIN_EMBED_MODEL_DIR");
        assert!(
            dir.starts_with(&format!("{MODELS_MOUNT}/")),
            "{dir} is not inside {MODELS_MOUNT}"
        );
    }
}

#[cfg(test)]
mod dev_credential_shim_default_tests {
    use super::DockerServerOpts;

    /// The shim carries a provider key in cleartext over loopback, and every
    /// suite in the crate builds its options from this `Default` — so this
    /// one field is the whole reason a measured run cannot take that path.
    /// Nothing else checks it: flipping it to `true` once left all of the
    /// crate's other tests passing.
    #[test]
    fn the_development_credential_shim_is_off_by_default() {
        assert!(
            !DockerServerOpts::default().dev_credential_shim,
            "the development credential shim must be opt-in: a default of \
             true puts every self-booting suite on it"
        );
    }

    /// The shim publishes a fourth host port. A default colliding with one
    /// of the other three fails `docker run` for every self-booting caller.
    #[test]
    fn the_shim_port_does_not_collide_with_the_other_planes() {
        let opts = DockerServerOpts::default();
        for (plane, port) in [
            ("data", opts.data_port),
            ("metrics", opts.metrics_port),
            ("admin", opts.admin_port),
        ] {
            assert_ne!(
                opts.dev_credential_shim_port, port,
                "the shim port collides with the {plane} plane"
            );
        }
    }
}
