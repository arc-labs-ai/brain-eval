//! `ServerHandle` — gives an eval suite a `brain-server` to talk to.
//!
//! Two modes:
//!
//! - [`ServerHandle::external`] — connect to an already-running server
//!   (e.g. a deployment on reference hardware). The handle owns nothing;
//!   dropping it does not stop the server.
//! - [`ServerHandle::start_docker`] — boot the production image
//!   (`brain:<tag>`) in a container, wait for its healthcheck, and hand
//!   back the data-plane endpoint. The handle owns the container; dropping
//!   it (or calling [`ServerHandle::stop`]) removes the container.
//!
//! The Docker path gets embeddings from the configured endpoint, which
//! requires `BRAIN_EMBED_OPENAI_KEY`.
//!
//! Eval CI runs brain-db's `.devcontainer/bootstrap-model.sh` with its
//! default flags and copies the staged GLiNER and reranker weights into
//! `brain-models`. Use `--no-rerank` to stage only GLiNER. Eval mounts the
//! volume read-only at `/xdg/brain/models`.
//!
//! The target image ships and configures GLiNER at
//! `/opt/brain/models/gliner-small-v2.1`. If `[extractors.classifier].model_path`
//! is unset or empty, Brain discovers the classifier under
//! `$XDG_DATA_HOME/brain/models`. The classifier is required. Brain refuses
//! to start the process if the classifier is missing or fails to load.
//! Reranking is off by default. When [`DockerServerOpts::rerank`] is enabled,
//! eval points the reranker at `bge-reranker-base` in the mounted volume,
//! where the reranker weights are required.
//!
//! Write-time HyPE is mandatory. Brain holds no LLM provider key of its
//! own. Each namespace registers its LLM credential. The `[llm]` section
//! defines `model` and `credentials`. Brain refuses to boot when a
//! `BRAIN__` variable names an unknown config field.

use std::net::SocketAddr;
use std::time::Duration;

use brain_db_sdk::wire::types::WireUuid;

use crate::client::admin::AdminClient;
use crate::client::auth::{
    KeyMinter, Secret, DEFAULT_ADMIN_PORT, DEFAULT_NAMESPACE, ENV_ADMIN_PORT, ENV_ADMIN_SECRET,
    ENV_NAMESPACE,
};
use crate::client::harness::{BrainEvalHarness, HarnessError};
use crate::client::{CredentialError, CredentialRegistrar, NamespaceLlmCredential};

mod byok;
mod docker;
mod health;
mod opts;
mod secrets;

use byok::{await_relay, parse_relay_endpoint, RELAY_PORT, RELAY_SCRIPT, RELAY_TIMEOUT};
use docker::{embedding_env, run_docker, OwnedContainer, ProviderEnv};
use health::wait_healthy;
use secrets::SecretEnvFile;

pub use docker::remove_volume;
pub use opts::{DockerProviderBinding, DockerProviderBindingError, DockerServerOpts};

/// Fixed admin bearer secret the eval boots its docker servers with and
/// mints against. The brain image ships a placeholder secret; we override it
/// with a known value so the eval (and only the eval) can reach the admin
/// plane. Not a real secret — the admin listener is published only to the
/// host loopback for the test's lifetime.
const EVAL_ADMIN_SECRET: &str = "eval-admin-secret";

/// A live `brain-server` endpoint plus ownership of whatever backs it.
pub struct ServerHandle {
    endpoint: SocketAddr,
    registrar: Option<CredentialRegistrar>,
    /// Where this server publishes `/metrics` and `/healthz`. Stored so a
    /// caller can run the write-drain barrier against the same server it
    /// just wrote to, without re-deriving the port from the environment.
    metrics: SocketAddr,
    container: Option<OwnedContainer>,
    admin_port: u16,
    /// Bearer secret for the admin plane.
    admin_secret: Secret,
    /// Tenant namespace minted keys bind to.
    namespace: String,
}

/// Errors from booting or probing a docker-backed server.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ServerError {
    /// A `docker` invocation failed to spawn or returned non-zero.
    #[error("docker {context}: {detail}")]
    Docker {
        /// The docker subcommand that failed (e.g. `run`, `inspect`).
        context: String,
        /// Stderr / spawn-error detail.
        detail: String,
    },
    /// The container never reached the `healthy` state in time.
    ///
    /// Carries the container's log tail, which the harness captures before
    /// removing the container.
    #[error("server did not become healthy within {timeout:?}; container log tail:\n{log_tail}")]
    HealthTimeout {
        /// How long the harness waited for `healthy`.
        timeout: Duration,
        /// Tail of the container's log, captured before the container is
        /// removed.
        log_tail: String,
    },
    /// The container exited before becoming healthy — almost always a
    /// configuration error the server reports and then dies on.
    ///
    /// Separate from [`ServerError::HealthTimeout`] because the two call for
    /// different things: a timeout means "too slow, maybe look at resources",
    /// an exit means "it refused to start, read the line below".
    #[error("server container exited with code {code} before becoming healthy; container log tail:\n{log_tail}")]
    ContainerExited {
        /// The container's exit code.
        code: String,
        /// Tail of the container's log, captured before removal.
        log_tail: String,
    },
    /// Namespace LLM credential configuration or registration failed.
    #[error(transparent)]
    Credential(#[from] CredentialError),
    /// The in-container credential relay failed to report readiness.
    #[error("credential relay did not become ready on host port {port}: {detail}")]
    RelayNotReady {
        /// Published host port for the relay, or zero if undiscovered.
        port: u16,
        /// Port lookup or relay startup diagnostic.
        detail: String,
    },
    /// `BRAIN_EVAL_ENDPOINT` was set but is not a valid `host:port`.
    #[error("BRAIN_EVAL_ENDPOINT is not a valid host:port: {0}")]
    BadEndpoint(String),
    /// An env-file value contains a newline, carriage return, or NUL.
    #[error("secret env variable {0} contains a newline, carriage return, or NUL")]
    InvalidEnvFileValue(String),
    /// Failed to write the temporary env-file for the embedding endpoint key.
    #[error("failed writing secret env file: {0}")]
    Io(#[from] std::io::Error),
}

impl ServerHandle {
    /// Use a server this process did not start. Dropping the handle does
    /// not stop it. The admin plane (for [`key_minter`](Self::key_minter)) is
    /// resolved from the environment — see [`KeyMinter::from_external_env`].
    #[must_use]
    pub fn external(endpoint: SocketAddr) -> Self {
        let admin_port = std::env::var(ENV_ADMIN_PORT)
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(DEFAULT_ADMIN_PORT);
        Self {
            endpoint,
            registrar: None,
            metrics: crate::client::metrics::metrics_addr_from_env(endpoint),
            container: None,
            admin_port,
            admin_secret: Secret::new(std::env::var(ENV_ADMIN_SECRET).unwrap_or_default()),
            namespace: std::env::var(ENV_NAMESPACE)
                .unwrap_or_else(|_| DEFAULT_NAMESPACE.to_owned()),
        }
    }

    /// Resolve a server the way the live suites want it: if
    /// `BRAIN_EVAL_ENDPOINT` is set (to a valid `host:port`), attach to that
    /// already-running server via [`external`](Self::external) — the admin
    /// plane it mints against comes from `BRAIN_EVAL_ADMIN_SECRET` /
    /// `BRAIN_EVAL_ADMIN_PORT`, and [`stop`](Self::stop) is a no-op so the
    /// operator's server is left untouched. Otherwise boot a throwaway
    /// container with [`start_docker`](Self::start_docker).
    ///
    /// This lets one live suite target either a CI-booted image or a server
    /// the operator already has up (`cargo run --bin brain-server`, the
    /// devcontainer, a deployment) without duplicating the branch in every
    /// test. `opts` is used only on the docker path.
    pub async fn from_env_or_docker(opts: DockerServerOpts) -> Result<Self, ServerError> {
        match std::env::var("BRAIN_EVAL_ENDPOINT") {
            Ok(raw) if !raw.trim().is_empty() => {
                let addr = raw
                    .trim()
                    .parse::<SocketAddr>()
                    .map_err(|_| ServerError::BadEndpoint(raw))?;
                Ok(Self::external(addr))
            }
            _ => Self::start_docker(opts).await,
        }
    }

    /// Leave the container running when this handle stops or drops, so a
    /// later read-only run can reuse the already-ingested data. The caller
    /// owns cleanup (`docker rm -fv <container>`) afterward.
    pub fn keep_alive(&mut self) {
        if let Some(container) = self.container.take() {
            container.release();
        }
    }

    /// Boot `brain:<tag>` in a container, wait for `healthy`, and return a
    /// handle whose [`endpoint`](Self::endpoint) is the data plane.
    pub async fn start_docker(opts: DockerServerOpts) -> Result<Self, ServerError> {
        let credential = NamespaceLlmCredential::from_env()?;
        let admin_secret = Secret::new(EVAL_ADMIN_SECRET);
        let mut entries = embedding_env();
        entries.push((
            "BRAIN__ADMIN__TOKEN".into(),
            admin_secret.expose_secret().to_owned(),
        ));
        let embedding_key_file = SecretEnvFile::write_many(&entries)?;
        Self::boot(
            opts,
            Some(embedding_key_file),
            credential,
            admin_secret,
            DEFAULT_NAMESPACE.to_owned(),
            ProviderEnv::default(),
        )
        .await
    }

    /// Start a server with a resolved provider binding and namespace.
    /// A zero host port asks Docker for a free loopback port.
    pub async fn start_bound_docker(
        opts: DockerServerOpts,
        binding: DockerProviderBinding,
        namespace: String,
    ) -> Result<Self, ServerError> {
        let admin_secret = Secret::new(format!(
            "eval-{}{}",
            uuid::Uuid::now_v7().simple(),
            uuid::Uuid::now_v7().simple(),
        ));
        let embedding_key_file = SecretEnvFile::write_many(&[
            (
                "BRAIN_EMBED_OPENAI_KEY".into(),
                binding.embedding_key().expose_secret().to_owned(),
            ),
            (
                "BRAIN__ADMIN__TOKEN".into(),
                admin_secret.expose_secret().to_owned(),
            ),
        ])?;
        let allow_loopback = binding.allows_loopback();
        let embedding_url = binding.embedding_url().map(str::to_owned);
        Self::boot(
            opts,
            Some(embedding_key_file),
            binding.into_credential(),
            admin_secret,
            namespace,
            ProviderEnv {
                embedding_base_url: embedding_url.as_deref(),
                allow_loopback,
            },
        )
        .await
    }

    async fn boot(
        opts: DockerServerOpts,
        embedding_key_file: Option<SecretEnvFile>,
        credential: NamespaceLlmCredential,
        admin_secret: Secret,
        namespace: String,
        provider: ProviderEnv<'_>,
    ) -> Result<Self, ServerError> {
        let container = OwnedContainer::create(&opts, embedding_key_file, provider).await?;
        let mut handle = Self {
            endpoint: format!("127.0.0.1:{}", opts.data_port)
                .parse()
                .expect("invariant: literal 127.0.0.1:port is a valid SocketAddr"),
            registrar: None,
            metrics: format!("127.0.0.1:{}", opts.metrics_port)
                .parse()
                .expect("invariant: literal 127.0.0.1:port is a valid SocketAddr"),
            container: Some(container),
            // The admin plane is published on the host loopback at admin_port,
            // gated by the secret we booted with.
            admin_port: opts.admin_port,
            admin_secret,
            namespace,
        };

        let result = async {
            let id = handle
                .container
                .as_ref()
                .expect("boot owns its container")
                .id();
            run_docker(&["start", id]).await?;
            let (endpoint, metrics, admin) = tokio::try_join!(
                published_endpoint(id, opts.data_port, 8080),
                published_endpoint(id, opts.metrics_port, 9091),
                published_endpoint(id, opts.admin_port, 9092),
            )?;
            handle.endpoint = endpoint;
            handle.metrics = metrics;
            handle.admin_port = admin.port();
            let mapping = run_docker(&["port", id, &format!("{RELAY_PORT}/tcp")])
                .await
                .map_err(|error| ServerError::RelayNotReady {
                    port: 0,
                    detail: error.to_string(),
                })?;
            let relay_endpoint = parse_relay_endpoint(&mapping)?;
            wait_healthy(id, opts.health_timeout).await?;
            await_relay(
                run_docker(&[
                    "exec",
                    id,
                    "perl",
                    "-e",
                    RELAY_SCRIPT,
                    &RELAY_PORT.to_string(),
                    "127.0.0.1",
                    "8080",
                ]),
                relay_endpoint.port(),
                RELAY_TIMEOUT,
            )
            .await?;
            let registrar = CredentialRegistrar::new(relay_endpoint, credential);
            registrar.register(&handle.key_minter()).await?;
            Ok(registrar)
        }
        .await;
        match result {
            Ok(registrar) => {
                handle.registrar = Some(registrar);
                Ok(handle)
            }
            Err(error) => {
                handle.stop().await;
                Err(error)
            }
        }
    }

    /// The data-plane endpoint a client should connect to.
    #[must_use]
    pub fn endpoint(&self) -> SocketAddr {
        self.endpoint
    }

    /// The namespace credential relay address. External servers have no relay.
    #[must_use]
    pub fn credential_endpoint(&self) -> Option<SocketAddr> {
        self.registrar.as_ref().map(CredentialRegistrar::endpoint)
    }

    /// Whether this handle started a Docker container, including kept containers.
    #[must_use]
    pub fn is_docker_backed(&self) -> bool {
        self.registrar.is_some()
    }

    /// The address this server publishes `/metrics` and `/healthz` on.
    ///
    /// Pass it to [`crate::client::drain::wait_for_write_flush`] to block
    /// until the asynchronous write pipeline has settled — an ENCODE ack
    /// only means the memory is durable, not that its graph and embeddings
    /// are in the read indexes yet.
    #[must_use]
    pub fn metrics_endpoint(&self) -> SocketAddr {
        self.metrics
    }

    /// A [`KeyMinter`] bound to this server's admin plane and tenant
    /// namespace. Use it to mint per-space data-plane keys before connecting.
    #[must_use]
    pub fn key_minter(&self) -> KeyMinter {
        KeyMinter::new(
            self.admin_base(),
            self.admin_secret.clone(),
            self.namespace.clone(),
        )
    }

    fn admin_base(&self) -> String {
        format!(
            "http://{}",
            SocketAddr::new(self.endpoint.ip(), self.admin_port)
        )
    }

    /// The bound admin port and token for a runner targeting this server.
    #[must_use]
    pub fn admin_settings(&self) -> (u16, Secret) {
        (self.admin_port, self.admin_secret.clone())
    }

    /// The tenant namespace bound to the default key minter.
    #[must_use]
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    /// An admin client for this server's configured management endpoint.
    #[must_use]
    pub fn admin_client(&self) -> AdminClient {
        AdminClient::new(self.admin_base(), self.admin_secret.clone())
    }

    /// Connect to a fresh space in this server's default namespace.
    pub async fn connect(&self) -> Result<BrainEvalHarness, HarnessError> {
        BrainEvalHarness::connect_minted(&self.key_minter(), self.endpoint, brain_db_sdk::new_id())
            .await
    }

    /// Configure and connect to a scenario-owned namespace on this server.
    pub async fn connect_in_namespace(
        &self,
        space_id: WireUuid,
        namespace: impl Into<String>,
    ) -> Result<BrainEvalHarness, HarnessError> {
        let minter = self.namespace_minter(namespace).await?;
        BrainEvalHarness::connect_minted(&minter, self.endpoint, space_id).await
    }

    /// Build a namespace-specific minter and register that namespace when this
    /// server has a credential relay.
    pub async fn namespace_minter(
        &self,
        namespace: impl Into<String>,
    ) -> Result<KeyMinter, CredentialError> {
        let minter = self.key_minter().with_namespace(namespace);
        if let Some(registrar) = &self.registrar {
            registrar.register(&minter).await?;
        } else if let Some(registrar) = CredentialRegistrar::from_env(self.endpoint)? {
            registrar.register(&minter).await?;
        }
        Ok(minter)
    }

    /// Stop and remove the container (no-op for an external server).
    /// Idempotent; also runs on drop.
    ///
    /// `rm -fv` so the anonymous volumes the image's `VOLUME` directive
    /// creates go with the container. Without `-v` every booted container
    /// left two dangling volumes behind, which is why a day of suite runs
    /// accumulated 61 of them. Named volumes — the persistent data volume
    /// the chaos and restart-recovery scenarios reuse across boots — are
    /// explicitly *not* removed by `docker rm -v`; those stay the caller's
    /// to clean up through [`remove_volume`].
    pub async fn stop(mut self) {
        let _ = self.remove_container().await;
    }

    async fn remove_container(&mut self) -> Result<(), ServerError> {
        if let Some(container) = self.container.take() {
            run_docker(&container.remove_args()).await?;
            container.release();
        }
        Ok(())
    }

    /// Gracefully stop the container: `docker stop` sends SIGTERM and gives the
    /// server its shutdown-drain window (then SIGKILLs after docker's timeout),
    /// after which the container is removed — the volume is untouched. Contrast
    /// [`Self::stop`], which is `docker rm -f` (immediate SIGKILL, the crash
    /// path). Returns whether both stop and removal succeeded. A no-op (returns `true`) for external
    /// or kept servers.
    pub async fn stop_graceful(mut self) -> bool {
        let Some(container) = &self.container else {
            return true;
        };
        let stopped = run_docker(&["stop", container.id()]).await.is_ok();
        let removed = self.remove_container().await.is_ok();
        stopped && removed
    }
}

async fn published_endpoint(
    id: &str,
    host_port: u16,
    container_port: u16,
) -> Result<SocketAddr, ServerError> {
    if host_port != 0 {
        return Ok(SocketAddr::from(([127, 0, 0, 1], host_port)));
    }
    let mapping = run_docker(&["port", id, &format!("{container_port}/tcp")]).await?;
    parse_relay_endpoint(&mapping).map_err(|_| ServerError::Docker {
        context: "port".into(),
        detail: format!("no valid loopback mapping for container port {container_port}"),
    })
}

#[cfg(test)]
mod forwarded_env_tests {
    use tokio::process::Command;

    use super::*;

    #[tokio::test]
    async fn docker_boot_refuses_a_missing_llm_key_before_invoking_docker() {
        const CHILD: &str = "BRAIN_EVAL_TEST_MISSING_LLM_KEY";
        if std::env::var_os(CHILD).is_none() {
            let output = Command::new(std::env::current_exe().expect("locate test binary"))
                .args([
                    "--exact",
                    concat!(
                        module_path!(),
                        "::docker_boot_refuses_a_missing_llm_key_before_invoking_docker"
                    )
                    .split_once("::")
                    .expect("test path includes crate name")
                    .1,
                ])
                .env(CHILD, "1")
                .env_remove("BRAIN__LLM__API_KEY")
                .env("PATH", "/dev/null")
                .output()
                .await
                .expect("start isolated test");
            assert!(
                output.status.success(),
                "isolated test failed ({}):\n{}\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            return;
        }
        assert!(matches!(
            ServerHandle::start_docker(DockerServerOpts::default()).await,
            Err(ServerError::Credential(CredentialError::MissingKey))
        ));
    }
}
