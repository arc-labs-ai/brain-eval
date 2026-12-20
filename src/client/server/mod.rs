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

use std::fmt::Display;
use std::net::SocketAddr;
use std::process::ExitCode;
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
mod service;

use byok::{await_relay, parse_relay_endpoint, RELAY_PORT, RELAY_SCRIPT, RELAY_TIMEOUT};
use docker::{embedding_env, run_docker, OwnedContainer, ProviderEnv};
use health::wait_healthy;
use secrets::SecretEnvFile;

pub use docker::remove_volume;
pub use opts::{DockerProviderBinding, DockerProviderBindingError, DockerServerOpts};
pub use service::ServiceBinding;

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

/// Errors from managing a docker-backed server.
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
    /// Docker create did not yield a confirmed container ID.
    #[error("Docker container creation unconfirmed: {source}")]
    CreateUnconfirmed {
        /// Error from creating the container or receiving the ID.
        #[source]
        source: Box<ServerError>,
    },
    /// The Docker volume removal client exceeded the cleanup deadline.
    #[error("docker volume rm -f exceeded the cleanup deadline")]
    VolumeRemovalTimeout {
        /// Timer error from waiting for the Docker client.
        #[source]
        source: tokio::time::error::Elapsed,
    },
    /// The Docker removal client exceeded its deadline.
    #[error("docker rm -fv exceeded {} seconds", timeout.as_secs())]
    RemovalTimeout {
        /// Deadline for a single removal attempt.
        timeout: Duration,
        /// Timer error from waiting for the Docker client.
        #[source]
        source: tokio::time::error::Elapsed,
    },
    /// Explicit teardown could not confirm removal after retrying.
    #[error("Docker container {container_id} removal unconfirmed: {source}")]
    RemovalUnconfirmed {
        /// Immutable ID of the container whose removal could not be confirmed.
        container_id: String,
        /// Error from the final explicit removal attempt.
        #[source]
        source: Box<ServerError>,
    },
    /// Checked teardown requires an owned container.
    #[error("checked Docker teardown requires an owned container")]
    NoOwnedContainer,
    /// Boot failed after acquiring a container whose removal is unconfirmed.
    #[error("{boot}; cleanup failed: {cleanup}")]
    BootCleanup {
        /// Error that prevented the server from booting.
        #[source]
        boot: Box<ServerError>,
        /// Error that prevented confirmation of container removal.
        cleanup: Box<ServerError>,
    },
    /// Graceful stop failed and container removal could not be confirmed.
    #[error("{stop}; cleanup failed: {cleanup}")]
    StopCleanup {
        /// Error from the graceful stop command.
        #[source]
        stop: Box<ServerError>,
        /// Error that prevented confirmation of container removal.
        cleanup: Box<ServerError>,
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
            Err(boot) => match handle.remove_container().await {
                Ok(()) => Err(boot),
                Err(cleanup) => Err(ServerError::BootCleanup {
                    boot: Box::new(boot),
                    cleanup: Box::new(cleanup),
                }),
            },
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

    /// Mint a service principal in this server's namespace, for a run that
    /// acts through the service delegation.
    ///
    /// # Errors
    /// The admin plane refuses or cannot be reached.
    pub async fn service_binding(&self) -> Result<ServiceBinding, crate::client::MintError> {
        let space = uuid::Uuid::new_v4();
        let token = self.key_minter().mint_service(*space.as_bytes()).await?;
        Ok(ServiceBinding::new(
            self.endpoint,
            self.namespace.clone(),
            space,
            Secret::new(token),
            Some(self.metrics),
        ))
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
        self.connect_fresh(*uuid::Uuid::new_v4().as_bytes()).await
    }

    /// Provision a fresh scenario space with the requested identity.
    pub async fn connect_fresh(
        &self,
        space_id: WireUuid,
    ) -> Result<BrainEvalHarness, HarnessError> {
        let harness =
            BrainEvalHarness::connect_minted(&self.key_minter(), self.endpoint, space_id).await?;
        harness.create_space().await?;
        Ok(harness)
    }

    /// Configure and connect to a scenario-owned namespace on this server.
    pub async fn connect_in_namespace(
        &self,
        space_id: WireUuid,
        namespace: impl Into<String>,
    ) -> Result<BrainEvalHarness, HarnessError> {
        let minter = self.namespace_minter(namespace).await?;
        let harness = BrainEvalHarness::connect_minted(&minter, self.endpoint, space_id).await?;
        harness.create_space().await?;
        Ok(harness)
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

    /// Force removal of an owned container and log any unconfirmed removal.
    /// External and kept servers are left running.
    pub async fn stop(self) {
        if self.container.is_some() {
            if let Err(error) = self.stop_checked().await {
                tracing::warn!(%error, "Docker teardown failed");
            }
        }
    }

    /// Confirm removal of an owned container before reusing or deleting its named volume.
    pub async fn stop_checked(mut self) -> Result<(), ServerError> {
        self.remove_container().await
    }

    async fn remove_container(&mut self) -> Result<(), ServerError> {
        self.container
            .as_ref()
            .ok_or(ServerError::NoOwnedContainer)?
            .remove()
            .await?;
        if let Some(container) = self.container.take() {
            container.release();
        }
        Ok(())
    }

    /// Return whether graceful shutdown and removal succeeded.
    /// External and kept servers are left running and return `true`.
    pub async fn stop_graceful(self) -> bool {
        if self.container.is_none() {
            return true;
        }
        match self.stop_graceful_checked().await {
            Ok(stopped) => stopped,
            Err(error) => {
                tracing::warn!(%error, "Docker teardown failed");
                false
            }
        }
    }

    /// Confirm removal and report whether Docker accepted the graceful stop.
    /// `Ok(false)` means removal succeeded after graceful stop failed.
    /// If both operations fail, the error carries both causes.
    pub async fn stop_graceful_checked(mut self) -> Result<bool, ServerError> {
        let container = self
            .container
            .as_ref()
            .ok_or(ServerError::NoOwnedContainer)?;
        let stop = run_docker(&["stop", container.id()]).await;
        match (stop, self.remove_container().await) {
            (stop, Ok(())) => Ok(stop.is_ok()),
            (Ok(_), Err(cleanup)) => Err(cleanup),
            (Err(stop), Err(cleanup)) => Err(ServerError::StopCleanup {
                stop: Box::new(stop),
                cleanup: Box::new(cleanup),
            }),
        }
    }
}

/// Confirm removal of a self-booted server and report the probe exit code.
pub async fn finish_probe(
    handle: Option<ServerHandle>,
    result: Result<bool, impl Display>,
    is_staged: bool,
) -> ExitCode {
    let cleanup_failed = if let Some(handle) = handle {
        match handle.stop_checked().await {
            Ok(()) => false,
            Err(error) => {
                eprintln!("error: probe cleanup failed: {error}");
                true
            }
        }
    } else {
        false
    };

    let verdict = match result {
        Ok(true) => ExitCode::SUCCESS,
        // Staged report is the deliverable — completing is success.
        Ok(false) if is_staged => ExitCode::SUCCESS,
        Ok(false) => {
            eprintln!("probe: FAIL — a stage did not produce the expected result");
            ExitCode::from(1)
        }
        Err(e) => {
            eprintln!("error: probe failed: {e}");
            ExitCode::from(1)
        }
    };

    if cleanup_failed {
        ExitCode::from(1)
    } else {
        verdict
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
mod teardown_tests {
    use tokio::process::Command;

    use super::*;

    #[tokio::test]
    async fn removal_timeout_displays_whole_seconds() {
        let source = tokio::time::timeout(Duration::ZERO, std::future::pending::<()>())
            .await
            .unwrap_err();
        let error = ServerError::RemovalTimeout {
            timeout: Duration::from_secs(5),
            source,
        };
        assert_eq!(error.to_string(), "docker rm -fv exceeded 5 seconds");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn explicit_docker_teardown() {
        use std::os::unix::fs::PermissionsExt;
        use std::path::PathBuf;

        const FIXTURE: &str = "BRAIN_EVAL_TEARDOWN_FIXTURE";
        const CASE: &str = "BRAIN_EVAL_TEARDOWN_CASE";
        const ID: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

        if let Some(dir) = std::env::var_os(FIXTURE).map(PathBuf::from) {
            let case = std::env::var(CASE).unwrap();
            let calls = || std::fs::read_to_string(dir.join("calls")).unwrap_or_default();
            let wait_for_calls = |expected: &'static str| async move {
                tokio::time::timeout(Duration::from_secs(3), async {
                    while calls() != expected {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                })
                .await
                .expect("fake Docker call log");
            };
            let new_handle = || ServerHandle::external(SocketAddr::from(([127, 0, 0, 1], 8080)));
            if matches!(case.as_str(), "volume-deadline" | "volume-busy") {
                if case == "volume-busy" {
                    tracing_subscriber::fmt()
                        .with_ansi(false)
                        .with_max_level(tracing::Level::WARN)
                        .init();
                }
                tokio::time::timeout(Duration::from_secs(5), remove_volume("fixture-volume"))
                    .await
                    .expect("volume removal should return within 5 seconds");
                let log = calls();
                if case == "volume-busy" {
                    assert!(log.lines().count() > 1, "expected retries, got {log:?}");
                    assert!(log.lines().all(|line| line == "volume"), "{log:?}");
                } else {
                    assert_eq!(log, "volume\n");
                }
                return;
            }
            if case == "boot" {
                let Err(ServerError::BootCleanup { boot, cleanup }) =
                    ServerHandle::start_docker(DockerServerOpts::default()).await
                else {
                    panic!("expected both boot and cleanup failures");
                };
                assert!(boot.to_string().contains("injected start refusal"));
                assert!(cleanup.to_string().contains("injected rm refusal"));
                assert!(cleanup.to_string().contains(ID));
                assert!(calls().starts_with("start\nrm\nrm\n"));
                wait_for_calls("start\nrm\nrm\nrm\n").await;
                return;
            }

            let mut handle = new_handle();
            handle.container = Some(
                OwnedContainer::create(&DockerServerOpts::default(), None, ProviderEnv::default())
                    .await
                    .unwrap(),
            );
            match case.as_str() {
                "retry" => {
                    handle.stop().await;
                    assert_eq!(calls(), "rm\nrm\nremoved\n");
                }
                "probe-cleanup" => {
                    assert_eq!(
                        finish_probe(Some(handle), Ok::<_, &str>(true), false).await,
                        ExitCode::from(1)
                    );
                    wait_for_calls("rm\nrm\nrm\n").await;
                }
                "refusal" => {
                    assert!(!handle.stop_graceful().await);
                    let calls = calls();
                    assert!(calls.starts_with("stop\nrm\nrm\n"));
                    assert!(!calls.contains("removed"));
                    wait_for_calls("stop\nrm\nrm\nrm\n").await;
                }
                "deadline" => {
                    let error = handle.stop_checked().await.unwrap_err();
                    let ServerError::RemovalUnconfirmed {
                        container_id,
                        source,
                    } = error
                    else {
                        panic!("expected unconfirmed removal");
                    };
                    assert_eq!(container_id, ID);
                    assert!(matches!(*source, ServerError::RemovalTimeout { .. }));
                    assert_eq!(source.to_string(), "docker rm -fv exceeded 5 seconds");
                    assert!(calls().starts_with("rm\nrm\n"));
                    wait_for_calls("rm\nrm\nrm\nremoved\n").await;
                }
                "graceful" => {
                    assert!(!handle.stop_graceful_checked().await.unwrap());
                    assert_eq!(calls(), "stop\nrm\nremoved\n");
                }
                "graceful-refusal" => {
                    let error = handle.stop_graceful_checked().await.unwrap_err();
                    let ServerError::StopCleanup { stop, cleanup } = error else {
                        panic!("expected stop and removal failures, got {error}");
                    };
                    assert!(matches!(
                        *stop,
                        ServerError::Docker { context, detail }
                            if context == "stop" && detail.contains("injected stop refusal")
                    ));
                    let ServerError::RemovalUnconfirmed {
                        container_id,
                        source,
                    } = *cleanup
                    else {
                        panic!("expected unconfirmed removal, got {cleanup}");
                    };
                    assert_eq!(container_id, ID);
                    assert!(matches!(
                        *source,
                        ServerError::Docker { context, detail }
                            if context == "rm" && detail.contains("injected rm refusal")
                    ));
                    assert!(calls().starts_with("stop\nrm\nrm\n"));
                    wait_for_calls("stop\nrm\nrm\nrm\n").await;
                }
                "cancel" => {
                    tokio::select! {
                        _ = handle.stop_checked() => panic!("removal completed before cancellation"),
                        () = wait_for_calls("rm\n") => {}
                    }
                    wait_for_calls("rm\nrm\nremoved\n").await;
                }
                "unowned" => {
                    handle.keep_alive();
                    assert!(matches!(
                        handle.stop_checked().await,
                        Err(ServerError::NoOwnedContainer)
                    ));
                    new_handle().stop().await;
                    assert!(new_handle().stop_graceful().await);
                    assert!(calls().is_empty());
                }
                _ => panic!("unknown teardown fixture"),
            }
            if case == "retry" {
                tokio::time::sleep(Duration::from_millis(100)).await;
                assert_eq!(calls(), "rm\nrm\nremoved\n");
            }
            return;
        }

        for case in [
            "retry",
            "probe-cleanup",
            "refusal",
            "deadline",
            "graceful",
            "graceful-refusal",
            "cancel",
            "unowned",
            "volume-deadline",
            "volume-busy",
            "boot",
        ] {
            let dir =
                std::env::temp_dir().join(format!("eval-docker-teardown-{}", uuid::Uuid::now_v7()));
            std::fs::create_dir(&dir).unwrap();
            let docker = dir.join("docker");
            std::fs::write(
                &docker,
                r#"#!/bin/sh
set -eu
log="$BRAIN_EVAL_TEARDOWN_FIXTURE/calls"
mode="$BRAIN_EVAL_TEARDOWN_CASE"
id=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
case "$1" in
  create) printf '%s\n' "$id" ;;
  start|stop)
    [ "$2" = "$id" ]
    printf '%s\n' "$1" >> "$log"
    printf 'injected %s refusal\n' "$1" >&2
    exit 17
    ;;
  volume)
    [ "$2" = rm ]
    [ "$3" = -f ]
    [ "$4" = fixture-volume ]
    printf 'volume\n' >> "$log"
    if [ "$mode" = volume-busy ]; then
      printf 'Error response from daemon: remove fixture-volume: volume is in use\n' >&2
      exit 1
    fi
    exec /bin/sleep 30
    ;;
  rm)
    [ "$2" = -fv ]
    [ "$3" = "$id" ]
    printf 'rm\n' >> "$log"
    count=$(/usr/bin/grep -c '^rm$' "$log")
    case "$mode:$count" in
      retry:1|refusal:*|graceful-refusal:*|boot:*|probe-cleanup:*)
        printf 'injected rm refusal\n' >&2
        exit 18
        ;;
      deadline:1|deadline:2|cancel:1) exec /bin/sleep 30 ;;
    esac
    printf 'removed\n' >> "$log"
    ;;
  *) exit 2 ;;
esac
"#,
            )
            .unwrap();
            std::fs::set_permissions(&docker, std::fs::Permissions::from_mode(0o700)).unwrap();
            let output = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "client::server::teardown_tests::explicit_docker_teardown",
                    "--nocapture",
                ])
                .env(FIXTURE, &dir)
                .env(CASE, case)
                .env("PATH", &dir)
                .env("BRAIN__LLM__API_KEY", "synthetic-llm-key")
                .env("BRAIN_EMBED_OPENAI_KEY", "synthetic-embedding-key")
                .kill_on_drop(true)
                .output()
                .await
                .unwrap();
            std::fs::remove_dir_all(dir).unwrap();
            assert!(
                output.status.success(),
                "isolated {case} test failed:\n{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            if case == "probe-cleanup" {
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(
                    stderr.contains(&format!(
                        "error: probe cleanup failed: Docker container {ID} removal unconfirmed:"
                    )) && stderr.contains("injected rm refusal"),
                    "{stderr}"
                );
            }
            if case == "volume-busy" {
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    stdout.contains("Docker volume cleanup deadline exhausted"),
                    "{stdout}"
                );
            }
        }
    }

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
