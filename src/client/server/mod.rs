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

use crate::client::auth::{KeyMinter, Secret, DEFAULT_NAMESPACE};
use crate::client::{CredentialError, CredentialRegistrar, NamespaceLlmCredential};

mod byok;
mod docker;
mod health;
mod opts;
mod secrets;

use byok::{await_relay, parse_relay_endpoint, RELAY_PORT, RELAY_SCRIPT, RELAY_TIMEOUT};
use docker::{docker_run_args, embedding_env, run_docker};
use health::wait_healthy;
use secrets::SecretEnvFile;

pub use docker::remove_volume;
pub use opts::DockerServerOpts;

/// Fixed admin bearer secret the eval boots its docker servers with and
/// mints against. The brain image ships a placeholder secret; we override it
/// with a known value so the eval (and only the eval) can reach the admin
/// plane. Not a real secret — the admin listener is published only to the
/// host loopback for the test's lifetime.
const EVAL_ADMIN_SECRET: &str = "eval-admin-secret";

/// How a [`ServerHandle`] obtained its server.
enum Backing {
    /// Connected to a server this handle did not start.
    External,
    /// Owns a container; removed on drop / [`ServerHandle::stop`].
    Container { name: String },
}

/// A live `brain-server` endpoint plus ownership of whatever backs it.
pub struct ServerHandle {
    endpoint: SocketAddr,
    relay_endpoint: Option<SocketAddr>,
    /// Where this server publishes `/metrics` and `/healthz`. Stored so a
    /// caller can run the write-drain barrier against the same server it
    /// just wrote to, without re-deriving the port from the environment.
    metrics: SocketAddr,
    backing: Backing,
    /// Base URL of the admin plane (`http://host:port`) used to mint keys.
    admin_base: String,
    /// Bearer secret for the admin plane.
    admin_secret: Secret,
    /// Tenant namespace minted keys bind to.
    namespace: String,
    /// When `true`, the container is left running on stop/drop (for
    /// read-only reuse across runs). The caller then removes it manually.
    keep: bool,
}

/// The container a handle in this state must remove, or `None` when it must
/// remove nothing.
///
/// One decision for all three exit paths — [`ServerHandle::stop`],
/// [`ServerHandle::stop_graceful`] and `Drop` — because a path that forgot
/// either half would leak silently: a forgotten `keep` check kills a
/// container a later reads-only run was told it could reuse, and a forgotten
/// `External` check runs `docker rm` against an operator's own server.
fn container_to_remove(keep: bool, backing: &Backing) -> Option<&str> {
    if keep {
        return None;
    }
    match backing {
        Backing::Container { name } => Some(name.as_str()),
        Backing::External => None,
    }
}

/// `docker` argv removing a container together with the anonymous volumes
/// the image's `VOLUME` directive created with it.
///
/// `-v` is load-bearing and belongs to every exit path: without it each
/// booted container left two dangling volumes behind, which is how a day of
/// suite runs accumulated 61 of them. Named volumes — the persistent data
/// volume the chaos and restart-recovery scenarios reuse across boots — are
/// explicitly *not* removed by `docker rm -v` and stay the caller's to clean
/// up through [`remove_volume`].
fn remove_argv(name: &str) -> [&str; 3] {
    ["rm", "-fv", name]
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
        // Mirror KeyMinter::from_external_env so the handle and a directly
        // built minter agree on where the admin plane is.
        let minter = KeyMinter::from_external_env(endpoint);
        // Reconstruct the parts the handle stores. KeyMinter owns them
        // privately, so derive them the same way it does.
        let admin_port = std::env::var(crate::client::auth::ENV_ADMIN_PORT)
            .ok()
            .and_then(|p| p.parse::<u16>().ok())
            .unwrap_or(crate::client::auth::DEFAULT_ADMIN_PORT);
        Self {
            endpoint,
            relay_endpoint: None,
            metrics: crate::client::metrics::metrics_addr_from_env(endpoint),
            backing: Backing::External,
            admin_base: format!("http://{}:{admin_port}", endpoint.ip()),
            admin_secret: Secret::new(
                std::env::var(crate::client::auth::ENV_ADMIN_SECRET).unwrap_or_default(),
            ),
            namespace: minter.namespace().to_string(),
            keep: false,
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
    /// owns cleanup (`docker rm -f <container>`) afterward.
    pub fn keep_alive(&mut self) {
        self.keep = true;
    }

    /// Boot `brain:<tag>` in a container, wait for `healthy`, and return a
    /// handle whose [`endpoint`](Self::endpoint) is the data plane.
    pub async fn start_docker(opts: DockerServerOpts) -> Result<Self, ServerError> {
        let credential = NamespaceLlmCredential::from_env()?;
        let secret_env = embedding_env();
        let embedding_key_file = if secret_env.is_empty() {
            None
        } else {
            Some(SecretEnvFile::write_many(&secret_env)?)
        };
        let args = docker_run_args(&opts, embedding_key_file.as_ref());
        let args: Vec<&str> = args.iter().map(String::as_str).collect();

        // Best-effort: remove any stale container with the same name.
        let _ = run_docker(&["rm", "-fv", &opts.container_name]).await;

        let mut handle = Self {
            endpoint: format!("127.0.0.1:{}", opts.data_port)
                .parse()
                .expect("invariant: literal 127.0.0.1:port is a valid SocketAddr"),
            relay_endpoint: None,
            metrics: format!("127.0.0.1:{}", opts.metrics_port)
                .parse()
                .expect("invariant: literal 127.0.0.1:port is a valid SocketAddr"),
            backing: Backing::Container {
                name: opts.container_name.clone(),
            },
            // The admin plane is published on the host loopback at admin_port,
            // gated by the secret we booted with.
            admin_base: format!("http://127.0.0.1:{}", opts.admin_port),
            admin_secret: Secret::new(EVAL_ADMIN_SECRET),
            namespace: DEFAULT_NAMESPACE.to_string(),
            keep: false,
        };

        run_docker(&args).await?;
        drop(embedding_key_file);
        let mapping = run_docker(&["port", &opts.container_name, &format!("{RELAY_PORT}/tcp")])
            .await
            .map_err(|error| ServerError::RelayNotReady {
                port: 0,
                detail: error.to_string(),
            })?;
        let relay_endpoint = parse_relay_endpoint(&mapping)?;
        wait_healthy(&opts.container_name, opts.health_timeout).await?;
        await_relay(
            run_docker(&[
                "exec",
                &opts.container_name,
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
        CredentialRegistrar::new(relay_endpoint, credential)
            .register(&handle.key_minter())
            .await?;
        handle.relay_endpoint = Some(relay_endpoint);
        handle.publish_env_credentials(opts.admin_port, opts.metrics_port, relay_endpoint.port());
        Ok(handle)
    }

    /// Publish this container's credentials into the process environment so
    /// the scenario entry points that resolve them ambiently —
    /// [`KeyMinter::from_external_env`], [`AdminClient::from_external_env`],
    /// [`crate::client::metrics::metrics_addr_from_env`] — find the server we
    /// just booted.
    ///
    /// Those entry points exist because a scenario is handed only a data-plane
    /// `SocketAddr`; it has no way to learn the admin secret of a server the
    /// harness booted, and a docker-booted server's secret lives nowhere but
    /// this handle. Without this, every such scenario fails with "no admin
    /// secret configured" the moment a suite boots its own container instead
    /// of attaching to an operator's.
    ///
    /// Scoped to the current process, and only ever called on the docker path:
    /// [`external`](Self::external) reads these same variables rather than
    /// writing them, so attaching to an operator's server never overwrites
    /// what the operator set. Suites run one server per test process under
    /// nextest, so a single ambient set is unambiguous.
    fn publish_env_credentials(&self, admin_port: u16, metrics_port: u16, relay_port: u16) {
        std::env::set_var(
            CredentialRegistrar::ENV_CREDENTIAL_PORT,
            relay_port.to_string(),
        );
        std::env::set_var(crate::client::auth::ENV_ADMIN_SECRET, EVAL_ADMIN_SECRET);
        std::env::set_var(crate::client::auth::ENV_ADMIN_PORT, admin_port.to_string());
        std::env::set_var(crate::client::auth::ENV_NAMESPACE, &self.namespace);
        std::env::set_var(
            crate::client::metrics::ENV_METRICS_PORT,
            metrics_port.to_string(),
        );
    }

    /// The data-plane endpoint a client should connect to.
    #[must_use]
    pub fn endpoint(&self) -> SocketAddr {
        self.endpoint
    }

    /// The namespace credential relay address. External servers have no relay.
    #[must_use]
    pub fn credential_endpoint(&self) -> Option<SocketAddr> {
        self.relay_endpoint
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
            self.admin_base.clone(),
            self.admin_secret.clone(),
            self.namespace.clone(),
        )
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
    pub async fn stop(self) {
        if let Some(name) = container_to_remove(self.keep, &self.backing) {
            let _ = run_docker(&remove_argv(name)).await;
        }
    }

    /// Gracefully stop the container: `docker stop` sends SIGTERM and gives the
    /// server its shutdown-drain window (then SIGKILLs after docker's timeout),
    /// after which the container is removed — the volume is untouched. Contrast
    /// [`Self::stop`], which is `docker rm -f` (immediate SIGKILL, the crash
    /// path). Returns whether the graceful `docker stop` reported success; the
    /// subsequent remove is best-effort. A no-op (returns `true`) for external
    /// or kept servers.
    pub async fn stop_graceful(self) -> bool {
        let Some(name) = container_to_remove(self.keep, &self.backing) else {
            return true;
        };
        let stopped = run_docker(&["stop", name]).await.is_ok();
        let _ = run_docker(&remove_argv(name)).await;
        stopped
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        if let Some(name) = container_to_remove(self.keep, &self.backing) {
            // Best-effort synchronous cleanup — Drop can't await.
            let _ = std::process::Command::new("docker")
                .args(remove_argv(name))
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
        }
    }
}

#[cfg(test)]
mod teardown_tests {
    use super::{container_to_remove, remove_argv, Backing};

    fn owned() -> Backing {
        Backing::Container {
            name: "brain-eval-server".to_owned(),
        }
    }

    /// A handle that owns a container removes it on every exit path.
    #[test]
    fn an_owned_container_is_removed() {
        assert_eq!(
            container_to_remove(false, &owned()),
            Some("brain-eval-server")
        );
    }

    /// `keep_alive` is the contract a reads-only re-run depends on: the
    /// container stays up and the caller removes it. A path that dropped
    /// this check would destroy the ingest the next run was told to reuse.
    #[test]
    fn a_kept_container_is_never_removed() {
        assert_eq!(container_to_remove(true, &owned()), None);
    }

    /// An external server belongs to the operator. `docker rm` against it
    /// would be the harness destroying something it did not create.
    #[test]
    fn an_external_server_is_never_removed() {
        assert_eq!(container_to_remove(false, &Backing::External), None);
        assert_eq!(container_to_remove(true, &Backing::External), None);
    }

    /// `-v` takes the anonymous volumes with the container. Without it each
    /// booted container left two behind and a day of suite runs accumulated
    /// 61, which is invisible until the disk fills — so it is asserted
    /// rather than trusted to a comment.
    #[test]
    fn the_remove_argv_takes_anonymous_volumes_with_it() {
        let argv = remove_argv("brain-eval-server");
        assert_eq!(argv, ["rm", "-fv", "brain-eval-server"]);
        assert!(
            argv[1].contains('v'),
            "docker rm without -v leaks the image's anonymous volumes: {argv:?}"
        );
    }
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
