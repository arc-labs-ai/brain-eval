//! Constructing a `ServerHandle`: attaching to an external server or booting a container.

use std::net::SocketAddr;

use crate::client::auth::{
    Secret, DEFAULT_ADMIN_PORT, DEFAULT_NAMESPACE, ENV_ADMIN_PORT, ENV_ADMIN_SECRET, ENV_NAMESPACE,
};
use crate::client::{CredentialRegistrar, Environment, NamespaceLlmCredential};

use super::byok::{await_relay, parse_relay_endpoint, RELAY_PORT, RELAY_SCRIPT, RELAY_TIMEOUT};
use super::docker::{embedding_env, run_docker, OwnedContainer, ProviderEnv};
use super::health::wait_healthy;
use super::secrets::SecretEnvFile;
use super::{DockerProviderBinding, DockerServerOpts, ServerError, ServerHandle};

/// Fixed admin bearer secret the eval boots its docker servers with and
/// mints against. The brain image ships a placeholder secret; we override it
/// with a known value so the eval (and only the eval) can reach the admin
/// plane. Not a real secret — the admin listener is published only to the
/// host loopback for the test's lifetime.
const EVAL_ADMIN_SECRET: &str = "eval-admin-secret";

impl ServerHandle {
    /// Use a server this process did not start. Dropping the handle does
    /// not stop it. The admin plane (for [`key_minter`](Self::key_minter)) is
    /// resolved from `env` — see [`KeyMinter::external`](crate::client::auth::KeyMinter::external).
    #[must_use]
    pub fn external(endpoint: SocketAddr, env: &Environment) -> Self {
        let admin_port = env
            .var(ENV_ADMIN_PORT)
            .and_then(|value| value.parse().ok())
            .unwrap_or(DEFAULT_ADMIN_PORT);
        Self {
            endpoint,
            registrar: None,
            metrics: crate::client::metrics::metrics_addr(endpoint, env),
            container: None,
            admin_port,
            admin_secret: Secret::new(env.var(ENV_ADMIN_SECRET).unwrap_or_default()),
            namespace: env
                .var(ENV_NAMESPACE)
                .unwrap_or_else(|| DEFAULT_NAMESPACE.to_owned()),
            env: env.clone(),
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
    pub async fn from_env_or_docker(
        opts: DockerServerOpts,
        env: &Environment,
    ) -> Result<Self, ServerError> {
        match env.var("BRAIN_EVAL_ENDPOINT") {
            Some(raw) if !raw.trim().is_empty() => {
                let addr = raw
                    .trim()
                    .parse::<SocketAddr>()
                    .map_err(|_| ServerError::BadEndpoint(raw))?;
                Ok(Self::external(addr, env))
            }
            _ => Self::start_docker(opts, env).await,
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
    /// The provider keys and passthrough variables come from `env`.
    pub async fn start_docker(
        opts: DockerServerOpts,
        env: &Environment,
    ) -> Result<Self, ServerError> {
        let credential = NamespaceLlmCredential::from_environment(env)?;
        let admin_secret = Secret::new(EVAL_ADMIN_SECRET);
        let mut entries = embedding_env(env);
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
            env,
        )
        .await
    }

    /// Start a server with a resolved provider binding and namespace.
    /// A zero host port asks Docker for a free loopback port; passthrough
    /// variables come from `env`.
    pub async fn start_bound_docker(
        opts: DockerServerOpts,
        binding: DockerProviderBinding,
        namespace: String,
        env: &Environment,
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
            env,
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
        env: &Environment,
    ) -> Result<Self, ServerError> {
        let container = OwnedContainer::create(&opts, embedding_key_file, provider, env).await?;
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
            env: env.clone(),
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
