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

use std::future::Future;
use std::net::SocketAddr;
use std::time::Duration;

use tokio::process::Command;
use tokio::time::{sleep, timeout, Instant};

use crate::client::auth::{KeyMinter, Secret, DEFAULT_NAMESPACE};
use crate::client::{CredentialError, CredentialRegistrar, NamespaceLlmCredential};

/// Fixed admin bearer secret the eval boots its docker servers with and
/// mints against. The brain image ships a placeholder secret; we override it
/// with a known value so the eval (and only the eval) can reach the admin
/// plane. Not a real secret — the admin listener is published only to the
/// host loopback for the test's lifetime.
const EVAL_ADMIN_SECRET: &str = "eval-admin-secret";

const SECRET_ENV: [&str; 1] = ["BRAIN_EMBED_OPENAI_KEY"];
const PASSTHROUGH_ENV: [&str; 2] = ["BRAIN__LLM__MODEL", "BRAIN_LOG"];

const RELAY_PORT: u16 = 18081;
const RELAY_TIMEOUT: Duration = Duration::from_secs(10);
const LOOPBACK_CONFIDENTIAL_ENV: &str = "BRAIN__SERVER__LOOPBACK_CONFIDENTIAL=true";
const RELAY_SCRIPT: &str = r#"
use strict;
use warnings;
use IO::Socket::INET;
use POSIX qw(WNOHANG setsid);

my ($port, $host, $upstream_port) = @ARGV;
my $listener = IO::Socket::INET->new(
    LocalAddr => '0.0.0.0', LocalPort => $port,
    Listen => 16, ReuseAddr => 1, Proto => 'tcp',
) or die "credential relay listen: $!\n";
defined(my $daemon = fork()) or die "credential relay fork: $!\n";
exit 0 if $daemon;
setsid();
open STDIN, '<', '/dev/null';
open STDOUT, '>', '/dev/null';
open STDERR, '>', '/dev/null';
$SIG{PIPE} = 'IGNORE';

sub copy_stream {
    my ($source, $destination) = @_;
    my $buffer;
    while (my $length = sysread($source, $buffer, 16384)) {
        my $offset = 0;
        while ($offset < $length) {
            my $written = syswrite($destination, $buffer, $length - $offset, $offset);
            unless ($written) {
                shutdown($source, 0);
                shutdown($destination, 1);
                return;
            }
            $offset += $written;
        }
    }
    shutdown($destination, 1);
}

my @workers;
while (my $client = $listener->accept) {
    @workers = grep { waitpid($_, WNOHANG) == 0 } @workers;
    next if @workers >= 16;
    my $worker = fork();
    next unless defined $worker;
    if ($worker != 0) {
        push @workers, $worker;
        next;
    }
    close($listener);
    my $upstream = IO::Socket::INET->new(
        PeerAddr => $host, PeerPort => $upstream_port, Proto => 'tcp', Timeout => 1,
    ) or exit 1;
    my $upload = fork();
    exit 1 unless defined $upload;
    if ($upload == 0) {
        copy_stream($client, $upstream);
        exit 0;
    }
    copy_stream($upstream, $client);
    waitpid($upload, 0);
    exit 0;
}
"#;

fn parse_relay_endpoint(output: &str) -> Result<SocketAddr, ServerError> {
    output
        .lines()
        .find_map(|line| line.trim().strip_prefix("127.0.0.1:"))
        .and_then(|port| port.parse::<u16>().ok())
        .filter(|&port| port != 0)
        .map(|port| SocketAddr::from(([127, 0, 0, 1], port)))
        .ok_or_else(|| ServerError::RelayNotReady {
            port: 0,
            detail: format!("no valid loopback mapping in docker port output: {output:?}"),
        })
}

async fn await_relay(
    exec: impl Future<Output = Result<String, ServerError>>,
    port: u16,
    bound: Duration,
) -> Result<(), ServerError> {
    match timeout(bound, exec).await {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(ServerError::Docker { detail, .. })) => {
            Err(ServerError::RelayNotReady { port, detail })
        }
        Ok(Err(error)) => Err(error),
        Err(_) => Err(ServerError::RelayNotReady {
            port,
            detail: format!("no listener within {} ms", bound.as_millis()),
        }),
    }
}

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

/// Knobs for [`ServerHandle::start_docker`]. `Default` mirrors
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
    /// [`remove_volume`].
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

/// Remove a named docker volume (best-effort). Use after the last
/// container on it is gone to clean up a restart-recovery scenario.
pub async fn remove_volume(volume: &str) {
    let _ = run_docker(&["volume", "rm", "-f", volume]).await;
}

/// Container path for the model volume. It matches Brain's XDG lookup
/// directory when the classifier model path is unset or empty.
const MODELS_MOUNT: &str = "/xdg/brain/models";
/// Sets the XDG data home so classifier discovery uses [`MODELS_MOUNT`]
/// when the classifier model path is unset or empty.
const XDG_ENV: &str = "XDG_DATA_HOME=/xdg";
/// Points the cross-encoder at the reranker in the same mounted volume.
const RERANK_DIR_ENV: &str = "BRAIN_RERANK_MODEL_DIR=/xdg/brain/models/bge-reranker-base";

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

/// Temporary Docker env-file for the embedding endpoint key. The file is
/// created with owner-only permissions (0600 on Unix) and removed on drop.
/// Docker receives the file path in argv and records the resolved environment
/// in the container configuration.
struct SecretEnvFile {
    path: std::path::PathBuf,
}

impl SecretEnvFile {
    /// Write every `(key, value)` pair as its own line.
    fn write_many(pairs: &[(String, String)]) -> Result<Self, ServerError> {
        use std::io::Write;

        for (key, value) in pairs {
            if value.contains(['\n', '\r', '\0']) {
                return Err(ServerError::InvalidEnvFileValue(key.clone()));
            }
        }

        let path = std::env::temp_dir().join(format!(
            "brain-eval-env-{}-{}.env",
            std::process::id(),
            uuid::Uuid::now_v7()
        ));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&path)?;
        for (key, value) in pairs {
            writeln!(file, "{key}={value}")?;
        }
        Ok(Self { path })
    }

    fn path_str(&self) -> &str {
        self.path
            .to_str()
            .expect("invariant: temp_dir()-derived path is valid UTF-8 on this host")
    }
}

impl Drop for SecretEnvFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn embedding_env() -> Vec<(String, String)> {
    let mut secret_env: Vec<(String, String)> = Vec::new();
    for key in SECRET_ENV {
        if let Ok(v) = std::env::var(key) {
            if !v.is_empty() {
                secret_env.push((key.to_string(), v));
            }
        }
    }
    secret_env
}

fn docker_run_args(
    opts: &DockerServerOpts,
    embedding_key_file: Option<&SecretEnvFile>,
) -> Vec<String> {
    let data_map = format!("{}:8080", opts.data_port);
    let metrics_map = format!("{}:9091", opts.metrics_port);
    // Publish the admin plane so the host can mint keys. The image binds
    // it to loopback by default; we rebind it to the container's external
    // interface (see admin_addr_env) and map it out here.
    let admin_map = format!("{}:9092", opts.admin_port);
    let credential_map = format!("127.0.0.1::{RELAY_PORT}");
    // Mount the model volume read-only at the XDG models directory.
    let model_mount = format!("{}:{MODELS_MOUNT}:ro", opts.models_volume);
    let arena_env = format!("BRAIN__SHARD__ARENA_CAPACITY_BYTES={}", opts.arena_capacity);
    let image = format!("brain:{}", opts.image_tag);
    // Optional persistent data volume (for restart-recovery).
    let data_mount = opts
        .data_volume
        .as_ref()
        .map(|v| format!("{v}:/var/lib/brain/data"));
    // Bind the admin plane to the container's external interface (it
    // defaults to loopback) and gate it with a known secret, so the eval
    // can mint per-space data-plane keys through the published port. The
    // admin listener is fail-closed: it refuses to start without a token.
    let admin_addr_env = "BRAIN__SERVER__ADMIN_ADDR=0.0.0.0:9092".to_string();
    let admin_token_env = format!("BRAIN__ADMIN__TOKEN={EVAL_ADMIN_SECRET}");

    // Pass nonempty `BRAIN__LLM__MODEL` and `BRAIN_LOG` values via `-e`.
    let mut extra_env: Vec<String> = Vec::new();
    for key in PASSTHROUGH_ENV {
        if let Ok(v) = std::env::var(key) {
            if !v.is_empty() {
                extra_env.push(format!("{key}={v}"));
            }
        }
    }

    // Per-test, not global: see `DockerServerOpts::rerank`. Off by
    // default keeps every gate on the configuration its floor was
    // calibrated against.
    let rerank_env = format!("BRAIN__RERANK__ENABLED={}", opts.rerank);

    let mut args: Vec<&str> = vec![
        "run",
        "-d",
        "--name",
        &opts.container_name,
        // io_uring under Docker Desktop's VM needs the default seccomp
        // profile relaxed AND the memlock rlimit raised.
        "--security-opt",
        "seccomp=unconfined",
        "--ulimit",
        "memlock=-1",
        "-p",
        &data_map,
        "-p",
        &metrics_map,
        "-p",
        &admin_map,
        "-p",
        &credential_map,
        "-v",
        &model_mount,
    ];
    if let Some(mount) = data_mount.as_deref() {
        args.push("-v");
        args.push(mount);
    }
    // Embeddings come from the configured endpoint. HyPE tuning uses
    // config overrides.
    args.extend_from_slice(&[
        // Set the XDG data home for classifier discovery when the
        // classifier model path is unset or empty.
        "-e",
        XDG_ENV,
        // `BRAIN__RERANK__ENABLED` follows `DockerServerOpts::rerank`, which
        // is off by default. Brain refuses to start a shard if an enabled
        // reranker cannot load.
        "-e",
        &rerank_env,
        "-e",
        "BRAIN__EXTRACTORS__HYPE__NUM_QUESTIONS=6",
        "-e",
        &arena_env,
        "-e",
        &admin_addr_env,
        "-e",
        &admin_token_env,
        "-e",
        LOOPBACK_CONFIDENTIAL_ENV,
    ]);
    for e in &extra_env {
        args.push("-e");
        args.push(e);
    }
    // When reranking is enabled, eval pins the cross-encoder directory
    // to bge-reranker-base in the mounted model volume.
    if opts.rerank {
        args.push("-e");
        args.push(RERANK_DIR_ENV);
    }
    if let Some(f) = embedding_key_file {
        args.push("--env-file");
        args.push(f.path_str());
    }
    args.push(&image);
    args.into_iter().map(str::to_owned).collect()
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
        handle
            .wait_healthy(&opts.container_name, opts.health_timeout)
            .await?;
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

    /// Force-remove the container and its anonymous volumes on a best-effort basis.
    /// External and kept servers are left running. Drop also attempts cleanup.
    ///
    /// Named volumes persist across boots. Callers can delete them with
    /// [`remove_volume`].
    pub async fn stop(self) {
        if self.keep {
            return;
        }
        if let Backing::Container { name } = &self.backing {
            let _ = run_docker(&["rm", "-fv", name]).await;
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
        if self.keep {
            return true;
        }
        if let Backing::Container { name } = &self.backing {
            let stopped = run_docker(&["stop", name]).await.is_ok();
            let _ = run_docker(&["rm", "-fv", name]).await;
            return stopped;
        }
        true
    }

    /// Poll the Docker healthcheck until it reports `healthy`.
    /// Return an error with the log tail upon detecting an exited or dead
    /// container, or when the deadline expires.
    async fn wait_healthy(&self, name: &str, timeout: Duration) -> Result<(), ServerError> {
        let deadline = Instant::now() + timeout;
        loop {
            let status = run_docker(&["inspect", "-f", "{{.State.Health.Status}}", name])
                .await
                .map(|out| out.trim().to_string())
                .unwrap_or_default();

            if status == "healthy" {
                return Ok(());
            }

            // `.State.Health.Status` is empty for a container that is not
            // running, so a dead container is indistinguishable from one
            // still starting. Ask about the state itself.
            let state = run_docker(&["inspect", "-f", "{{.State.Status}}", name])
                .await
                .map(|out| out.trim().to_string())
                .unwrap_or_default();
            if state == "exited" || state == "dead" {
                let code = run_docker(&["inspect", "-f", "{{.State.ExitCode}}", name])
                    .await
                    .map(|out| out.trim().to_string())
                    .unwrap_or_else(|_| "?".to_string());
                return Err(ServerError::ContainerExited {
                    code,
                    log_tail: container_log_tail(name).await,
                });
            }

            if Instant::now() >= deadline {
                // Read the log BEFORE returning: `Drop` removes the
                // container, taking the cause with it.
                return Err(ServerError::HealthTimeout {
                    timeout,
                    log_tail: container_log_tail(name).await,
                });
            }
            sleep(Duration::from_millis(500)).await;
        }
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        if self.keep {
            return;
        }
        if let Backing::Container { name } = &self.backing {
            // Best-effort synchronous cleanup — Drop can't await.
            let _ = std::process::Command::new("docker")
                .args(["rm", "-fv", name])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
        }
    }
}

/// Request the last 40 container log lines and combine stdout followed by stderr.
/// Return a diagnostic if Docker cannot be invoked or both streams are blank.
async fn container_log_tail(name: &str) -> String {
    let output = Command::new("docker")
        .args(["logs", "--tail", "40", name])
        .output()
        .await;
    match output {
        Ok(out) => {
            let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
            let err = String::from_utf8_lossy(&out.stderr);
            if !err.trim().is_empty() {
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(&err);
            }
            let text = text.trim().to_string();
            if text.is_empty() {
                "(container produced no log output)".to_string()
            } else {
                text
            }
        }
        Err(e) => format!("(could not read container log: {e})"),
    }
}

/// Run a `docker` subcommand, returning stdout on success.
async fn run_docker(args: &[&str]) -> Result<String, ServerError> {
    let output = Command::new("docker")
        .args(args)
        .output()
        .await
        .map_err(|e| ServerError::Docker {
            context: args.first().unwrap_or(&"?").to_string(),
            detail: format!("spawn failed: {e}"),
        })?;
    if !output.status.success() {
        return Err(ServerError::Docker {
            context: args.first().unwrap_or(&"?").to_string(),
            detail: String::from_utf8_lossy(&output.stderr).trim().to_string(),
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

#[cfg(test)]
mod forwarded_env_tests {
    use super::*;

    #[test]
    fn env_file_refuses_a_value_with_a_newline() {
        let result = SecretEnvFile::write_many(&[("TEST_KEY".into(), "first\nsecond".into())]);
        assert!(matches!(result, Err(ServerError::InvalidEnvFileValue(key)) if key == "TEST_KEY"));
    }

    #[test]
    fn env_file_refuses_a_value_with_a_carriage_return() {
        let result = SecretEnvFile::write_many(&[("TEST_KEY".into(), "first\rsecond".into())]);
        assert!(matches!(result, Err(ServerError::InvalidEnvFileValue(key)) if key == "TEST_KEY"));
    }

    #[test]
    fn env_file_refuses_a_value_with_a_nul() {
        let result = SecretEnvFile::write_many(&[("TEST_KEY".into(), "first\0second".into())]);
        assert!(matches!(result, Err(ServerError::InvalidEnvFileValue(key)) if key == "TEST_KEY"));
    }

    #[test]
    fn docker_run_publishes_the_relay_and_excludes_the_llm_key() {
        let env_file = SecretEnvFile::write_many(&[(
            "BRAIN_EMBED_OPENAI_KEY".into(),
            "test-embedding-key".into(),
        )])
        .expect("write test embedding env file");
        let args = docker_run_args(&DockerServerOpts::default(), Some(&env_file));
        assert!(args
            .windows(2)
            .any(|pair| pair == ["-p", "127.0.0.1::18081"]));
        assert!(args
            .windows(2)
            .any(|pair| pair == ["-e", "BRAIN__SERVER__LOOPBACK_CONFIDENTIAL=true"]));
        assert!(args
            .windows(2)
            .any(|pair| pair == ["--env-file", env_file.path_str()]));
        assert!(args.iter().all(|arg| !arg.contains("BRAIN__LLM__API_KEY")));
        let contents = std::fs::read_to_string(env_file.path_str()).expect("read test fixture");
        assert_eq!(contents, "BRAIN_EMBED_OPENAI_KEY=test-embedding-key\n");
        for key in PASSTHROUGH_ENV
            .into_iter()
            .filter(|key| key.starts_with("BRAIN__LLM__"))
        {
            assert_eq!(key, "BRAIN__LLM__MODEL");
        }
        assert_eq!(SECRET_ENV, ["BRAIN_EMBED_OPENAI_KEY"]);
    }

    #[test]
    fn docker_port_output_requires_a_valid_ipv4_loopback_mapping() {
        let expected = SocketAddr::from(([127, 0, 0, 1], 29093));
        for output in ["127.0.0.1:29093\n", "[::1]:29092\n127.0.0.1:29093\n"] {
            assert_eq!(
                parse_relay_endpoint(output).expect("relay mapping"),
                expected
            );
        }
        for output in ["", "[::1]:29092\n", "127.0.0.1:garbage\n", "127.0.0.1:0\n"] {
            assert!(matches!(
                parse_relay_endpoint(output),
                Err(ServerError::RelayNotReady { port: 0, detail })
                    if detail.ends_with(&format!("{output:?}"))
            ));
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

    #[tokio::test]
    async fn relay_exec_times_out_without_readiness() {
        let result = await_relay(std::future::pending(), 29093, Duration::from_millis(100)).await;
        assert!(
            matches!(result, Err(ServerError::RelayNotReady { port: 29093, detail })
                if detail == "no listener within 100 ms")
        );
    }

    #[tokio::test]
    async fn relay_exec_preserves_docker_failure_detail() {
        let exec = std::future::ready(Err(ServerError::Docker {
            context: "exec".to_string(),
            detail: "credential relay listen: Address already in use".to_string(),
        }));
        let result = await_relay(exec, 29093, Duration::from_millis(100)).await;
        assert!(
            matches!(result, Err(ServerError::RelayNotReady { port: 29093, detail })
                if detail.contains("Address already in use"))
        );
    }

    #[tokio::test]
    async fn relay_exec_success_confirms_readiness() {
        let exec = std::future::ready(Ok(String::new()));
        assert!(await_relay(exec, 29093, Duration::from_millis(100))
            .await
            .is_ok());
    }
}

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
