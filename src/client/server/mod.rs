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
//! The docker path boots the **full production capability stack**: it mounts
//! the `brain-models` volume (provisioned by brain-db's
//! `.devcontainer/bootstrap-model.sh`) at the location Brain's own model
//! discovery reads, `$XDG_DATA_HOME/brain/models`, so the embedder and the
//! GLiNER classifier both resolve without any path being pinned. The
//! classifier therefore loads whenever the volume carries the model, and
//! degrades quietly when it does not — the suite exercises the real read +
//! extraction paths rather than a server with its second tier dark. Rerank
//! stays off deliberately; nothing here measures it. The LLM is the one external dependency, and a
//! hard one: write-time HyPE is mandatory, so the server refuses to boot
//! without a provider key. The eval forwards the single shared credential
//! `BRAIN__LLM__API_KEY` from its own environment into the container
//! (provider derived from `BRAIN__LLM__MODEL`).

use std::net::SocketAddr;
use std::time::Duration;

use crate::client::auth::{KeyMinter, Secret, DEFAULT_NAMESPACE};

mod docker;
mod health;
mod opts;
mod secrets;

use docker::run_docker;
use opts::{EMBED_DIR_ENV, MODELS_MOUNT, RERANK_DIR_ENV, XDG_ENV};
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
    /// Carries the tail of the container's log, because the handle removes
    /// the container on drop: without this the only thing an operator ever
    /// saw was "did not become healthy", while the line that said why — a
    /// model path that is not a directory, a rejected LLM key — died with
    /// the container. A boot failure should cost one read, not a rerun.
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
    /// `BRAIN_EVAL_ENDPOINT` was set but is not a valid `host:port`.
    #[error("BRAIN_EVAL_ENDPOINT is not a valid host:port: {0}")]
    BadEndpoint(String),
    /// Failed to write the temporary env-file used to forward a secret
    /// into the container without putting it in the process's argv.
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
        // Best-effort: remove any stale container with the same name.
        let _ = run_docker(&["rm", "-fv", &opts.container_name]).await;

        let data_map = format!("{}:8080", opts.data_port);
        let metrics_map = format!("{}:9091", opts.metrics_port);
        // Publish the admin plane so the host can mint keys. The image binds
        // it to loopback by default; we rebind it to the container's external
        // interface (see admin_addr_env) and map it out here.
        let admin_map = format!("{}:9092", opts.admin_port);
        // The whole model volume mounts at /models; the env vars below point
        // each tier at its subdirectory.
        // Mounted where Brain already looks, not at a bespoke path: the
        // classifier and the embedder both resolve
        // `$XDG_DATA_HOME/brain/models/<name>`, and the volume's layout is
        // already `bge-small-en-v1.5/` + `gliner-small-v2.1/` side by side.
        // Lining the two up means every tier auto-discovers its model with
        // no path pinned — see the `XDG_DATA_HOME` env below.
        let model_mount = format!("{}:{MODELS_MOUNT}:ro", opts.models_volume);
        let arena_env = format!("BRAIN__SHARD__ARENA_CAPACITY_BYTES={}", opts.arena_capacity);
        let image = format!("brain:{}", opts.image_tag);
        // Optional persistent data volume (for restart-recovery).
        let data_mount = opts
            .data_volume
            .as_ref()
            .map(|v| format!("{v}:/var/lib/brain/data"));
        // Forward the LLM credential configuration into the container.
        //
        // `BRAIN__LLM__API_KEY` alone no longer boots a server, and the whole
        // live tier failed on that for weeks with every one of its 21 tests
        // dying in under half a second:
        //
        //     config error: invalid config: `[llm.broker]` is missing. Brain
        //     resolves an LLM credential per namespace: the serving key is not
        //     known until a write names its namespace, so there is nothing for
        //     a process-wide key to serve. `[llm] api_key` is not a
        //     substitute.
        //
        // So the broker is what has to be forwarded. `scripts/ci-llm-broker.py`
        // is the stand-in CI runs for the Arc gateway; point
        // `BRAIN__LLM__BROKER__URL` at it and `BRAIN__LLM__BROKER__SERVICE_KEY`
        // is Brain's own identity to it — not a provider key.
        //
        // `BRAIN__LLM__API_KEY` is deliberately NOT forwarded when a broker is
        // configured, and that is not an optimisation — forwarding it breaks
        // the boot.
        //
        // Brain's own config says of `[llm] api_key`: "Not the serving
        // credential: every namespace resolves its own key through
        // `[llm.broker]`. This one is read only by the shard-wide consumers
        // that still hold a process-wide client. Setting it does not make a
        // keyless namespace work." So it buys nothing here.
        //
        // What it costs is a hard failure. `preflight_llm_auth` makes a
        // 1-token completion at boot *only when the key is present* —
        // otherwise it returns `Skipped` — and a rejected key is
        // `refusing to start`. Forwarding a key the provider will not accept
        // therefore turns every live gate into a boot failure, which is
        // exactly what the first run after the broker landed produced:
        //
        //     LLM credential rejected — refusing to start … provider
        //     `anthropic` rejected the [llm] api_key
        //
        // The broker holds the real credential and proxies completions, so
        // the server never needs one of its own.
        //
        // The service key rides a 0600 temp env-file (see `SecretEnvFile`)
        // rather than `-e`, so it never lands in this process's argv.
        let broker_configured = std::env::var("BRAIN__LLM__BROKER__URL")
            .map(|v| !v.is_empty())
            .unwrap_or(false);
        let mut secret_env: Vec<(String, String)> = Vec::new();
        let forwarded: &[&str] = if broker_configured {
            &["BRAIN__LLM__BROKER__SERVICE_KEY"]
        } else {
            // No broker: the server will refuse to boot on config validation
            // regardless, but forward the key so the failure is about the
            // missing broker rather than a second missing thing.
            &["BRAIN__LLM__API_KEY", "BRAIN__LLM__BROKER__SERVICE_KEY"]
        };
        for key in forwarded {
            if let Ok(v) = std::env::var(key) {
                if !v.is_empty() {
                    secret_env.push(((*key).to_string(), v));
                }
            }
        }
        let llm_key_file: Option<SecretEnvFile> = if secret_env.is_empty() {
            None
        } else {
            Some(SecretEnvFile::write_many(&secret_env)?)
        };
        // Bind the admin plane to the container's external interface (it
        // defaults to loopback) and gate it with a known secret, so the eval
        // can mint per-space data-plane keys through the published port. The
        // admin listener is fail-closed: it refuses to start without a token.
        let admin_addr_env = "BRAIN__SERVER__ADMIN_ADDR=0.0.0.0:9092".to_string();
        let admin_token_env = format!("BRAIN__ADMIN__TOKEN={EVAL_ADMIN_SECRET}");

        // Pass through non-secret config the caller set in its own env: the
        // LLM model (provider is derived from it) and the log filter (so a
        // staged/probe run can turn on the server's `brain_debug::stage`
        // journal). The API key is NOT here — it rides the 0600 env-file.
        let mut extra_env: Vec<String> = Vec::new();
        for key in ["BRAIN__LLM__MODEL", "BRAIN_LOG", "BRAIN__LLM__BROKER__URL"] {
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
            // A broker running on the host (as in CI) is not reachable from
            // inside the container by `127.0.0.1`. This mapping is what makes
            // `BRAIN__LLM__BROKER__URL=http://host.docker.internal:9099`
            // resolve on Linux runners, where Docker Desktop's automatic
            // mapping does not exist.
            "--add-host",
            "host.docker.internal:host-gateway",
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
            "-v",
            &model_mount,
        ];
        if let Some(mount) = data_mount.as_deref() {
            args.push("-v");
            args.push(mount);
        }
        // Measured capability stack: embed + gliner NER load from
        // the mounted volume; every tier stays enabled so the suite tests the
        // real read + extraction paths. The model dirs stay bespoke deploy
        // path (`BRAIN_EMBED_MODEL_DIR`); the
        // classifier model path and HyPE tuning ride the generic
        // `BRAIN__SECTION__FIELD` config override. HyPE itself is mandatory
        // and always-on — there is no enable flag.
        args.extend_from_slice(&[
            "-e",
            XDG_ENV,
            "-e",
            EMBED_DIR_ENV,
            // Rerank stays OFF. Brain treats an enabled-but-unloadable
            // capability as a hard shard-spawn failure, so pointing at a
            // cross-encoder the host may not have turns every self-booting
            // live test into a 180s health-check timeout whose message says
            // only "did not become healthy" — the one failure mode that
            // costs three minutes to learn nothing. The suite does not
            // measure rerank, so enabling it bought nothing and risked that.
            "-e",
            // Rerank ON, and the baseline is why.
            //
            // `tests/baselines/recall_quality.txt` was blessed *with the
            // cross-encoder on* — its own header says so: "With the
            // cross-encoder reranker on, recall@1 over the near-duplicate
            // probe texts swings ~0.84-0.96 (recall@K stays 1.0)." Booting
            // with rerank off measured a different system than the baseline
            // describes, so `regression_live` compared apples to oranges and
            // failed permanently: recall@1 0.100 against a 0.97 floor. The
            // probes are near-duplicates by design, which is exactly the case
            // embedding similarity cannot separate and a cross-encoder can.
            //
            // This was previously off for a good reason: Brain treats an
            // enabled-but-unloadable capability as a hard shard-spawn
            // failure, and a missing model turned every self-booting live
            // test into a 180s "did not become healthy" timeout that said
            // nothing. That reason is gone — `wait_healthy` now detects the
            // exited container and reports its log, so the same mistake
            // surfaces in well under a second with the server's own words.
            //
            // The model ships in the same `brain-models` volume already
            // mounted for the embedder, so nothing new has to be provisioned.
            &rerank_env,
            // The GLiNER classifier path is still NOT pinned, and now it
            // does not need to be. Brain treats a configured-but-unloadable
            // model as a hard shard-spawn failure, so naming a path the
            // volume may not hold turned every self-booting test into a 180s
            // "did not become healthy" timeout. Mounting the volume at the
            // XDG location instead means the tier loads when the model is
            // there and degrades quietly when it is not — the same discovery
            // the long-running dev server uses — so the suites exercise the
            // classifier without the pinning trap.
            "-e",
            "BRAIN__EXTRACTORS__HYPE__NUM_QUESTIONS=6",
            "-e",
            &arena_env,
            "-e",
            &admin_addr_env,
            "-e",
            &admin_token_env,
        ]);
        for e in &extra_env {
            args.push("-e");
            args.push(e);
        }
        // The cross-encoder needs its model directory, but only when it is
        // actually enabled — naming a path for a disabled capability is noise,
        // and Brain would fail the shard spawn if the path were wrong.
        //
        // This has to sit OUTSIDE the `llm_key_file` block below. It was
        // inside it, which the indentation hid: `BRAIN__RERANK__ENABLED` is
        // pushed unconditionally above, so a rerank-enabled run without an LLM
        // key would have enabled the cross-encoder while withholding its model
        // directory — the enabled-but-unloadable case that costs a hard
        // shard-spawn failure. Brain needs a key to boot at all, so that
        // combination is unreachable today; it should not depend on that.
        if opts.rerank {
            args.push("-e");
            args.push(RERANK_DIR_ENV);
        }
        if let Some(f) = llm_key_file.as_ref() {
            args.push("--env-file");
            args.push(f.path_str());
        }
        args.push(&image);
        run_docker(&args).await?;
        // `llm_key_file` (if any) is removed here when it drops at the end
        // of this function's scope — its job (getting the secret into the
        // `docker run` invocation) is done once that call returns.

        let handle = Self {
            endpoint: format!("127.0.0.1:{}", opts.data_port)
                .parse()
                .expect("invariant: literal 127.0.0.1:port is a valid SocketAddr"),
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

        handle
            .wait_healthy(&opts.container_name, opts.health_timeout)
            .await?;
        handle.publish_env_credentials(opts.admin_port, opts.metrics_port);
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
    fn publish_env_credentials(&self, admin_port: u16, metrics_port: u16) {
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
