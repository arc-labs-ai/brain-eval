//! Every `docker` subprocess invocation the handle makes.

use std::future::Future;
use std::time::Duration;

use tokio::process::Command;
use tokio::time::{sleep_until, timeout_at, Instant};

use super::byok::{LOOPBACK_CONFIDENTIAL_ENV, RELAY_PORT};
use super::opts::{MODELS_MOUNT, RERANK_DIR_ENV, XDG_ENV};
use super::secrets::SecretEnvFile;
use super::{DockerServerOpts, ServerError};
use crate::client::Environment;

const REMOVE_TIMEOUT: Duration = Duration::from_secs(5);

/// Remove a named docker volume (best-effort). Use after the last
/// container on it is gone to clean up a restart-recovery scenario.
/// All removal attempts and backoff share a two-second deadline.
pub async fn remove_volume(volume: &str) {
    let args = ["volume", "rm", "-f", volume];
    remove_volume_with(volume, || run_docker(&args)).await;
}

async fn remove_volume_with<F>(volume: &str, mut attempt: impl FnMut() -> F)
where
    F: Future<Output = Result<String, ServerError>>,
{
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let result = timeout_at(deadline, attempt())
            .await
            .map_err(|source| ServerError::VolumeRemovalTimeout { source })
            .and_then(|result| result);
        match result {
            Ok(_) => return,
            Err(error) if volume_in_use(&error) => {
                sleep_until(deadline.min(Instant::now() + Duration::from_millis(100))).await;
                if Instant::now() >= deadline {
                    tracing::warn!(volume, %error, "Docker volume cleanup deadline exhausted");
                    return;
                }
            }
            Err(error @ ServerError::VolumeRemovalTimeout { .. }) => {
                tracing::warn!(volume, %error, "Docker volume cleanup deadline exhausted");
                return;
            }
            Err(error) => {
                tracing::warn!(volume, %error, "Docker volume cleanup failed");
                return;
            }
        }
    }
}

fn volume_in_use(error: &ServerError) -> bool {
    matches!(error, ServerError::Docker { detail, .. } if detail.contains("volume is in use"))
}

#[cfg(test)]
mod volume_cleanup_tests {
    use std::future::pending;

    use super::*;

    const DEADLINE: Duration = Duration::from_secs(2);
    const TIMER_RESOLUTION: Duration = Duration::from_millis(1);

    #[tokio::test(start_paused = true)]
    async fn busy_backoff_stops_at_cleanup_deadline() {
        let start = Instant::now();
        let mut attempts = 0;
        remove_volume_with("fixture-volume", || {
            attempts += 1;
            async {
                sleep_until(start + Duration::from_millis(1_950)).await;
                Err(ServerError::Docker {
                    context: "volume".into(),
                    detail: "volume is in use".into(),
                })
            }
        })
        .await;

        let elapsed = start.elapsed();
        assert!(
            (DEADLINE..=DEADLINE + TIMER_RESOLUTION).contains(&elapsed),
            "busy cleanup must stop at the original two-second deadline, took {elapsed:?}"
        );
        assert_eq!(attempts, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn stalled_attempt_stops_at_cleanup_deadline() {
        let start = Instant::now();
        let mut attempts = 0;
        remove_volume_with("fixture-volume", || {
            attempts += 1;
            pending()
        })
        .await;

        let elapsed = start.elapsed();
        assert!(
            (DEADLINE..=DEADLINE + TIMER_RESOLUTION).contains(&elapsed),
            "stalled cleanup must stop at the original two-second deadline, took {elapsed:?}"
        );
        assert_eq!(attempts, 1);
    }
}

/// Tail of a container's log, merging both streams.
///
/// `docker logs` replays the container's stdout on stdout and its stderr on
/// stderr. `run_docker` returns stdout only, so a server that reports a fatal
/// config error on stderr — which Brain does — produced an empty tail, and
/// every boot failure read `log_tail: ""`. The whole point of capturing the
/// tail is the line that says why; dropping half the streams dropped it.
pub async fn container_log_tail(name: &str) -> String {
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
pub async fn run_docker(args: &[&str]) -> Result<String, ServerError> {
    let output = Command::new("docker")
        .args(args)
        .kill_on_drop(true)
        .output()
        .await;
    docker_output(args[0], output)
}

fn docker_output(
    context: &str,
    output: std::io::Result<std::process::Output>,
) -> Result<String, ServerError> {
    let output = output.map_err(|error| ServerError::Docker {
        context: context.to_owned(),
        detail: format!("spawn failed: {error}"),
    })?;
    if !output.status.success() {
        return Err(ServerError::Docker {
            context: context.to_owned(),
            detail: failure_detail(&output),
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Explicit provider network settings for an owned eval container.
#[derive(Default)]
pub struct ProviderEnv<'a> {
    pub embedding_base_url: Option<&'a str>,
    pub allow_loopback: bool,
}

/// Container ownership is tied to an immutable ID, including on cancellation.
pub struct OwnedContainer {
    id: String,
    remove_on_drop: bool,
}

impl OwnedContainer {
    pub async fn create(
        opts: &DockerServerOpts,
        secret_file: Option<SecretEnvFile>,
        provider: ProviderEnv<'_>,
        env: &Environment,
    ) -> Result<Self, ServerError> {
        let args = docker_create_args(opts, secret_file.as_ref(), provider, env);
        // Keep the create owner alive until Docker returns the container ID,
        // even if the awaiting task or its runtime is gone.
        let (send, receive) = tokio::sync::oneshot::channel();
        std::thread::Builder::new()
            .name("eval-docker-create".into())
            .spawn(move || {
                let output = std::process::Command::new("docker").args(&args).output();
                drop(secret_file);
                let result = docker_output("create", output)
                    .and_then(|output| Self::from_create_output(&output));
                let _ = send.send(result);
            })
            .map_err(|error| ServerError::Docker {
                context: "create".into(),
                detail: format!("could not start create worker: {error}"),
            })?;
        receive
            .await
            .map_err(|error| ServerError::Docker {
                context: "create".into(),
                detail: format!("create worker did not return: {error}"),
            })
            .and_then(|result| result)
            .map_err(|source| ServerError::CreateUnconfirmed {
                source: Box::new(source),
            })
    }

    fn from_create_output(output: &str) -> Result<Self, ServerError> {
        let id = output.trim();
        if id.len() != 64 || !id.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(ServerError::Docker {
                context: "create".into(),
                detail: "did not return a full container ID".into(),
            });
        }
        Ok(Self {
            id: id.to_owned(),
            remove_on_drop: true,
        })
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn release(mut self) {
        self.remove_on_drop = false;
    }

    pub async fn remove(&self) -> Result<(), ServerError> {
        if let Err(error) = self.remove_once().await {
            tracing::warn!(container_id = self.id(), %error, "Docker removal failed; retrying");
            self.remove_once()
                .await
                .map_err(|source| ServerError::RemovalUnconfirmed {
                    container_id: self.id.clone(),
                    source: Box::new(source),
                })?;
        }
        Ok(())
    }

    async fn remove_once(&self) -> Result<(), ServerError> {
        tokio::time::timeout(REMOVE_TIMEOUT, run_docker(&self.remove_args()))
            .await
            .map_err(|source| ServerError::RemovalTimeout {
                timeout: REMOVE_TIMEOUT,
                source,
            })??;
        Ok(())
    }

    /// `-v` removes anonymous image volumes and preserves named volumes.
    fn remove_args(&self) -> [&str; 3] {
        ["rm", "-fv", &self.id]
    }
}

impl Drop for OwnedContainer {
    fn drop(&mut self) {
        if self.remove_on_drop {
            remove_in_background(&self.remove_args());
        }
    }
}

fn failure_detail(output: &std::process::Output) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let diagnostic = if stderr.trim().is_empty() {
        stdout.trim()
    } else {
        stderr.trim()
    };
    if diagnostic.is_empty() {
        output.status.to_string()
    } else {
        format!("{}: {diagnostic}", output.status)
    }
}

/// Start removal even when the caller is dropping its Tokio runtime. The
/// child can finish independently; reaping it never waits on the caller.
fn remove_in_background(args: &[&str]) {
    match std::process::Command::new("docker")
        .args(args)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
    {
        Ok(mut child) => {
            let reap = move || match child.wait() {
                Ok(status) if status.success() => {}
                Ok(status) => tracing::warn!(status = %status, "Docker cleanup failed"),
                Err(error) => tracing::warn!(%error, "could not reap Docker cleanup"),
            };
            if let Err(error) = std::thread::Builder::new()
                .name("eval-docker-reap".into())
                .spawn(reap)
            {
                tracing::warn!(%error, "could not start Docker cleanup reaper");
            }
        }
        Err(error) => tracing::warn!(%error, "could not start Docker cleanup"),
    }
}

const SECRET_ENV: [&str; 1] = ["BRAIN_EMBED_OPENAI_KEY"];
const PASSTHROUGH_ENV: [&str; 2] = ["BRAIN__LLM__MODEL", "BRAIN_LOG"];

/// The embedding provider key `env` holds, for the container's secret
/// env-file.
pub fn embedding_env(env: &Environment) -> Vec<(String, String)> {
    let mut secret_env: Vec<(String, String)> = Vec::new();
    for key in SECRET_ENV {
        if let Some(v) = env.var(key) {
            if !v.is_empty() {
                secret_env.push((key.to_string(), v));
            }
        }
    }
    secret_env
}

fn docker_create_args(
    opts: &DockerServerOpts,
    embedding_key_file: Option<&SecretEnvFile>,
    provider: ProviderEnv<'_>,
    env: &Environment,
) -> Vec<String> {
    let data_map = loopback_mapping(opts.data_port, 8080);
    let metrics_map = loopback_mapping(opts.metrics_port, 9091);
    // Publish the admin plane so the host can mint keys. The image binds
    // it to loopback by default; we rebind it to the container's external
    // interface (see admin_addr_env) and map it out here.
    let admin_map = loopback_mapping(opts.admin_port, 9092);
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

    // Pass nonempty `BRAIN__LLM__MODEL` and `BRAIN_LOG` values via `-e`.
    let mut extra_env: Vec<String> = Vec::new();
    for key in PASSTHROUGH_ENV {
        if let Some(v) = env.var(key) {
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
        "create",
        "--name",
        &opts.container_name,
        // io_uring under Docker Desktop's VM needs the default seccomp
        // profile relaxed AND the memlock rlimit raised.
        "--security-opt",
        "seccomp=unconfined",
        "--add-host",
        "host.docker.internal:host-gateway",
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
        LOOPBACK_CONFIDENTIAL_ENV,
    ]);
    let embed_env = provider
        .embedding_base_url
        .map(|url| format!("BRAIN__EMBEDDER__BASE_URL={url}"));
    if let Some(value) = embed_env.as_deref() {
        args.extend(["-e", value]);
    }
    if provider.allow_loopback {
        args.extend(["-e", "BRAIN__EGRESS__ALLOW_LOOPBACK=true"]);
    }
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

fn loopback_mapping(published: u16, internal: u16) -> String {
    if published == 0 {
        format!("127.0.0.1::{internal}")
    } else {
        format!("127.0.0.1:{published}:{internal}")
    }
}

#[cfg(test)]
mod forwarded_env_tests {
    use super::*;

    #[test]
    fn docker_create_publishes_the_relay_and_excludes_the_llm_key() {
        let env_file = SecretEnvFile::write_many(&[(
            "BRAIN_EMBED_OPENAI_KEY".into(),
            "test-embedding-key".into(),
        )])
        .expect("write test embedding env file");
        let args = docker_create_args(
            &DockerServerOpts::default(),
            Some(&env_file),
            ProviderEnv::default(),
            &Environment::empty(),
        );
        assert!(args
            .windows(2)
            .any(|pair| pair == ["-p", "127.0.0.1::18081"]));
        for mapping in [
            "127.0.0.1:18080:8080",
            "127.0.0.1:19091:9091",
            "127.0.0.1:19092:9092",
        ] {
            assert!(args.windows(2).any(|pair| pair == ["-p", mapping]));
        }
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
    fn ephemeral_ports_and_explicit_provider_are_published_as_requested() {
        let options = DockerServerOpts {
            data_port: 0,
            metrics_port: 0,
            admin_port: 0,
            ..DockerServerOpts::default()
        };
        let args = docker_create_args(
            &options,
            None,
            ProviderEnv {
                embedding_base_url: Some("http://127.0.0.1:18765/v1"),
                allow_loopback: true,
            },
            &Environment::empty(),
        );
        for mapping in ["127.0.0.1::8080", "127.0.0.1::9091", "127.0.0.1::9092"] {
            assert!(args.windows(2).any(|pair| pair == ["-p", mapping]));
        }
        for value in [
            "BRAIN__EMBEDDER__BASE_URL=http://127.0.0.1:18765/v1",
            "BRAIN__EGRESS__ALLOW_LOOPBACK=true",
        ] {
            assert!(args.windows(2).any(|pair| pair == ["-e", value]));
        }
    }

    #[test]
    fn ownership_uses_a_full_container_id_and_preserves_named_volumes() {
        let id = "a".repeat(64);
        let container = OwnedContainer::from_create_output(&format!("{id}\n")).unwrap();
        assert_eq!(container.remove_args(), ["rm", "-fv", &id]);
        container.release();
        assert!(OwnedContainer::from_create_output("container-by-name").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn cancelled_create_removes_its_container_after_runtime_shutdown() {
        use std::os::unix::fs::PermissionsExt;
        use std::path::PathBuf;
        use std::time::{Duration, Instant};

        const FIXTURE: &str = "BRAIN_EVAL_CANCELLED_CREATE_FIXTURE";
        const TEST: &str = "client::server::docker::forwarded_env_tests::cancelled_create_removes_its_container_after_runtime_shutdown";
        if let Some(dir) = std::env::var_os(FIXTURE).map(PathBuf::from) {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async {
                let create = tokio::spawn(async {
                    OwnedContainer::create(
                        &DockerServerOpts::default(),
                        None,
                        ProviderEnv::default(),
                        &Environment::empty(),
                    )
                    .await
                });
                tokio::time::timeout(Duration::from_secs(5), async {
                    while !dir.join("started").is_file() {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                })
                .await
                .expect("fake Docker create started");
                create.abort();
                assert!(create.await.err().is_some_and(|error| error.is_cancelled()));
            });
            drop(runtime);
            std::fs::write(dir.join("release"), "").unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            while !dir.join("removed").is_file() {
                assert!(Instant::now() < deadline, "owned container was not removed");
                std::thread::sleep(Duration::from_millis(10));
            }
            return;
        }

        let dir = std::env::temp_dir().join(format!("eval-cancel-docker-{}", uuid::Uuid::now_v7()));
        std::fs::create_dir(&dir).unwrap();
        let docker = dir.join("docker");
        std::fs::write(
            &docker,
            r#"#!/bin/sh
set -eu
dir="$BRAIN_EVAL_CANCELLED_CREATE_FIXTURE"
id=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
case "$1" in
  create)
    : > "$dir/started"
    count=0
    while [ ! -f "$dir/release" ]; do
      count=$((count + 1))
      [ "$count" -lt 100 ] || exit 1
      /bin/sleep 0.05
    done
    printf '%s\n' "$id"
    ;;
  rm)
    [ "$2" = -fv ]
    [ "$3" = "$id" ]
    : > "$dir/removed"
    ;;
  *) exit 2 ;;
esac
"#,
        )
        .unwrap();
        std::fs::set_permissions(&docker, std::fs::Permissions::from_mode(0o700)).unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TEST, "--nocapture"])
            .env(FIXTURE, &dir)
            .env("PATH", &dir)
            .output()
            .unwrap();
        let removed = dir.join("removed").is_file();
        std::fs::remove_dir_all(dir).unwrap();
        assert!(
            output.status.success() && removed,
            "isolated cancellation test failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[cfg(unix)]
    #[test]
    fn docker_failure_includes_status_and_uses_stdout_if_stderr_is_empty() {
        use std::os::unix::process::ExitStatusExt;

        let mut output = std::process::Output {
            status: std::process::ExitStatus::from_raw(127 << 8),
            stdout: b"missing executable: perl\n".to_vec(),
            stderr: Vec::new(),
        };
        assert!(failure_detail(&output).ends_with("127: missing executable: perl"));
        output.stderr = b"failed to start relay\n".to_vec();
        assert!(failure_detail(&output).ends_with("127: failed to start relay"));
    }
}
