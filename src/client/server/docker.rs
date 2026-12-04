//! Every `docker` subprocess invocation the handle makes.

use tokio::process::Command;

use super::byok::{LOOPBACK_CONFIDENTIAL_ENV, RELAY_PORT};
use super::opts::{MODELS_MOUNT, RERANK_DIR_ENV, XDG_ENV};
use super::secrets::SecretEnvFile;
use super::{DockerServerOpts, ServerError, EVAL_ADMIN_SECRET};

/// Remove a named docker volume (best-effort). Use after the last
/// container on it is gone to clean up a restart-recovery scenario.
pub async fn remove_volume(volume: &str) {
    let _ = run_docker(&["volume", "rm", "-f", volume]).await;
}

/// Run a `docker` subcommand, returning stdout on success.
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

pub async fn run_docker(args: &[&str]) -> Result<String, ServerError> {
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

const SECRET_ENV: [&str; 1] = ["BRAIN_EMBED_OPENAI_KEY"];
const PASSTHROUGH_ENV: [&str; 2] = ["BRAIN__LLM__MODEL", "BRAIN_LOG"];

pub fn embedding_env() -> Vec<(String, String)> {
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

pub fn docker_run_args(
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

#[cfg(test)]
mod forwarded_env_tests {
    use super::*;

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
}
