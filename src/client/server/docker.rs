//! Every `docker` subprocess invocation the handle makes.

use tokio::process::Command;

use super::ServerError;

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
pub(super) async fn container_log_tail(name: &str) -> String {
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

pub(super) async fn run_docker(args: &[&str]) -> Result<String, ServerError> {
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
