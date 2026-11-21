//! Whether the container came up, and what it said if it did not.

use std::time::Duration;

use tokio::time::{sleep, Instant};

use super::docker::{container_log_tail, run_docker};
use super::{ServerError, ServerHandle};

impl ServerHandle {
    /// Poll the container's docker healthcheck until `healthy`.
    ///
    /// Returns as soon as the container has *exited*, rather than polling a
    /// corpse until the deadline. A container that dies on a config error is
    /// dead in a second or two; waiting the full timeout for it turned one
    /// bad env var into `timeout * number_of_live_tests` of CI with nothing
    /// to show for it.
    pub(super) async fn wait_healthy(
        &self,
        name: &str,
        timeout: Duration,
    ) -> Result<(), ServerError> {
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
