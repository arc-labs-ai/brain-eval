//! Removing an owned container and turning a probe result into an exit code.

use std::fmt::Display;
use std::process::ExitCode;

use super::docker::run_docker;
use super::{ServerError, ServerHandle};

impl ServerHandle {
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
