//! Errors from booting, reaching and tearing down a server.

use std::time::Duration;

use crate::client::CredentialError;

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
