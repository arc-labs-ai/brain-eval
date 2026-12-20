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

use crate::client::auth::Secret;
use crate::client::{CredentialRegistrar, Environment};

mod access;
mod boot;
mod byok;
mod docker;
mod error;
mod health;
mod opts;
mod secrets;
mod service;
mod teardown;
#[cfg(test)]
mod teardown_tests;

use docker::OwnedContainer;

pub use docker::remove_volume;
pub use error::ServerError;
pub use opts::{DockerProviderBinding, DockerProviderBindingError, DockerServerOpts};
pub use service::ServiceBinding;
pub use teardown::finish_probe;

/// A live `brain-server` endpoint plus ownership of whatever backs it.
pub struct ServerHandle {
    endpoint: SocketAddr,
    registrar: Option<CredentialRegistrar>,
    /// Where this server publishes `/metrics` and `/healthz`. Stored so a
    /// caller can run the write-drain barrier against the same server it
    /// just wrote to, without re-deriving the port from the environment.
    metrics: SocketAddr,
    container: Option<OwnedContainer>,
    admin_port: u16,
    /// Bearer secret for the admin plane.
    admin_secret: Secret,
    /// Tenant namespace minted keys bind to.
    namespace: String,
    /// Where an external server's credential relay and provider key come from.
    env: Environment,
}

impl ServerHandle {
    fn admin_base(&self) -> String {
        format!(
            "http://{}",
            SocketAddr::new(self.endpoint.ip(), self.admin_port)
        )
    }

    async fn remove_container(&mut self) -> Result<(), ServerError> {
        self.container
            .as_ref()
            .ok_or(ServerError::NoOwnedContainer)?
            .remove()
            .await?;
        if let Some(container) = self.container.take() {
            container.release();
        }
        Ok(())
    }
}
