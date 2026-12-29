//! What a live `ServerHandle` exposes: endpoints, key minters and harness connections.

use std::net::SocketAddr;

use brain_db_sdk::wire::types::WireUuid;

use crate::client::admin::AdminClient;
use crate::client::auth::{KeyMinter, Secret};
use crate::client::harness::{BrainEvalHarness, HarnessError};
use crate::client::{CredentialError, CredentialRegistrar};

use super::{ServerHandle, ServiceBinding};

impl ServerHandle {
    /// The data-plane endpoint a client should connect to.
    #[must_use]
    pub fn endpoint(&self) -> SocketAddr {
        self.endpoint
    }

    /// The namespace credential relay address. External servers have no relay.
    #[must_use]
    pub fn credential_endpoint(&self) -> Option<SocketAddr> {
        self.registrar.as_ref().map(CredentialRegistrar::endpoint)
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
            self.admin_base(),
            self.admin_secret.clone(),
            self.namespace.clone(),
        )
    }

    /// Mint a service principal in this server's namespace, for a run that
    /// acts through the service delegation.
    ///
    /// # Errors
    /// The admin plane refuses or cannot be reached.
    pub async fn service_binding(&self) -> Result<ServiceBinding, crate::client::MintError> {
        let space = uuid::Uuid::new_v4();
        let token = self.key_minter().mint_service(*space.as_bytes()).await?;
        Ok(ServiceBinding::new(
            self.endpoint,
            self.namespace.clone(),
            space,
            Secret::new(token),
            Some(self.metrics),
        ))
    }

    /// The tenant namespace bound to the default key minter.
    #[must_use]
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    /// An admin client for this server's configured management endpoint.
    #[must_use]
    pub fn admin_client(&self) -> AdminClient {
        AdminClient::new(self.admin_base(), self.admin_secret.clone())
    }

    /// Connect to a fresh space in this server's default namespace.
    pub async fn connect(&self) -> Result<BrainEvalHarness, HarnessError> {
        self.connect_fresh(*uuid::Uuid::new_v4().as_bytes()).await
    }

    /// Provision a fresh scenario space with the requested identity.
    pub async fn connect_fresh(
        &self,
        space_id: WireUuid,
    ) -> Result<BrainEvalHarness, HarnessError> {
        let harness =
            BrainEvalHarness::connect_minted(&self.key_minter(), self.endpoint, space_id).await?;
        harness.create_space().await?;
        Ok(harness)
    }

    /// Configure and connect to a scenario-owned namespace on this server.
    pub async fn connect_in_namespace(
        &self,
        space_id: WireUuid,
        namespace: impl Into<String>,
    ) -> Result<BrainEvalHarness, HarnessError> {
        let minter = self.namespace_minter(namespace).await?;
        let harness = BrainEvalHarness::connect_minted(&minter, self.endpoint, space_id).await?;
        harness.create_space().await?;
        Ok(harness)
    }

    /// Build a namespace-specific minter and register that namespace when this
    /// server has a credential relay.
    pub async fn namespace_minter(
        &self,
        namespace: impl Into<String>,
    ) -> Result<KeyMinter, CredentialError> {
        let minter = self.key_minter().with_namespace(namespace);
        if let Some(registrar) = &self.registrar {
            registrar.register(&minter).await?;
        } else if let Some(registrar) =
            CredentialRegistrar::from_environment(self.endpoint, &self.env)?
        {
            registrar.register(&minter).await?;
        }
        Ok(minter)
    }
}
