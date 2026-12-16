//! Authenticate direct and delegated data-plane connections.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use brain_db_sdk::wire::types::{
    permissions, ErrorCodeWire, ExtractionMode, GetCapabilitiesRequest, SchemaGetRequest,
    SpaceCreateRequest, WireUuid,
};
use brain_db_sdk::CallOptions;
use brain_db_sdk::{Auth, BrainClient, BrainError, ClientConfig};

use crate::client::auth::{KeyMinter, Secret};
use crate::client::CredentialRegistrar;

use super::{
    BrainEvalHarness, ConversationIdentity, HarnessError, HarnessIdentity, HarnessOptions,
};

/// Generous per-request deadline. The eval write path triggers full
/// server-side extraction (pattern + LLM) on a CPU-only dev box, where a
/// single ENCODE can far exceed the SDK's 30s default. A short deadline fails
/// the whole session on one slow turn (the dreaded INGEST-FAIL); this gives
/// ingest headroom so latency, not a timeout, is what we measure.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);
const PREFLIGHT_TIMEOUT: Duration = Duration::from_secs(10);

/// Operator-supplied service binding that passed identity and delegation preflight.
#[derive(Clone)]
pub struct CheckedService {
    addr: SocketAddr,
    namespace: String,
    space_id: WireUuid,
    token: Arc<Secret>,
    options: HarnessOptions,
}

impl CheckedService {
    /// Authenticate and probe delegation to the planned namespace before benchmark work.
    pub async fn connect(
        addr: SocketAddr,
        namespace: String,
        space_id: WireUuid,
        token: Secret,
        require_namespace_schema: bool,
    ) -> Result<Self, HarnessError> {
        let service = Self {
            addr,
            namespace,
            space_id,
            token: Arc::new(token),
            options: HarnessOptions::new(true, true),
        };
        tokio::time::timeout(
            PREFLIGHT_TIMEOUT,
            service.preflight(require_namespace_schema),
        )
        .await??;
        Ok(service)
    }

    /// Apply the resolved observation settings for conversation connections.
    #[must_use]
    pub fn with_harness_options(mut self, options: HarnessOptions) -> Self {
        self.options = options;
        self
    }

    /// The exact namespace used for both principal verification and delegation.
    #[must_use]
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    /// Check that a product bearer names the same namespace as this worker binding.
    pub async fn verify_namespace_key(&self, token: &Secret) -> Result<(), HarnessError> {
        let client = tokio::time::timeout(
            PREFLIGHT_TIMEOUT,
            connect_data_plane(self.addr, token.expose_secret().as_bytes().to_vec()),
        )
        .await?
        .map_err(HarnessError::ServiceConnection)?;
        let matches = client.connection().namespace == self.namespace;
        client
            .close()
            .await
            .map_err(HarnessError::ServiceConnection)?;
        if !matches {
            return Err(HarnessError::ProductNamespaceMismatch);
        }
        Ok(())
    }

    /// Open a worker connection and bind its requests to a conversation selector.
    pub async fn connect_conversation(
        &self,
        selector: String,
    ) -> Result<BrainEvalHarness, HarnessError> {
        let identity = ConversationIdentity::new(&self.namespace, selector)?;
        let client = tokio::time::timeout(PREFLIGHT_TIMEOUT, self.connect_principal()).await??;
        Ok(BrainEvalHarness {
            client,
            identity: HarnessIdentity::Delegated(identity, self.options),
        })
    }

    async fn preflight(&self, require_namespace_schema: bool) -> Result<(), HarnessError> {
        let client = self.connect_principal().await?;
        let probe_selector = format!("eval-preflight:{}", uuid::Uuid::new_v4(),);
        let probe = ConversationIdentity::new(&self.namespace, probe_selector)?;
        client
            .capabilities(
                &GetCapabilitiesRequest {
                    act_as: Some(probe.act_as(permissions::ENCODE | permissions::RECALL)),
                },
                &CallOptions::default(),
            )
            .await
            .map_err(HarnessError::DelegationProbe)?;
        if require_namespace_schema {
            client
                .get_schema(
                    &SchemaGetRequest {
                        namespace: self.namespace.clone(),
                        version: 0,
                        act_as: Some(probe.act_as(permissions::RECALL)),
                    },
                    &CallOptions::default(),
                )
                .await
                .map_err(map_required_schema_error)?;
        }
        client
            .close()
            .await
            .map_err(HarnessError::ServiceConnection)
    }

    async fn connect_principal(&self) -> Result<BrainClient, HarnessError> {
        let token = self.token.expose_secret().as_bytes().to_vec();
        let client = connect_data_plane(self.addr, token)
            .await
            .map_err(HarnessError::ServiceConnection)?;
        let principal = client.connection();
        if principal.namespace != self.namespace || principal.space_id != self.space_id {
            return Err(HarnessError::ServiceIdentityMismatch);
        }
        let permissions = principal.permissions;
        if !permissions.can_act_as
            || !permissions.can_encode
            || !permissions.can_recall
            || permissions.can_admin
        {
            return Err(HarnessError::ServicePermissions);
        }
        Ok(client)
    }
}

fn map_required_schema_error(error: BrainError) -> HarnessError {
    match error {
        BrainError::Server {
            code: ErrorCodeWire::MemoryNotFound,
            ..
        } => HarnessError::MissingSchema(error),
        _ => HarnessError::RequiredSchema(error),
    }
}

async fn connect_data_plane(addr: SocketAddr, token: Vec<u8>) -> Result<BrainClient, BrainError> {
    let mut config = ClientConfig::new(Auth::Token(token));
    config.request_timeout = Some(REQUEST_TIMEOUT);
    BrainClient::connect_with(addr, config).await
}

impl BrainEvalHarness {
    /// Provision the effective space. Repeating the operation preserves its existing contents.
    pub async fn create_space(&self) -> Result<bool, HarnessError> {
        let request = SpaceCreateRequest {
            metadata: None,
            extraction: ExtractionMode::Enabled,
            act_as: self.act_as(permissions::ENCODE),
        };
        let response = self
            .client
            .create_space(&request, &CallOptions::default())
            .await
            .map_err(HarnessError::SpaceCreate)?;
        Ok(response.value.created)
    }

    /// Open a fresh connection with a fresh space id, minting its data-plane
    /// key against an external server's admin plane (resolved from the
    /// environment — see [`KeyMinter::from_external_env`]). Drives the
    /// HELLO → WELCOME → AUTH → AUTH_OK handshake before returning.
    pub async fn connect(addr: SocketAddr) -> Result<Self, HarnessError> {
        let space_id = *uuid::Uuid::new_v4().as_bytes();
        Self::connect_with_space(addr, space_id).await
    }

    /// [`connect_with_space`](Self::connect_with_space), but minting the key
    /// into `namespace` instead of the environment's default.
    ///
    /// For scenarios that operate on a namespace they mint themselves —
    /// SCHEMA_UPLOAD is additive and persistent, so each run needs a fresh
    /// one. Brain authorizes a namespace-scoped write against the namespace
    /// the *key* is bound to, so connecting with the default `eval` key and
    /// then writing to `e2_<hex>` is a `PermissionDenied`, not a valid
    /// setup. The space id is taken as an argument because the namespace
    /// name is usually derived from it.
    pub async fn connect_in_namespace(
        addr: SocketAddr,
        space_id: WireUuid,
        namespace: impl Into<String>,
    ) -> Result<Self, HarnessError> {
        let registrar = CredentialRegistrar::from_env(addr)?;
        let minter = KeyMinter::from_external_env(addr).with_namespace(namespace);
        if let Some(registrar) = registrar {
            registrar.register(&minter).await?;
        }
        Self::connect_minted(&minter, addr, space_id).await
    }

    /// Connect with an explicit space id against an external server, minting
    /// its key from the environment. For a server the eval owns, prefer
    /// [`connect_minted`](Self::connect_minted) with the handle's
    /// [`KeyMinter`].
    pub async fn connect_with_space(
        addr: SocketAddr,
        space_id: WireUuid,
    ) -> Result<Self, HarnessError> {
        let minter = KeyMinter::from_external_env(addr);
        Self::connect_minted(&minter, addr, space_id).await
    }

    /// Mint a data-plane key for `space_id` through `minter`, then connect
    /// with it. The space id is what the key is minted *for* — it rides the
    /// token, not the client config (Brain assigns identity from auth).
    pub async fn connect_minted(
        minter: &KeyMinter,
        addr: SocketAddr,
        space_id: WireUuid,
    ) -> Result<Self, HarnessError> {
        let token = minter.mint(space_id).await?;
        Self::connect_with_token(addr, space_id, token).await
    }

    /// Connect with an already-minted token. The credential is the
    /// connection's whole identity; `space_id` is retained only so callers
    /// can correlate the harness with the space its key was minted for.
    pub async fn connect_with_token(
        addr: SocketAddr,
        space_id: WireUuid,
        token: String,
    ) -> Result<Self, HarnessError> {
        let client = connect_data_plane(addr, token.into_bytes()).await?;
        Ok(Self {
            client,
            identity: HarnessIdentity::Direct(space_id),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use brain_db_sdk::wire::types::{ErrorCategoryWire, ErrorResponse};

    use crate::client::CredentialError;

    use super::*;

    #[test]
    fn required_schema_errors_follow_sdk_wire_codes() {
        let server_error = |code, category| {
            BrainError::from_server(ErrorResponse {
                code,
                category,
                message: String::new(),
                details: None,
                retry_after_ms: None,
            })
        };

        assert!(matches!(
            map_required_schema_error(server_error(
                ErrorCodeWire::MemoryNotFound,
                ErrorCategoryWire::NotFound,
            )),
            HarnessError::MissingSchema(_)
        ));
        assert!(matches!(
            map_required_schema_error(server_error(
                ErrorCodeWire::PermissionDenied,
                ErrorCategoryWire::Authorization,
            )),
            HarnessError::RequiredSchema(_)
        ));
    }

    #[test]
    fn connect_in_namespace_reports_missing_credential_key() {
        const CHILD: &str = "BRAIN_EVAL_HARNESS_MISSING_KEY_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "client::harness::connect::tests::connect_in_namespace_reports_missing_credential_key",
                ])
                .env(CHILD, "1")
                .env(CredentialRegistrar::ENV_CREDENTIAL_PORT, "1")
                .env_remove("BRAIN__LLM__API_KEY")
                .status()
                .unwrap();
            assert!(
                status.success(),
                "isolated credential test failed: {status}"
            );
            return;
        }

        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let result = runtime.block_on(BrainEvalHarness::connect_in_namespace(
            "127.0.0.1:1".parse().unwrap(),
            *uuid::Uuid::new_v4().as_bytes(),
            "test_namespace",
        ));
        let Err(error @ HarnessError::Credential(CredentialError::MissingKey)) = result else {
            panic!("expected the missing namespace credential key error");
        };
        assert!(error.to_string().contains("BRAIN__LLM__API_KEY"));
    }
}
