//! Opening a connection: minting a data-plane key for a space, then driving
//! the handshake with it.

use std::net::SocketAddr;
use std::time::Duration;

use brain_db_sdk::wire::types::WireUuid;
use brain_db_sdk::{Auth, BrainClient, ClientConfig};

use crate::client::auth::KeyMinter;
use crate::client::CredentialRegistrar;

use super::{BrainEvalHarness, HarnessError};

/// Generous per-request deadline. The eval write path triggers full
/// server-side extraction (pattern + LLM) on a CPU-only dev box, where a
/// single ENCODE can far exceed the SDK's 30s default. A short deadline fails
/// the whole session on one slow turn (the dreaded INGEST-FAIL); this gives
/// ingest headroom so latency, not a timeout, is what we measure.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);

impl BrainEvalHarness {
    /// Open a fresh connection with a fresh space id, minting its data-plane
    /// key against an external server's admin plane (resolved from the
    /// environment — see [`KeyMinter::from_external_env`]). Drives the
    /// HELLO → WELCOME → AUTH → AUTH_OK handshake before returning.
    pub async fn connect(addr: SocketAddr) -> Result<Self, HarnessError> {
        let space_id = brain_db_sdk::new_id();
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
        let mut config = ClientConfig::new(Auth::Token(token.into_bytes()));
        config.request_timeout = Some(REQUEST_TIMEOUT);
        let client = BrainClient::connect_with(addr, config).await?;
        Ok(Self { client, space_id })
    }
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use crate::client::CredentialError;

    use super::*;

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
            brain_db_sdk::new_id(),
            "test_namespace",
        ));
        let Err(error @ HarnessError::Credential(CredentialError::MissingKey)) = result else {
            panic!("expected the missing namespace credential key error");
        };
        assert!(error.to_string().contains("BRAIN__LLM__API_KEY"));
    }
}
