use std::env::{self, VarError};
use std::fmt;
use std::net::{IpAddr, SocketAddr};

use brain_db_sdk::wire::types::LlmCredentialPutRequest;
use brain_db_sdk::CallOptions;
use brain_db_sdk::{Auth, BrainClient, BrainError};

use super::auth::{KeyMinter, MintError, Secret};

const ENV_API_KEY: &str = "BRAIN__LLM__API_KEY";
const ENV_MODEL: &str = "BRAIN__LLM__MODEL";
const DEFAULT_MODEL: &str = "gpt-4o-mini";
const ENV_CREDENTIAL_PORT: &str = "BRAIN_EVAL_CREDENTIAL_PORT";

/// Provider dialect selected by the configured model identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProviderDialect {
    /// The OpenAI wire dialect.
    OpenAi,
    /// The Anthropic wire dialect.
    Anthropic,
}

impl ProviderDialect {
    /// Select Anthropic for Claude model identifiers and OpenAI otherwise.
    pub fn for_model(model: &str) -> Self {
        if model
            .get(..6)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("claude"))
        {
            Self::Anthropic
        } else {
            Self::OpenAi
        }
    }

    /// Return the dialect name for the credential request.
    pub fn kind(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
        }
    }

    /// Return the provider's canonical API base URL.
    pub fn base_url(self) -> &'static str {
        match self {
            Self::OpenAi => "https://api.openai.com/v1",
            Self::Anthropic => "https://api.anthropic.com/v1",
        }
    }
}

/// Failure to configure or register a namespace LLM credential.
#[derive(Debug, thiserror::Error)]
pub enum CredentialError {
    /// The provider key is unset or empty.
    #[error("{ENV_API_KEY} must be set")]
    MissingKey,
    /// The provider key cannot be used as supplied.
    #[error("{ENV_API_KEY} must be UTF-8 and at least 8 bytes with no surrounding whitespace")]
    InvalidKey,
    /// The published relay port cannot be used.
    #[error("{ENV_CREDENTIAL_PORT} must be a nonzero TCP port")]
    InvalidPort,
    /// The admin plane did not mint a namespace key.
    #[error("could not mint a namespace credential registration key: {0}")]
    Mint(#[source] MintError),
    /// The SDK could not establish the relay connection.
    #[error("could not connect to the credential relay: {0}")]
    Connect(#[source] BrainError),
    /// The SDK did not receive a successful registration response.
    #[error("namespace LLM credential registration failed: {0}")]
    Refused(#[source] BrainError),
    /// Registration succeeded and closing the connection failed.
    #[error("could not close the credential registration connection: {0}")]
    Close(#[source] BrainError),
}

/// A provider URL that can receive a key. Cleartext is limited to loopback.
pub struct ProviderEndpoint {
    url: reqwest::Url,
    loopback: bool,
}

impl ProviderEndpoint {
    pub fn parse(value: &str) -> Option<Self> {
        if value
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || c == '\\')
        {
            return None;
        }
        let (_, rest) = value.split_once("://")?;
        let authority = rest.split(['/', '?', '#']).next()?;
        // Inspect the supplied host as well as the parsed URL. The URL parser
        // normalizes alternate spellings such as 127.1 into IPv4 literals.
        let host = if let Some(bracketed) = authority.strip_prefix('[') {
            bracketed.split_once(']')?.0
        } else {
            authority.split(':').next()?
        };
        let loopback = host.eq_ignore_ascii_case("localhost")
            || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback());
        let url = reqwest::Url::parse(value).ok()?;
        if (url.scheme() != "https" && !(url.scheme() == "http" && loopback))
            || url.host_str().is_none()
            || url.port() == Some(0)
            || authority.is_empty()
            || authority.contains('@')
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return None;
        }
        Some(Self { url, loopback })
    }

    pub fn as_str(&self) -> &str {
        self.url.as_str()
    }

    pub fn is_loopback(&self) -> bool {
        self.loopback
    }
}

/// Provider settings and validated key used for namespace registration.
pub struct NamespaceLlmCredential {
    dialect: ProviderDialect,
    model: String,
    api_key: Secret,
    base_url: Option<ProviderEndpoint>,
}

impl NamespaceLlmCredential {
    /// Read the credential from the evaluator's environment.
    pub fn from_env() -> Result<Self, CredentialError> {
        let api_key = match env::var(ENV_API_KEY) {
            Ok(value) if !value.is_empty() => value,
            Ok(_) | Err(VarError::NotPresent) => return Err(CredentialError::MissingKey),
            Err(VarError::NotUnicode(_)) => return Err(CredentialError::InvalidKey),
        };
        if api_key.len() < 8 || api_key.trim() != api_key {
            return Err(CredentialError::InvalidKey);
        }
        Ok(Self::with_binding(Secret::new(api_key), None, None))
    }

    /// Bind a validated key to the selected model and optional provider URL.
    pub fn with_binding(
        api_key: Secret,
        model: Option<&str>,
        base_url: Option<ProviderEndpoint>,
    ) -> Self {
        let model = model.map(str::to_owned).unwrap_or_else(|| {
            env::var(ENV_MODEL)
                .ok()
                .filter(|value| !value.trim().is_empty())
                .unwrap_or_else(|| DEFAULT_MODEL.to_owned())
        });
        Self {
            dialect: ProviderDialect::for_model(&model),
            model,
            api_key,
            base_url,
        }
    }

    /// Whether this credential's explicit URL requires loopback egress.
    pub fn uses_loopback(&self) -> bool {
        self.base_url
            .as_ref()
            .is_some_and(ProviderEndpoint::is_loopback)
    }

    /// Build a registration request for the authenticated namespace.
    pub fn to_request(&self) -> LlmCredentialPutRequest {
        let kind = self.dialect.kind();
        LlmCredentialPutRequest {
            kind: kind.to_owned(),
            provider: kind.to_owned(),
            base_url: self
                .base_url
                .as_ref()
                .map_or_else(|| self.dialect.base_url(), ProviderEndpoint::as_str)
                .to_owned(),
            model: self.model.clone(),
            api_key: Some(self.api_key.expose_secret().to_owned()),
            act_as: None,
        }
    }
}

impl fmt::Debug for NamespaceLlmCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NamespaceLlmCredential")
            .field("dialect", &self.dialect)
            .field("model", &self.model)
            .field("api_key", &self.api_key)
            .finish()
    }
}

/// Registers a credential through the Docker harness's loopback relay.
pub struct CredentialRegistrar {
    endpoint: SocketAddr,
    credential: NamespaceLlmCredential,
}

impl CredentialRegistrar {
    /// Environment variable carrying the Docker harness relay's published port.
    pub const ENV_CREDENTIAL_PORT: &str = ENV_CREDENTIAL_PORT;

    /// Pair the relay endpoint with a validated credential.
    pub fn new(endpoint: SocketAddr, credential: NamespaceLlmCredential) -> Self {
        Self {
            endpoint,
            credential,
        }
    }

    /// The published credential relay endpoint.
    #[must_use]
    pub fn endpoint(&self) -> SocketAddr {
        self.endpoint
    }

    /// Resolve the relay on the data endpoint's host when its port is published.
    pub fn from_env(data_endpoint: SocketAddr) -> Result<Option<Self>, CredentialError> {
        let port = match env::var(Self::ENV_CREDENTIAL_PORT) {
            Ok(value) => value,
            Err(VarError::NotPresent) => return Ok(None),
            Err(VarError::NotUnicode(_)) => return Err(CredentialError::InvalidPort),
        };
        let port = port
            .parse::<u16>()
            .ok()
            .filter(|&port| port != 0)
            .ok_or(CredentialError::InvalidPort)?;
        let mut endpoint = data_endpoint;
        endpoint.set_port(port);
        Ok(Some(Self::new(
            endpoint,
            NamespaceLlmCredential::from_env()?,
        )))
    }

    /// Register the credential with a fresh key minted in the minter's namespace.
    pub async fn register(&self, minter: &KeyMinter) -> Result<(), CredentialError> {
        let token = minter
            .mint(*uuid::Uuid::new_v4().as_bytes())
            .await
            .map_err(CredentialError::Mint)?;
        let client = BrainClient::connect(self.endpoint, Auth::Token(token.into_bytes()))
            .await
            .map_err(CredentialError::Connect)?;
        let request = self.credential.to_request();
        let registration = client
            .put_llm_credential(&request, &CallOptions::default())
            .await
            .map_err(CredentialError::Refused);
        let close = client.close().await.map_err(CredentialError::Close);
        registration?;
        close
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::sync::Mutex;

    use super::*;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvRestore {
        name: &'static str,
        previous: Option<OsString>,
    }

    impl EnvRestore {
        fn save(name: &'static str) -> Self {
            Self {
                name,
                previous: env::var_os(name),
            }
        }
    }

    impl Drop for EnvRestore {
        fn drop(&mut self) {
            match &self.previous {
                Some(value) => env::set_var(self.name, value),
                None => env::remove_var(self.name),
            }
        }
    }

    #[test]
    fn derives_dialect_kind_and_base_url() {
        for (model, dialect, kind, base_url) in [
            (
                "gpt-4o-mini",
                ProviderDialect::OpenAi,
                "openai",
                "https://api.openai.com/v1",
            ),
            (
                "Claude-sonnet-4",
                ProviderDialect::Anthropic,
                "anthropic",
                "https://api.anthropic.com/v1",
            ),
            (
                "unknown-model",
                ProviderDialect::OpenAi,
                "openai",
                "https://api.openai.com/v1",
            ),
        ] {
            let actual = ProviderDialect::for_model(model);
            assert_eq!(actual, dialect);
            assert_eq!(actual.kind(), kind);
            assert_eq!(actual.base_url(), base_url);
        }
    }

    #[test]
    fn rejects_missing_empty_short_and_padded_keys_without_disclosing_them() {
        let _lock = ENV_LOCK.lock().unwrap();
        let _restore = EnvRestore::save(ENV_API_KEY);

        env::remove_var(ENV_API_KEY);
        let err = NamespaceLlmCredential::from_env().unwrap_err();
        assert!(matches!(err, CredentialError::MissingKey));
        assert!(err.to_string().contains(ENV_API_KEY));

        env::set_var(ENV_API_KEY, "");
        let err = NamespaceLlmCredential::from_env().unwrap_err();
        assert!(matches!(err, CredentialError::MissingKey));
        assert!(err.to_string().contains(ENV_API_KEY));

        for invalid in ["short", " test-provider-key ", "test-provider-key "] {
            env::set_var(ENV_API_KEY, invalid);
            let err = NamespaceLlmCredential::from_env().unwrap_err();
            assert!(matches!(err, CredentialError::InvalidKey));
            assert!(err.to_string().contains(ENV_API_KEY));
            assert!(!err.to_string().contains(invalid.trim()));
            assert!(!format!("{err:?}").contains(invalid.trim()));
        }
    }

    #[test]
    fn defaults_model_and_builds_redacted_namespace_request() {
        let _lock = ENV_LOCK.lock().unwrap();
        let _restore_key = EnvRestore::save(ENV_API_KEY);
        let _restore_model = EnvRestore::save(ENV_MODEL);
        let key = "test-provider-key";
        env::set_var(ENV_API_KEY, key);
        env::remove_var(ENV_MODEL);

        let credential = NamespaceLlmCredential::from_env().unwrap();
        assert!(!format!("{credential:?}").contains(key));
        let request = credential.to_request();
        assert_eq!(request.model, "gpt-4o-mini");
        assert_eq!(request.kind, "openai");
        assert_eq!(request.provider, "openai");
        assert_eq!(request.base_url, "https://api.openai.com/v1");
        assert!(request.api_key.as_deref() == Some(key));
        assert!(!format!("{request:?}").contains(key));
        assert!(request.act_as.is_none());

        env::set_var(ENV_MODEL, "claude-sonnet-4");
        let credential = NamespaceLlmCredential::from_env().unwrap();
        let request = credential.to_request();
        assert_eq!(request.model, "claude-sonnet-4");
        assert_eq!(request.kind, "anthropic");
        assert_eq!(request.provider, "anthropic");
        assert_eq!(request.base_url, "https://api.anthropic.com/v1");
    }

    #[test]
    fn checks_the_relay_port_before_loading_the_key() {
        let _lock = ENV_LOCK.lock().unwrap();
        let port_var = CredentialRegistrar::ENV_CREDENTIAL_PORT;
        let _restore_port = EnvRestore::save(port_var);
        let _restore_key = EnvRestore::save(ENV_API_KEY);
        let data_endpoint = "127.0.0.1:8080".parse().unwrap();
        env::remove_var(ENV_API_KEY);
        env::remove_var(port_var);
        assert!(CredentialRegistrar::from_env(data_endpoint)
            .unwrap()
            .is_none());

        for invalid in ["", "0", "65536", "invalid"] {
            env::set_var(port_var, invalid);
            assert!(matches!(
                CredentialRegistrar::from_env(data_endpoint),
                Err(CredentialError::InvalidPort)
            ));
        }

        env::set_var(port_var, "29093");
        assert!(matches!(
            CredentialRegistrar::from_env(data_endpoint),
            Err(CredentialError::MissingKey)
        ));
        env::set_var(ENV_API_KEY, "test-provider-key");
        let registrar = CredentialRegistrar::from_env(data_endpoint)
            .unwrap()
            .unwrap();
        assert_eq!(registrar.endpoint, "127.0.0.1:29093".parse().unwrap());
    }
}
