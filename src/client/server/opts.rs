//! Docker-backed server configuration and model discovery paths.

use std::env::{self, VarError};
use std::time::Duration;

use crate::client::llm_credential::ProviderEndpoint;
use crate::client::{NamespaceLlmCredential, Secret};

/// A Docker provider binding is invalid or missing a credential.
#[derive(Debug, thiserror::Error)]
pub enum DockerProviderBindingError {
    /// The selected key binding is not an environment variable name.
    #[error("{option} requires an environment variable name")]
    InvalidEnvironmentName {
        /// The argument selecting the key's environment variable.
        option: &'static str,
    },
    /// The selected environment variable is missing or empty.
    #[error("{name} must be set")]
    MissingKey {
        /// The validated environment variable name.
        name: String,
    },
    /// The selected environment variable does not contain a usable key.
    #[error("{name} must be UTF-8 with at least {minimum} bytes and no whitespace or control characters")]
    InvalidKey {
        /// The validated environment variable name.
        name: String,
        /// The minimum key length in bytes.
        minimum: usize,
    },
    /// A provider base URL does not meet the transport or validation rules.
    #[error("{option} requires an absolute HTTPS URL or an HTTP URL on literal loopback, without credentials, a query, or a fragment")]
    InvalidProviderUrl {
        /// The argument supplying the invalid URL.
        option: &'static str,
    },
    /// A model override cannot be sent to the provider.
    #[error(
        "--llm-model requires a nonempty name without surrounding whitespace or control characters"
    )]
    InvalidModel,
}

/// The provider credentials needed by an isolated Docker server.
pub struct DockerProviderBinding {
    embedding_key: Secret,
    embedding_url: Option<ProviderEndpoint>,
    credential: NamespaceLlmCredential,
}

impl DockerProviderBinding {
    /// Resolve the named environment variables and validate the provider URLs.
    pub fn from_env(
        embedding_key_env: &str,
        llm_key_env: &str,
        model: Option<&str>,
        embedding_url: Option<&str>,
        llm_url: Option<&str>,
    ) -> Result<Self, DockerProviderBindingError> {
        if model.is_some_and(|value| {
            value.is_empty() || value.trim() != value || value.chars().any(char::is_control)
        }) {
            return Err(DockerProviderBindingError::InvalidModel);
        }
        let embedding_url = provider_url(embedding_url, "--embedding-base-url")?;
        let llm_url = provider_url(llm_url, "--llm-base-url")?;
        let embedding_key = bound_key(embedding_key_env, "--embed-key-env", 1)?;
        let llm_key = bound_key(llm_key_env, "--llm-key-env", 8)?;
        Ok(Self {
            embedding_key,
            embedding_url,
            credential: NamespaceLlmCredential::with_binding(llm_key, model, llm_url),
        })
    }

    /// The credential forwarded to the container's embedding provider.
    #[must_use]
    pub fn embedding_key(&self) -> &Secret {
        &self.embedding_key
    }

    /// The explicit embedding base URL, when supplied.
    #[must_use]
    pub fn embedding_url(&self) -> Option<&str> {
        self.embedding_url.as_ref().map(ProviderEndpoint::as_str)
    }

    /// Whether an explicit provider base URL needs container loopback.
    #[must_use]
    pub fn allows_loopback(&self) -> bool {
        self.embedding_url
            .as_ref()
            .is_some_and(ProviderEndpoint::is_loopback)
            || self.credential.uses_loopback()
    }

    /// Take the credential registered with the namespace after boot.
    #[must_use]
    pub fn into_credential(self) -> NamespaceLlmCredential {
        self.credential
    }
}

fn provider_url(
    value: Option<&str>,
    option: &'static str,
) -> Result<Option<ProviderEndpoint>, DockerProviderBindingError> {
    value
        .map(|value| {
            ProviderEndpoint::parse(value)
                .ok_or(DockerProviderBindingError::InvalidProviderUrl { option })
        })
        .transpose()
}

fn bound_key(
    name: &str,
    option: &'static str,
    minimum: usize,
) -> Result<Secret, DockerProviderBindingError> {
    let mut bytes = name.bytes();
    if !bytes
        .next()
        .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
        || !bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    {
        return Err(DockerProviderBindingError::InvalidEnvironmentName { option });
    }

    let invalid_key = || DockerProviderBindingError::InvalidKey {
        name: name.to_owned(),
        minimum,
    };
    let value = match env::var(name) {
        Ok(value) if !value.is_empty() => value,
        Ok(_) | Err(VarError::NotPresent) => {
            return Err(DockerProviderBindingError::MissingKey {
                name: name.to_owned(),
            });
        }
        Err(VarError::NotUnicode(_)) => return Err(invalid_key()),
    };
    if value.len() < minimum || value.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(invalid_key());
    }
    Ok(Secret::new(value))
}

/// Knobs for [`super::ServerHandle::start_docker`]. `Default` mirrors
/// `just serve-local`: `brain:latest`, the embedding endpoint, and reranking
/// disabled. The container requires `BRAIN_EMBED_OPENAI_KEY`.
#[derive(Debug, Clone)]
pub struct DockerServerOpts {
    /// Image tag to run (`brain:<tag>`).
    pub image_tag: String,
    /// Container name. Made unique by the caller when running in parallel.
    pub container_name: String,
    /// Host port mapped to the container's data plane (`8080`).
    pub data_port: u16,
    /// Host port mapped to the container's metrics/health plane (`9091`).
    pub metrics_port: u16,
    /// Host port mapped to the container's admin plane (`9092`). The eval
    /// mints data-plane keys through this port. Kept distinct from
    /// `data_port` / `metrics_port`.
    pub admin_port: u16,
    /// Enable the cross-encoder reranker.
    ///
    /// Off by default, and deliberately so: Brain treats an
    /// enabled-but-unloadable capability as a hard shard-spawn failure, and
    /// reranking every read is several times slower. Most live gates neither
    /// measure rerank nor want to pay for it — `soak_live`'s recall floor is
    /// calibrated without it, and turning it on globally dropped that gate to
    /// recall@1 0.200.
    ///
    /// `regression_live` opts in, because its committed baseline was blessed
    /// with the cross-encoder on; comparing a rerank-off run against it is
    /// apples to oranges and fails permanently.
    pub rerank: bool,
    /// Named Docker volume mounted read-only at `/xdg/brain/models`.
    /// Eval CI populates it with GLiNER and reranker weights by default.
    /// Brain discovers GLiNER here when the classifier model path is unset
    /// or empty. Enabling [`Self::rerank`] requires weights in the mounted
    /// `bge-reranker-base` directory.
    pub models_volume: String,
    /// Per-shard arena size (env `BRAIN__SHARD__ARENA_CAPACITY_BYTES`).
    pub arena_capacity: String,
    /// Named docker volume to mount at the server's data dir
    /// (`/var/lib/brain/data`). `None` = ephemeral (data dies with the
    /// container). `Some(name)` persists across container restarts —
    /// required for restart-recovery scenarios. Remove it with
    /// [`super::remove_volume`].
    pub data_volume: Option<String>,
    /// How long to wait for the container's healthcheck to go `healthy`.
    pub health_timeout: Duration,
}

impl Default for DockerServerOpts {
    fn default() -> Self {
        Self {
            image_tag: "latest".to_string(),
            container_name: "brain-eval-server".to_string(),
            data_port: 18080,
            metrics_port: 19091,
            admin_port: 19092,
            rerank: false,
            models_volume: "brain-models".to_string(),
            arena_capacity: "256MiB".to_string(),
            data_volume: None,
            health_timeout: Duration::from_secs(120),
        }
    }
}

/// Container path for the model volume. It matches Brain's XDG lookup
/// directory when the classifier model path is unset or empty.
pub const MODELS_MOUNT: &str = "/xdg/brain/models";
/// Sets the XDG data home so classifier discovery uses [`MODELS_MOUNT`]
/// when the classifier model path is unset or empty.
pub const XDG_ENV: &str = "XDG_DATA_HOME=/xdg";
/// Points the cross-encoder at the reranker in the same mounted volume.
pub const RERANK_DIR_ENV: &str = "BRAIN_RERANK_MODEL_DIR=/xdg/brain/models/bge-reranker-base";

#[cfg(test)]
mod provider_binding_tests {
    use super::*;

    #[test]
    fn provider_urls_require_secure_transport_and_exclude_credentials() {
        for (url, loopback) in [
            ("http://localhost:11434/v1", true),
            ("http://127.0.0.1:18765/v1", true),
            ("https://[::1]/v1", true),
            ("https://provider.example/v1", false),
        ] {
            let binding = provider_url(Some(url), "--llm-base-url").unwrap().unwrap();
            assert_eq!(binding.is_loopback(), loopback);
            assert_eq!(binding.as_str(), url);
        }
        for invalid in [
            "http://provider.example/v1",
            "http://127.1/v1",
            "http://localhost:0/v1",
            "https:///provider.example/v1",
            "https://secret@provider.example/v1",
            "https://@provider.example/v1",
            "https://provider.example/v1?key=secret",
            "https://provider.example/v1#secret",
            "file:///private",
        ] {
            let error = provider_url(Some(invalid), "--llm-base-url").err().unwrap();
            assert!(error.to_string().contains("--llm-base-url"));
            assert!(!error.to_string().contains(invalid));
        }
    }

    #[test]
    fn invalid_environment_names_report_only_the_option() {
        let error = bound_key("raw-value", "--embed-key-env", 1).unwrap_err();
        assert_eq!(
            error.to_string(),
            "--embed-key-env requires an environment variable name"
        );
        let missing = format!("BRAIN_EVAL_TEST_MISSING_{}", uuid::Uuid::now_v7().simple());
        assert_eq!(
            bound_key(&missing, "--llm-key-env", 8)
                .unwrap_err()
                .to_string(),
            format!("{missing} must be set")
        );
    }

    #[test]
    fn binds_the_named_keys_to_distinct_provider_requests() {
        const CHILD: &str = "BRAIN_EVAL_TEST_DOCKER_BINDING_CHILD";
        const EMBED_ENV: &str = "BRAIN_EVAL_TEST_DOCKER_EMBED_KEY";
        const LLM_ENV: &str = "BRAIN_EVAL_TEST_DOCKER_LLM_KEY";
        const BAD_ENV: &str = "BRAIN_EVAL_TEST_DOCKER_BAD_KEY";
        const EMBED_KEY: &str = "synthetic-embedding-key";
        const LLM_KEY: &str = "synthetic-llm-key";
        const BAD_KEY: &str = "synthetic key with spaces";
        if env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "client::server::opts::provider_binding_tests::binds_the_named_keys_to_distinct_provider_requests",
                ])
                .env(CHILD, "1")
                .env(EMBED_ENV, EMBED_KEY)
                .env(LLM_ENV, LLM_KEY)
                .env(BAD_ENV, BAD_KEY)
                .output()
                .unwrap();
            assert!(
                output.status.success()
                    && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "isolated provider binding test failed"
            );
            return;
        }

        let invalid = bound_key(BAD_ENV, "--llm-key-env", 8).unwrap_err();
        assert!(matches!(
            invalid,
            DockerProviderBindingError::InvalidKey { .. }
        ));
        assert!(invalid.to_string().contains(BAD_ENV));
        assert!(!format!("{invalid:?}").contains(BAD_KEY));

        let binding = DockerProviderBinding::from_env(
            EMBED_ENV,
            LLM_ENV,
            Some("claude-test"),
            Some("http://127.0.0.1:18765/v1"),
            Some("https://provider.example/v1"),
        )
        .unwrap();
        assert!(binding.allows_loopback());
        assert_eq!(binding.embedding_url(), Some("http://127.0.0.1:18765/v1"));
        assert!(binding.embedding_key().expose_secret() == EMBED_KEY);
        let request = binding.into_credential().to_request();
        assert!(request.api_key.as_deref() == Some(LLM_KEY));
        assert_eq!(request.model, "claude-test");
        assert_eq!(request.provider, "anthropic");
        assert_eq!(request.base_url, "https://provider.example/v1");
        assert!(!format!("{request:?}").contains(LLM_KEY));
    }
}

#[cfg(test)]
mod model_discovery_tests {
    use super::{MODELS_MOUNT, XDG_ENV};

    /// Checks that the eval volume mount matches Brain's XDG lookup directory
    /// when the classifier model path is unset or empty.
    #[test]
    fn the_mount_point_is_where_brain_looks_for_models() {
        let xdg = XDG_ENV
            .strip_prefix("XDG_DATA_HOME=")
            .expect("XDG_ENV sets XDG_DATA_HOME");
        assert_eq!(
            MODELS_MOUNT,
            format!("{xdg}/brain/models"),
            "models must mount at $XDG_DATA_HOME/brain/models or discovery misses them"
        );
    }
}
