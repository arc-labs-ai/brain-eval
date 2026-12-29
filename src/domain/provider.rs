//! LLM providers a run may call: model ids and their dialects, provider
//! base URLs, and the endpoint configured per provider slot.

use std::fmt;
use std::str::FromStr;

use reqwest::Url;

use super::names::KeyEnv;
use super::scoring::ScoringError;
use super::url::https_or_loopback;

/// A model's role in scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Judges an answer against the gold answer.
    Judge,
    /// Synthesises an answer from the recalled memories.
    Synth,
}

/// The wire dialect a model speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    /// The OpenAI chat-completions dialect.
    OpenAi,
    /// The Anthropic messages dialect.
    Anthropic,
}

impl Dialect {
    /// The dialect name recorded in plans.
    #[must_use]
    pub const fn kind(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
        }
    }

    /// The provider's canonical API base URL.
    #[must_use]
    pub const fn base_url(self) -> &'static str {
        match self {
            Self::OpenAi => "https://api.openai.com/v1",
            Self::Anthropic => "https://api.anthropic.com/v1",
        }
    }

    /// The provider slot dedicated to this dialect.
    #[must_use]
    pub const fn provider(self) -> Provider {
        match self {
            Self::OpenAi => Provider::OpenAi,
            Self::Anthropic => Provider::Anthropic,
        }
    }
}

/// A model id accepted by the evaluator's model policy: `gpt-6-<suffix>`,
/// `gpt-6.<version>[-<suffix>]` or `claude-<suffix>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelId {
    id: String,
    dialect: Dialect,
}

impl ModelId {
    /// Validate `id` for `role` and select its dialect.
    ///
    /// # Errors
    /// Refuses an id outside the model policy.
    pub fn parse(id: &str, role: Role) -> Result<Self, ScoringError> {
        let claude = id
            .get(..7)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("claude-"));
        let dialect = if claude && valid_suffix(&id[7..]) {
            Dialect::Anthropic
        } else if valid_gpt6(id) {
            Dialect::OpenAi
        } else {
            return Err(ScoringError::Model { role });
        };
        Ok(Self {
            id: id.to_owned(),
            dialect,
        })
    }

    /// The id as given.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.id
    }

    /// The dialect the model speaks.
    #[must_use]
    pub const fn dialect(&self) -> Dialect {
        self.dialect
    }
}

fn valid_suffix(suffix: &str) -> bool {
    suffix
        .split('-')
        .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_alphanumeric()))
}

fn valid_gpt6(id: &str) -> bool {
    if let Some(suffix) = id.strip_prefix("gpt-6-") {
        return valid_suffix(suffix);
    }
    let Some(versioned) = id.strip_prefix("gpt-6.") else {
        return false;
    };
    let (version, suffix) = versioned
        .split_once('-')
        .map_or((versioned, None), |(version, suffix)| {
            (version, Some(suffix))
        });
    version
        .split('.')
        .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
        && suffix.is_none_or(valid_suffix)
}

/// A provider API base: HTTPS, or plain HTTP to `localhost` or a loopback
/// address (the provider key travels with every request), with a host, and
/// without credentials, query, fragment, port zero or an operation path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderBaseUrl(Url);

impl ProviderBaseUrl {
    /// Validate a base for `provider`.
    ///
    /// # Errors
    /// Refuses a base outside the rule above.
    pub fn parse(base: &str, provider: Provider) -> Result<Self, ScoringError> {
        let invalid = || ScoringError::BaseUrl { provider };
        let (_, rest) = base.split_once("://").ok_or_else(invalid)?;
        let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
        if authority.is_empty()
            || authority.contains('@')
            || base.contains('\\')
            || base
                .chars()
                .any(|ch| ch.is_whitespace() || ch.is_ascii_control())
        {
            return Err(invalid());
        }
        let url = Url::parse(base).map_err(|_| invalid())?;
        let path = url.path().trim_end_matches('/');
        if !matches!(url.scheme(), "http" | "https")
            || !url.has_host()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.port() == Some(0)
            || url.query().is_some()
            || url.fragment().is_some()
            || path.ends_with("/chat/completions")
            || path.ends_with("/messages")
            || !https_or_loopback(&url)
        {
            return Err(invalid());
        }
        Ok(Self(url))
    }

    /// The base URL.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

/// A configurable provider slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    /// A proxy serving both dialects; used for a model whose own dialect has
    /// no endpoint.
    Proxy,
    /// OpenAI-dialect models.
    OpenAi,
    /// Anthropic-dialect models.
    Anthropic,
}

impl Provider {
    /// The slot name used in configuration.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Proxy => "proxy",
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
        }
    }

    /// The setting holding this provider's base URL.
    #[must_use]
    pub const fn base_setting(self) -> &'static str {
        match self {
            Self::Proxy => "providers.proxy.base_url",
            Self::OpenAi => "providers.openai.base_url",
            Self::Anthropic => "providers.anthropic.base_url",
        }
    }

    /// The setting holding this provider's key variable name.
    #[must_use]
    pub const fn key_setting(self) -> &'static str {
        match self {
            Self::Proxy => "providers.proxy.key_env",
            Self::OpenAi => "providers.openai.key_env",
            Self::Anthropic => "providers.anthropic.key_env",
        }
    }
}

impl FromStr for Provider {
    type Err = ScoringError;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        [Self::Proxy, Self::OpenAi, Self::Anthropic]
            .into_iter()
            .find(|provider| provider.id() == name)
            .ok_or(ScoringError::ProviderName)
    }
}

impl fmt::Display for Provider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// Where a provider is called and which variable holds its key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoint {
    base: ProviderBaseUrl,
    key: KeyEnv,
}

impl Endpoint {
    /// An endpoint at `base` authorised by the key in `key`.
    #[must_use]
    pub const fn new(base: ProviderBaseUrl, key: KeyEnv) -> Self {
        Self { base, key }
    }

    /// The API base.
    #[must_use]
    pub const fn base(&self) -> &ProviderBaseUrl {
        &self.base
    }

    /// Variable holding the API key.
    #[must_use]
    pub const fn key(&self) -> &KeyEnv {
        &self.key
    }
}

/// The configured provider endpoints, at most one per slot.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ProviderSet {
    proxy: Option<Endpoint>,
    openai: Option<Endpoint>,
    anthropic: Option<Endpoint>,
}

impl ProviderSet {
    /// Add `endpoint` as `provider`.
    ///
    /// # Errors
    /// Refuses a slot that is already configured.
    pub fn with(mut self, provider: Provider, endpoint: Endpoint) -> Result<Self, ScoringError> {
        let slot = match provider {
            Provider::Proxy => &mut self.proxy,
            Provider::OpenAi => &mut self.openai,
            Provider::Anthropic => &mut self.anthropic,
        };
        if slot.is_some() {
            return Err(ScoringError::DuplicateProvider { provider });
        }
        *slot = Some(endpoint);
        Ok(self)
    }

    /// The endpoint configured for `provider`.
    #[must_use]
    pub const fn get(&self, provider: Provider) -> Option<&Endpoint> {
        match provider {
            Provider::Proxy => self.proxy.as_ref(),
            Provider::OpenAi => self.openai.as_ref(),
            Provider::Anthropic => self.anthropic.as_ref(),
        }
    }

    /// The endpoint a model calls: its dialect's slot, else the proxy.
    #[must_use]
    pub fn for_model(&self, model: &ModelId) -> Option<&Endpoint> {
        self.get(model.dialect().provider()).or(self.proxy.as_ref())
    }
}

#[cfg(test)]
mod tests;
