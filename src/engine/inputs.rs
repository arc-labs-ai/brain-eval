//! What a run needs before it connects: the engine's settings, the scoring
//! providers with their keys bound, and the target with its credentials;
//! and the checked service delegation it then connects through.

use super::sizing::execution_policies;
use super::target::TargetSource;
use super::{PoolLimits, RunSettings};
use crate::client::harness::{CheckedService, HarnessOptions};
use crate::client::Secret;
use crate::config::{ConfigError, RunConfig};
use crate::domain::{Endpoint, KeyEnv, ModelId, ScoringMode, Trace};
use crate::llm::{ProviderBaseUrl, ProviderBinding, ValidatedModel};
use crate::report::CompetitorBaselines;

/// A run's settings, scoring providers and target, resolved from its
/// configuration without contacting a server.
pub struct RunInputs {
    settings: RunSettings,
    judge: Option<ProviderBinding>,
    synth: Option<ProviderBinding>,
    target: TargetSource,
    metrics_url: Option<reqwest::Url>,
    competitors: CompetitorBaselines,
}

impl RunInputs {
    /// Resolve `config` for the engine.
    ///
    /// # Errors
    /// Refuses a provider binding the model client refuses, a credential
    /// variable a role or the target needs that is unbound, and a setting
    /// the engine cannot hold.
    pub fn from_config(config: &RunConfig) -> Result<Self, ConfigError> {
        let (judge, synth) = match config.scoring() {
            ScoringMode::Full(scorers) => (
                binding(
                    config,
                    "scoring.judge",
                    scorers.models().judge(),
                    scorers.judge(),
                )?,
                binding(
                    config,
                    "scoring.synth",
                    scorers.models().synth(),
                    scorers.synth(),
                )?,
            ),
            ScoringMode::RetrievalOnly(_) | ScoringMode::ListOnly(_) => (None, None),
        };
        Ok(Self {
            settings: RunSettings::from_config(config)?,
            judge,
            synth,
            target: TargetSource::from_config(config)?,
            metrics_url: config.connection().metrics_url().cloned(),
            competitors: config.competitors(),
        })
    }

    /// The engine's settings.
    #[must_use]
    pub const fn settings(&self) -> &RunSettings {
        &self.settings
    }

    /// The judge's provider; `None` judges heuristically.
    #[must_use]
    pub const fn judge(&self) -> Option<&ProviderBinding> {
        self.judge.as_ref()
    }

    /// The synthesiser's provider; `None` synthesises heuristically.
    #[must_use]
    pub const fn synth(&self) -> Option<&ProviderBinding> {
        self.synth.as_ref()
    }

    /// Where the run's conversations live, with its credentials bound.
    #[must_use]
    pub const fn target(&self) -> &TargetSource {
        &self.target
    }

    /// The Brain metrics endpoint the write path is observed through.
    #[must_use]
    pub const fn metrics_url(&self) -> Option<&reqwest::Url> {
        self.metrics_url.as_ref()
    }

    /// The competitor table the report compares against.
    #[must_use]
    pub const fn competitors(&self) -> CompetitorBaselines {
        self.competitors
    }
}

/// Connect `config`'s service delegation, check it can act in the run's
/// namespace, and size the run's admission pools.
///
/// # Errors
/// An unbound data token variable, a failed preflight or unreadable bounds
/// required for sizing.
pub async fn checked_service(config: &RunConfig) -> Result<(CheckedService, PoolLimits), String> {
    let connection = config.connection();
    let token = config
        .secret(connection.data_token_env())
        .ok_or("brain.data_token_env references an unbound credential variable")?;
    let service = CheckedService::connect(
        connection.endpoint(),
        connection.namespace().as_str().to_owned(),
        *connection.service_space().as_bytes(),
        token.clone(),
        connection.require_schema(),
    )
    .await
    .map_err(|error| format!("Brain service preflight failed: {error}"))?;
    let (ingest, pools) = execution_policies(config)
        .await
        .map_err(|error| error.to_string())?;
    let trace = config.trace();
    let options = HarnessOptions::new(trace.contains(Trace::Write), trace.contains(Trace::Stages))
        .with_ingest_policy(ingest);
    Ok((service.with_harness_options(options), pools))
}

/// The bound secret of `name`; the builder bound every secret a role uses.
fn secret<'c>(
    config: &'c RunConfig,
    setting: &str,
    name: &KeyEnv,
) -> Result<&'c Secret, ConfigError> {
    config
        .secret(name)
        .ok_or_else(|| ConfigError::new(setting, "references an unbound credential variable"))
}

/// The provider binding of one scoring role; `None` when it has no
/// endpoint.
fn binding(
    config: &RunConfig,
    setting: &str,
    model: &ModelId,
    endpoint: Option<&Endpoint>,
) -> Result<Option<ProviderBinding>, ConfigError> {
    let Some(endpoint) = endpoint else {
        return Ok(None);
    };
    let refuse = |error: &dyn std::fmt::Display| ConfigError::new(setting, error.to_string());
    let model = ValidatedModel::parse(model.as_str()).map_err(|error| refuse(&error))?;
    let base = ProviderBaseUrl::parse(endpoint.base().as_str()).map_err(|error| refuse(&error))?;
    let key = secret(config, setting, endpoint.key())?;
    ProviderBinding::from_base(model, &base, key.expose_secret())
        .map(Some)
        .map_err(|error| refuse(&error))
}
