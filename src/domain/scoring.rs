//! How a run scores what it reads: the scoring mode and the judge and
//! synthesis models with the endpoints they call.

use super::provider::{Dialect, Endpoint, ModelId, Provider, ProviderSet, Role};
use super::repetition::Repetition;
use super::target::RunTarget;

/// Why a scoring setting was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ScoringError {
    /// The model id is neither a GPT-6 nor a Claude id.
    #[error(
        "requires a GPT-6 OpenAI model ID (gpt-6-… or gpt-6.…) or a Claude model ID (claude-…)"
    )]
    Model {
        /// Which model.
        role: Role,
    },
    /// The provider name is not `proxy`, `openai` or `anthropic`.
    #[error("requires proxy, openai or anthropic")]
    ProviderName,
    /// The base URL carries credentials, a query, a fragment, port zero or
    /// an operation path, is not HTTP(S), or is plain HTTP to a host other
    /// than `localhost` or a loopback address.
    #[error("requires an HTTPS base URL (plain HTTP only to localhost or a loopback address) without port zero, userinfo, query, fragment, or operation path")]
    BaseUrl {
        /// The provider whose base was refused.
        provider: Provider,
    },
    /// The same provider is configured twice.
    #[error("is configured more than once")]
    DuplicateProvider {
        /// The provider configured twice.
        provider: Provider,
    },
    /// An explicitly chosen model has no endpoint for its dialect.
    #[error("or the proxy key_env is required for configured scoring")]
    MissingEndpoint {
        /// The dialect without an endpoint.
        dialect: Dialect,
    },
    /// Memory-list verification records one fresh ingest to a manifest.
    #[error("requires one fresh ingest recorded to a manifest")]
    ListOnlyTarget,
}

impl ScoringError {
    /// The setting the refusal is reported against.
    #[must_use]
    pub const fn setting(&self) -> &'static str {
        match self {
            Self::Model { role: Role::Judge } => "scoring.judge",
            Self::Model { role: Role::Synth } => "scoring.synth",
            Self::ProviderName => "providers",
            Self::BaseUrl { provider } | Self::DuplicateProvider { provider } => {
                provider.base_setting()
            }
            Self::MissingEndpoint { dialect } => dialect.provider().key_setting(),
            Self::ListOnlyTarget => "scoring.mode",
        }
    }
}

/// A model and whether the operator chose it or it is the default.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelChoice {
    /// Chosen by the operator; scoring with it requires an endpoint.
    Explicit(ModelId),
    /// The evaluator default; an LLM scores with it only when an endpoint
    /// for its dialect is configured.
    Default(ModelId),
}

impl ModelChoice {
    fn into_model(self) -> ModelId {
        match self {
            Self::Explicit(model) | Self::Default(model) => model,
        }
    }
}

/// The judge and synthesis models a run names, whether or not it calls them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Models {
    judge: ModelId,
    synth: ModelId,
}

impl Models {
    /// The two models.
    #[must_use]
    pub const fn new(judge: ModelId, synth: ModelId) -> Self {
        Self { judge, synth }
    }

    /// The judge model.
    #[must_use]
    pub const fn judge(&self) -> &ModelId {
        &self.judge
    }

    /// The synthesis model.
    #[must_use]
    pub const fn synth(&self) -> &ModelId {
        &self.synth
    }
}

/// Fully scored runs: each role calls its model through an endpoint, or
/// falls back to the heuristic when it has none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Scorers {
    models: Models,
    judge: Option<Endpoint>,
    synth: Option<Endpoint>,
}

impl Scorers {
    /// Resolve each role's endpoint from `providers`.
    ///
    /// # Errors
    /// Refuses an explicitly chosen model whose dialect has no endpoint.
    pub fn resolve(
        judge: ModelChoice,
        synth: ModelChoice,
        providers: &ProviderSet,
    ) -> Result<Self, ScoringError> {
        let endpoint =
            |choice: &ModelChoice| match choice {
                ModelChoice::Explicit(model) => {
                    providers.for_model(model).cloned().map(Some).ok_or(
                        ScoringError::MissingEndpoint {
                            dialect: model.dialect(),
                        },
                    )
                }
                ModelChoice::Default(model) => Ok(providers.for_model(model).cloned()),
            };
        let judge_endpoint = endpoint(&judge)?;
        let synth_endpoint = endpoint(&synth)?;
        Ok(Self {
            models: Models::new(judge.into_model(), synth.into_model()),
            judge: judge_endpoint,
            synth: synth_endpoint,
        })
    }

    /// The models.
    #[must_use]
    pub const fn models(&self) -> &Models {
        &self.models
    }

    /// The judge's endpoint; `None` judges heuristically.
    #[must_use]
    pub const fn judge(&self) -> Option<&Endpoint> {
        self.judge.as_ref()
    }

    /// The synthesiser's endpoint; `None` synthesises heuristically.
    #[must_use]
    pub const fn synth(&self) -> Option<&Endpoint> {
        self.synth.as_ref()
    }
}

/// What the question pass produces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScoringMode {
    /// Retrieve, synthesise and judge.
    Full(Box<Scorers>),
    /// Retrieve and record retrieval metrics; no model is called.
    RetrievalOnly(Models),
    /// List the ingested memories and record the manifest; no question is
    /// scored.
    ListOnly(ListVerification),
}

/// Memory-list verification of one fresh ingest recorded to a manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListVerification {
    models: Models,
}

impl ListVerification {
    /// The models named.
    #[must_use]
    pub const fn models(&self) -> &Models {
        &self.models
    }
}

impl ScoringMode {
    /// Full scoring by `scorers`.
    #[must_use]
    pub fn full(scorers: Scorers) -> Self {
        Self::Full(Box::new(scorers))
    }

    /// List-only verification of `target`.
    ///
    /// # Errors
    /// Refuses anything but one fresh ingest recorded to a manifest.
    pub fn list_only(
        models: Models,
        target: &RunTarget,
        repetition: &Repetition,
    ) -> Result<Self, ScoringError> {
        let recorded_fresh = matches!(target, RunTarget::Fresh(fresh) if fresh.record().is_some());
        if !recorded_fresh || repetition.count().get() != 1 {
            return Err(ScoringError::ListOnlyTarget);
        }
        Ok(Self::ListOnly(ListVerification { models }))
    }

    /// The models named, called or not.
    #[must_use]
    pub const fn models(&self) -> &Models {
        match self {
            Self::Full(scorers) => scorers.models(),
            Self::RetrievalOnly(models) => models,
            Self::ListOnly(list) => list.models(),
        }
    }

    /// Stable identifier used in configuration and plans.
    #[must_use]
    pub const fn id(&self) -> &'static str {
        match self {
            Self::Full(_) => "full",
            Self::RetrievalOnly(_) => "retrieval",
            Self::ListOnly(_) => "list",
        }
    }
}

#[cfg(test)]
mod tests;
