//! Model selection policy for evaluator-owned LLM calls.

use std::ffi::OsString;

use crate::client::ProviderDialect;

/// Default OpenAI model for evaluator calls.
pub const DEFAULT_OPENAI_MODEL: &str = "gpt-6.2-sol";

const MODEL_ENV: &str = "BRAIN__LLM__MODEL";

/// An invalid evaluator model selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ModelPolicyError {
    /// The model ID does not match an accepted GPT-6 or Claude ID format.
    #[error("Eval requires a GPT-6 OpenAI model ID (gpt-6-… or gpt-6.…) or a Claude model ID (claude-…)")]
    InvalidModel,
    /// The selected model configuration value is not valid UTF-8.
    #[error("Eval model configuration must be valid UTF-8")]
    NonUnicodeModel,
}

/// An evaluator model ID that conforms to its provider's model policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedModel {
    model: String,
    provider: ProviderDialect,
}

impl ValidatedModel {
    /// Validate an ID and select its provider dialect.
    pub fn parse(model: &str) -> Result<Self, ModelPolicyError> {
        let provider = if model
            .get(..7)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("claude-"))
            && valid_suffix(&model[7..])
        {
            ProviderDialect::Anthropic
        } else if valid_gpt6(model) {
            ProviderDialect::OpenAi
        } else {
            return Err(ModelPolicyError::InvalidModel);
        };
        Ok(Self {
            model: model.to_owned(),
            provider,
        })
    }

    /// Return the validated model ID as supplied.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Return the provider dialect selected for this model ID.
    pub fn provider(&self) -> ProviderDialect {
        self.provider
    }
}

impl From<ValidatedModel> for String {
    fn from(model: ValidatedModel) -> Self {
        model.model
    }
}

fn valid_suffix(suffix: &str) -> bool {
    suffix
        .split('-')
        .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_alphanumeric()))
}

fn valid_gpt6(model: &str) -> bool {
    if let Some(suffix) = model.strip_prefix("gpt-6-") {
        return valid_suffix(suffix);
    }
    let Some(versioned) = model.strip_prefix("gpt-6.") else {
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
        && suffix.map_or(true, valid_suffix)
}

/// Validate the shared evaluator model selection or use the OpenAI default.
pub fn configured_model() -> Result<ValidatedModel, ModelPolicyError> {
    resolve_model(None, |key| std::env::var_os(key))
}

pub fn resolve_model(
    override_env: Option<&str>,
    read_env: impl Fn(&str) -> Option<OsString>,
) -> Result<ValidatedModel, ModelPolicyError> {
    let selected = override_env
        .and_then(&read_env)
        .or_else(|| read_env(MODEL_ENV));
    match selected {
        Some(model) => {
            ValidatedModel::parse(model.to_str().ok_or(ModelPolicyError::NonUnicodeModel)?)
        }
        None => ValidatedModel::parse(DEFAULT_OPENAI_MODEL),
    }
}

#[cfg(test)]
mod tests {
    use super::{resolve_model, ModelPolicyError, ValidatedModel, DEFAULT_OPENAI_MODEL};
    use crate::client::ProviderDialect;

    #[test]
    fn accepted_models_route_to_their_provider() {
        for (model, provider) in [
            ("gpt-6-sol", ProviderDialect::OpenAi),
            ("gpt-6.2", ProviderDialect::OpenAi),
            ("gpt-6.2-sol", ProviderDialect::OpenAi),
            ("gpt-6.2-sol-2026-12-04", ProviderDialect::OpenAi),
            ("claude-3-5-haiku", ProviderDialect::Anthropic),
            ("ClAuDe-sonnet", ProviderDialect::Anthropic),
        ] {
            let validated = ValidatedModel::parse(model).unwrap();
            assert_eq!(validated.model(), model);
            assert_eq!(validated.provider(), provider);
        }
    }

    #[test]
    fn rejects_older_unknown_and_malformed_model_ids() {
        for model in [
            "gpt-4o-mini",
            "gpt-5",
            "gpt-5-2025-08-07",
            "gpt-5.1-2025-11-13",
            "gpt-60-sol",
            "gpt-6",
            "gpt-6-",
            "gpt-6.",
            "gpt-6.sol",
            "gpt-6..2-sol",
            "gpt-6.2--sol",
            "gpt-6.2-sol-",
            "gpt-6.2-sol\n",
            "claude",
            "claude-",
            "claude--sonnet",
            "gemini-2",
            "",
            " ",
            "模型",
        ] {
            assert_eq!(
                ValidatedModel::parse(model),
                Err(ModelPolicyError::InvalidModel),
                "{model:?}"
            );
        }
    }

    #[test]
    fn absent_model_uses_the_openai_default() {
        let model = resolve_model(None, |_| None).unwrap();
        assert_eq!(model.model(), "gpt-6.2-sol");
        assert_eq!(model.model(), DEFAULT_OPENAI_MODEL);
        assert_eq!(model.provider(), ProviderDialect::OpenAi);
    }
}
