//! Model and provider resolution: which model a run uses, and which
//! provider API serves it.

use super::nonempty_env;

/// Default model when neither the caller-specific override nor
/// `BRAIN__LLM__MODEL` is set. Provider is derived from the id.
const DEFAULT_MODEL: &str = "gpt-4o-mini";
#[derive(Clone, Copy, Debug)]
pub(crate) enum Provider {
    /// Anthropic's provider API.
    Anthropic,
    /// OpenAI's provider API.
    OpenAI,
}

impl Provider {
    /// The provider label expected by Brain's namespace credential protocol.
    pub(crate) fn wire_name(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::OpenAI => "openai",
        }
    }
}
/// Resolve the shared namespace credential model using Brain's normal default.
pub(crate) fn configured_model() -> String {
    nonempty_env("BRAIN__LLM__MODEL").unwrap_or_else(|| DEFAULT_MODEL.to_owned())
}
/// Derive the provider from the model id, matching Brain's own rule:
/// `claude*` → Anthropic, everything else → OpenAI.
pub(crate) fn provider_for_model(model: &str) -> Provider {
    if model.to_ascii_lowercase().starts_with("claude") {
        Provider::Anthropic
    } else {
        Provider::OpenAI
    }
}

#[cfg(test)]
mod tests {
    use super::provider_for_model;

    #[test]
    fn provider_derivation_uses_the_shared_model_helper() {
        assert_eq!(
            provider_for_model("claude-3-5-haiku").wire_name(),
            "anthropic"
        );
        assert_eq!(provider_for_model("gpt-4o-mini").wire_name(), "openai");
    }
}
