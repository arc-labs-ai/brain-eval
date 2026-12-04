//! Model resolution for evaluator LLM calls. Provider dialect is owned by
//! the namespace credential domain so evaluation and registration agree.

use crate::client::ProviderDialect;

use super::nonempty_env;

/// Default model when neither the caller-specific override nor
/// `BRAIN__LLM__MODEL` is set. Provider is derived from the id.
const DEFAULT_MODEL: &str = "gpt-4o-mini";

/// Resolve the shared namespace credential model using Brain's normal default.
pub fn configured_model() -> String {
    nonempty_env("BRAIN__LLM__MODEL").unwrap_or_else(|| DEFAULT_MODEL.to_owned())
}

/// Resolve the same provider dialect used by namespace credential requests.
pub fn provider_for_model(model: &str) -> ProviderDialect {
    ProviderDialect::for_model(model)
}

#[cfg(test)]
mod tests {
    use super::provider_for_model;
    use crate::client::ProviderDialect;

    #[test]
    fn provider_derivation_uses_the_shared_model_helper() {
        for model in [
            "claude-3-5-haiku",
            "ClAuDe-sonnet",
            "gpt-4o-mini",
            "",
            "模型",
        ] {
            assert_eq!(provider_for_model(model), ProviderDialect::for_model(model));
        }
        assert_eq!(provider_for_model("claude-3-5-haiku").kind(), "anthropic");
        assert_eq!(provider_for_model("gpt-4o-mini").kind(), "openai");
    }
}
