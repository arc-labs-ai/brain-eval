//! Environment-variable names the harness reads, and the shared
//! affirmative-value rule.

/// Opt into retrieval-only runs. See [`RunConfig::retrieval_only`].
///
/// [`RunConfig::retrieval_only`]: super::RunConfig::retrieval_only
pub(super) const ENV_RETRIEVAL_ONLY: &str = "BRAIN_EVAL_RETRIEVAL_ONLY";

/// Controls ingest-time SUBSCRIBE stage completion observation.
pub const ENV_STAGE_SUBSCRIBE: &str = "BRAIN_EVAL_STAGE_SUBSCRIBE";

/// Escape hatch for reusing an unfingerprinted space manifest. See
/// [`RunConfig::allow_unverified_spaces`].
///
/// [`RunConfig::allow_unverified_spaces`]: super::RunConfig::allow_unverified_spaces
pub const ENV_ALLOW_UNVERIFIED_SPACES: &str = "BRAIN_EVAL_ALLOW_UNVERIFIED_SPACES";

/// Whether `var` is set to an affirmative value.
///
/// Absent, empty, and anything unrecognised all read as off: a safety
/// default must not be disabled by a typo.
pub(super) fn env_flag(var: &str) -> bool {
    matches!(
        std::env::var(var)
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}
