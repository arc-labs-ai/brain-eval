//! Environment-variable names the harness reads.

/// Opt into retrieval-only runs. See [`RunConfig::retrieval_only`].
///
/// [`RunConfig::retrieval_only`]: super::RunConfig::retrieval_only
pub const ENV_RETRIEVAL_ONLY: &str = "BRAIN_EVAL_RETRIEVAL_ONLY";
