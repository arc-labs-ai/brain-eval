//! The refusal vocabulary a rejected reuse speaks, and the message an
//! operator reads.

/// Why a manifest may not be reused for the run that asked for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CorpusMismatch {
    /// The manifest or a supplied fingerprint has malformed identity.
    InvalidIdentity {
        /// Which identity is invalid.
        identity: &'static str,
        /// The field that violates the identity requirement.
        field: &'static str,
        /// The requirement the field must satisfy.
        requirement: &'static str,
    },
    /// A fingerprint field differs between the recorded corpus and the one
    /// this run would have ingested.
    Changed {
        /// The differing field, named as the reader sees it in the JSON.
        field: &'static str,
        /// What the ingesting run recorded.
        recorded: String,
        /// What this run's inputs produce.
        requested: String,
    },
}

impl std::fmt::Display for CorpusMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidIdentity {
                identity,
                field,
                requirement,
            } => write!(f, "invalid {identity} identity: {field} {requirement}"),
            Self::Changed {
                field,
                recorded,
                requested,
            } => write!(
                f,
                "space manifest was ingested from a different corpus: {field} recorded as \
                 {recorded}, this run would ingest {requested}. Reusing it would score this \
                 run's questions against the other corpus's haystack"
            ),
        }
    }
}

impl std::error::Error for CorpusMismatch {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corpus_refusal_names_the_changed_field_and_values() {
        let changed = CorpusMismatch::Changed {
            field: "dataset_sha256",
            recorded: "aa over locomo/locomo10.json".to_owned(),
            requested: "bb over locomo/locomo10.json".to_owned(),
        }
        .to_string();
        assert!(changed.contains("dataset_sha256"));
        assert!(changed.contains("aa over locomo/locomo10.json"));
        assert!(changed.contains("bb over locomo/locomo10.json"));
    }
}
