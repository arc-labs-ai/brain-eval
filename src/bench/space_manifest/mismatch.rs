//! The refusal vocabulary a rejected reuse speaks, and the message an
//! operator reads.

/// Why a manifest may not be reused for the run that asked for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CorpusMismatch {
    /// The manifest predates fingerprinting. Its space ids may be correct;
    /// nothing in the file can establish that, which is the whole problem.
    Unfingerprinted,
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
            // Every manifest written before `CorpusFingerprint` existed lands
            // here, and a re-ingest of LoCoMo is hours, so the message has to
            // offer the override as well — with its scope, because
            // `verify_reused_corpus` honours it for THIS variant only.
            Self::Unfingerprinted => write!(
                f,
                "space manifest records no corpus fingerprint, so nothing proves its spaces \
                 hold the dataset these questions were written against; re-ingest with \
                 BRAIN_EVAL_PERSIST_SPACES to produce a manifest that can be checked, or \
                 set {}=1 to reuse this one unverified — that override waives a MISSING \
                 fingerprint only, never one that is present and disagrees",
                crate::bench::config::ENV_ALLOW_UNVERIFIED_SPACES,
            ),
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

    /// The refusal an operator actually reads has to name the one override
    /// that applies to it — and the changed-corpus refusal must NOT, because
    /// `runner::verify_reused_corpus` honours `allow_unverified_spaces` for
    /// `Unfingerprinted` alone. Pointing a changed fingerprint at a flag that
    /// cannot waive it costs a run to find out.
    #[test]
    fn only_the_unfingerprinted_refusal_offers_the_override() {
        let var = crate::bench::config::ENV_ALLOW_UNVERIFIED_SPACES;
        let missing = CorpusMismatch::Unfingerprinted.to_string();
        assert!(missing.contains(var), "{missing}");
        let changed = CorpusMismatch::Changed {
            field: "dataset_sha256",
            recorded: "aa over locomo/locomo10.json".to_owned(),
            requested: "bb over locomo/locomo10.json".to_owned(),
        }
        .to_string();
        assert!(!changed.contains(var), "{changed}");
    }
}
