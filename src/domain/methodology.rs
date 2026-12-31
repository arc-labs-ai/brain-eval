//! The scoring method a run's numbers depend on, and its `profile_sha256`.
//!
//! Two runs are comparable when their hashes match. The hash covers the
//! profile and its dataset pins, `top_k`, whether each recall carries the
//! instant its question is asked, the recall selector, the scoring mode, the judge and synthesis
//! models and whether each is called, and the prompt pins. It never
//! covers the target, ingest scope or selection; those belong to the corpus
//! selector.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use serde::Serialize;
use sha2::{Digest, Sha256};

use super::scoring::ScoringMode;

/// A named methodology profile and the dataset SHA-256 it pins per suite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfilePin {
    name: String,
    dataset_sha256: BTreeMap<String, String>,
}

impl ProfilePin {
    /// Profile `name` pinning `dataset_sha256` (suite id → hex digest).
    #[must_use]
    pub fn new(name: String, dataset_sha256: BTreeMap<String, String>) -> Self {
        Self {
            name,
            dataset_sha256,
        }
    }
}

/// The judge and synthesis prompt versions and digests this build renders.
///
/// Fields are declared in key order: the hash input is compact JSON with
/// sorted keys.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PromptPins {
    judge_prompt_sha256: String,
    judge_prompt_version: String,
    synthesis_prompt_sha256: String,
    synthesis_prompt_version: String,
}

impl PromptPins {
    /// The four pins.
    #[must_use]
    pub fn new(
        judge_prompt_version: String,
        judge_prompt_sha256: String,
        synthesis_prompt_version: String,
        synthesis_prompt_sha256: String,
    ) -> Self {
        Self {
            judge_prompt_sha256,
            judge_prompt_version,
            synthesis_prompt_sha256,
            synthesis_prompt_version,
        }
    }
}

/// The hashed methodology of one run.
///
/// Fields are declared in key order and keep the names `profile_sha256` has
/// always hashed, so the digest of an unchanged method never changes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Methodology {
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    checked_recall: bool,
    dataset_sha256: Option<BTreeMap<String, String>>,
    judge_enabled: bool,
    judge_model: String,
    profile: Option<String>,
    prompts: PromptPins,
    question_time: bool,
    retrieval_only: bool,
    synth_enabled: bool,
    synth_model: String,
    top_k: NonZeroUsize,
    verify_memory_list: bool,
}

impl Methodology {
    /// The methodology of a run under `profile` (if any) reading `top_k`
    /// results, sending each question's asked-at instant when `question_time`,
    /// and scoring by `scoring`.
    #[must_use]
    pub fn new(
        profile: Option<ProfilePin>,
        top_k: NonZeroUsize,
        question_time: bool,
        scoring: &ScoringMode,
        prompts: PromptPins,
    ) -> Self {
        let models = scoring.models();
        let (judge_enabled, synth_enabled) = match scoring {
            ScoringMode::Full(scorers) => (scorers.judge().is_some(), scorers.synth().is_some()),
            ScoringMode::RetrievalOnly(_) | ScoringMode::ListOnly(_) => (false, false),
        };
        let (profile, dataset_sha256) = profile.map(|pin| (pin.name, pin.dataset_sha256)).unzip();
        Self {
            checked_recall: false,
            dataset_sha256,
            judge_enabled,
            judge_model: models.judge().as_str().to_owned(),
            profile,
            prompts,
            question_time,
            retrieval_only: matches!(scoring, ScoringMode::RetrievalOnly(_)),
            synth_enabled,
            synth_model: models.synth().as_str().to_owned(),
            top_k,
            verify_memory_list: matches!(scoring, ScoringMode::ListOnly(_)),
        }
    }

    /// Bind the selected checked recall method to the run fingerprint.
    #[must_use]
    pub const fn with_checked_recall(mut self, checked_recall: bool) -> Self {
        self.checked_recall = checked_recall;
        self
    }

    /// Whether the run requests a checked relationship answer.
    #[must_use]
    pub const fn checked_recall(&self) -> bool {
        self.checked_recall
    }

    /// Lowercase hex SHA-256 of the compact JSON serialisation.
    #[must_use]
    pub fn profile_sha256(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let json = serde_json::to_vec(self).expect("methodology fields serialise to JSON");
        Sha256::digest(json)
            .iter()
            .flat_map(|byte| [HEX[usize::from(byte >> 4)], HEX[usize::from(byte & 0x0f)]])
            .map(char::from)
            .collect()
    }
}

#[cfg(test)]
mod tests;
