//! Built-in methodology profiles: the judge and synthesis models, `top_k`
//! and the dataset digests a named method pins.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use serde::Deserialize;

use super::{Layer, Origin, Raw};
use crate::bench::score::judge_prompt::{judge_prompt_sha256, JUDGE_PROMPT_VERSION};
use crate::bench::synthesize::prompt::{synthesis_prompt_sha256, SYNTHESIS_PROMPT_VERSION};
use crate::config::settings::{ConfigError, Setting};
use crate::domain::{ProfilePin, PromptPins};

/// The judge and synthesis prompt pins this build renders.
#[must_use]
pub fn current_prompts() -> PromptPins {
    PromptPins::new(
        JUDGE_PROMPT_VERSION.to_owned(),
        judge_prompt_sha256(),
        SYNTHESIS_PROMPT_VERSION.to_owned(),
        synthesis_prompt_sha256(),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BuiltIn {
    judge_model: String,
    synth_model: String,
    top_k: NonZeroUsize,
    judge_prompt_version: String,
    judge_prompt_sha256: String,
    synthesis_prompt_version: String,
    synthesis_prompt_sha256: String,
    dataset_sha256: BTreeMap<String, String>,
}

/// A named profile; it supplies only the settings the table marks as
/// profile-pinned.
#[derive(Debug, Clone)]
pub struct ProfileLayer {
    name: String,
    judge: String,
    synth: String,
    top_k: NonZeroUsize,
    dataset_sha256: BTreeMap<String, String>,
}

impl ProfileLayer {
    /// The built-in profile `name`.
    ///
    /// # Errors
    /// Refuses an unknown profile, and a profile whose prompt pins differ
    /// from the prompts this build renders.
    pub fn named(name: &str) -> Result<Self, ConfigError> {
        let source = match name {
            "round11" => include_str!("../round11.toml"),
            _ => {
                return Err(ConfigError::new(
                    "profile",
                    "requires a supported profile name (round11)",
                ))
            }
        };
        let profile: BuiltIn = ::toml::from_str(source)
            .map_err(|_| ConfigError::new("profile", "is an invalid built-in profile"))?;
        let pins = PromptPins::new(
            profile.judge_prompt_version,
            profile.judge_prompt_sha256,
            profile.synthesis_prompt_version,
            profile.synthesis_prompt_sha256,
        );
        if pins != current_prompts() {
            return Err(ConfigError::new(
                "profile",
                "prompt pins differ from this evaluator build",
            ));
        }
        Ok(Self {
            name: name.to_owned(),
            judge: profile.judge_model,
            synth: profile.synth_model,
            top_k: profile.top_k,
            dataset_sha256: profile.dataset_sha256,
        })
    }

    /// The profile name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The dataset SHA-256 the profile pins for `suite`.
    #[must_use]
    pub fn dataset_pin(&self, suite: &str) -> Option<&str> {
        self.dataset_sha256.get(suite).map(String::as_str)
    }

    /// The methodology pin recorded in the hash.
    #[must_use]
    pub fn pin(&self) -> ProfilePin {
        ProfilePin::new(self.name.clone(), self.dataset_sha256.clone())
    }
}

impl Layer for ProfileLayer {
    fn get(&self, setting: &Setting) -> Option<Raw> {
        if !setting.profile() {
            return None;
        }
        let value = match setting.key() {
            "scoring.judge" => self.judge.clone(),
            "scoring.synth" => self.synth.clone(),
            "read.top_k" => self.top_k.to_string(),
            _ => return None,
        };
        Some(Raw::Text(value))
    }

    fn origin(&self, _setting: &Setting) -> Origin {
        Origin::Profile(self.name.clone())
    }
}
