use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::bench::report::shape::DatasetBundle;
use crate::bench::score::judge_prompt::{judge_prompt_sha256, JUDGE_PROMPT_VERSION};
use crate::bench::synthesize::prompt::{synthesis_prompt_sha256, SYNTHESIS_PROMPT_VERSION};

#[derive(Serialize, Deserialize)]
pub struct PromptPins {
    judge_prompt_version: String,
    judge_prompt_sha256: String,
    synthesis_prompt_version: String,
    synthesis_prompt_sha256: String,
}

impl PromptPins {
    pub fn current() -> Self {
        Self {
            judge_prompt_version: JUDGE_PROMPT_VERSION.into(),
            judge_prompt_sha256: judge_prompt_sha256(),
            synthesis_prompt_version: SYNTHESIS_PROMPT_VERSION.into(),
            synthesis_prompt_sha256: synthesis_prompt_sha256(),
        }
    }
}

#[derive(Deserialize)]
pub struct Profile {
    judge_model: toml::Value,
    synth_model: toml::Value,
    top_k: toml::Value,
    #[serde(flatten)]
    prompts: PromptPins,
    dataset_sha256: BTreeMap<String, String>,
}

impl Profile {
    pub fn named(name: &str) -> Result<Self, String> {
        let source = match name {
            "round11" => include_str!("round11.toml"),
            _ => return Err("profile requires a supported profile name (round11)".into()),
        };
        let profile: Self = toml::from_str(source).map_err(|_| "invalid built-in profile")?;
        let current = PromptPins::current();
        if profile.prompts.judge_prompt_version != current.judge_prompt_version
            || profile.prompts.judge_prompt_sha256 != current.judge_prompt_sha256
            || profile.prompts.synthesis_prompt_version != current.synthesis_prompt_version
            || profile.prompts.synthesis_prompt_sha256 != current.synthesis_prompt_sha256
        {
            return Err("profile prompt pins differ from this evaluator build".into());
        }
        Ok(profile)
    }

    pub fn field(&self, field: &str) -> Option<&toml::Value> {
        match field {
            "judge_model" => Some(&self.judge_model),
            "synth_model" => Some(&self.synth_model),
            "top_k" => Some(&self.top_k),
            _ => None,
        }
    }

    pub fn pins(&self) -> &BTreeMap<String, String> {
        &self.dataset_sha256
    }

    pub fn check_dataset(&self, suite: &str, bundles: &[DatasetBundle]) -> Result<(), String> {
        let expected = self
            .dataset_sha256
            .get(suite)
            .ok_or("the profile does not pin this dataset")?;
        if !matches!(bundles, [bundle] if &bundle.sha256 == expected) {
            return Err("dataset bytes differ from the selected profile SHA-256".into());
        }
        Ok(())
    }
}
