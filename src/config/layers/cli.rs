//! Settings given as command-line flags.

use std::collections::BTreeMap;

use super::{Layer, Origin, Raw};
use crate::config::settings::{ConfigError, Setting, SETTINGS};

/// The flags of one invocation, keyed by setting.
#[derive(Debug, Clone, Default)]
pub struct CliLayer {
    values: BTreeMap<&'static str, String>,
}

impl CliLayer {
    /// The flags given, as `(flag id, value)` pairs.
    ///
    /// # Errors
    /// Refuses a flag no setting declares and a flag given twice.
    pub fn new<'a>(
        flags: impl IntoIterator<Item = (&'a str, String)>,
    ) -> Result<Self, ConfigError> {
        let mut values = BTreeMap::new();
        for (flag, value) in flags {
            let setting = SETTINGS
                .iter()
                .find(|setting| setting.cli() == Some(flag))
                .ok_or_else(|| ConfigError::new(format!("--{flag}"), "is not a run setting"))?;
            if values.insert(setting.key(), value).is_some() {
                return Err(ConfigError::new(setting.key(), "may be supplied only once"));
            }
        }
        Ok(Self { values })
    }
}

impl Layer for CliLayer {
    fn get(&self, setting: &Setting) -> Option<Raw> {
        self.values.get(setting.key()).cloned().map(Raw::Text)
    }

    fn origin(&self, _setting: &Setting) -> Origin {
        Origin::Cli
    }
}
