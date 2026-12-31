//! Settings given on the command line.

use std::collections::BTreeMap;

use super::{Layer, Origin, Raw};
use crate::config::settings::{find, ConfigError, Setting};

/// The command-line values of one invocation, keyed by setting.
#[derive(Debug, Clone, Default)]
pub struct CliLayer {
    values: BTreeMap<&'static str, String>,
}

impl CliLayer {
    /// The values given, as `(setting key, value)` pairs in command-line
    /// order.
    ///
    /// # Errors
    /// Refuses a key no setting declares and a setting given twice.
    pub fn new<'a>(
        values: impl IntoIterator<Item = (&'a str, String)>,
    ) -> Result<Self, ConfigError> {
        let mut layer = BTreeMap::new();
        for (key, value) in values {
            let setting = find(key).ok_or_else(|| ConfigError::new(key, "is not a run setting"))?;
            if layer.insert(setting.key(), value).is_some() {
                return Err(ConfigError::new(setting.key(), "may be supplied only once"));
            }
        }
        Ok(Self { values: layer })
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
