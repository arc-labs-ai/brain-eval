//! Settings and secrets read from the process environment.
//!
//! This layer is the configuration's only reader of the environment: setting
//! variables are captured once when it is built, and secret variables are
//! read by name only when the secret binder asks.

use std::collections::BTreeMap;
use std::ffi::OsString;

use super::{Layer, Origin, Raw};
use crate::client::Environment;
use crate::config::settings::{ConfigError, Setting, SETTINGS};

type Reader = Box<dyn Fn(&str) -> Option<OsString>>;

/// The `BRAIN_EVAL_*` setting variables of one invocation, and access to
/// secret variables by name.
pub struct EnvLayer {
    values: BTreeMap<&'static str, String>,
    read: Reader,
}

impl EnvLayer {
    /// Capture the setting variables of the process environment.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn process() -> Result<Self, ConfigError> {
        Self::new(|name| std::env::var_os(name))
    }

    /// Read secret variables from the process environment and no setting
    /// variable: a resumed run takes its settings only from the file it
    /// recorded.
    #[must_use]
    pub fn process_secrets() -> Self {
        Self {
            values: BTreeMap::new(),
            read: Box::new(|name| std::env::var_os(name)),
        }
    }

    /// Capture the setting variables `read` returns.
    ///
    /// # Errors
    /// Refuses a setting variable that is not UTF-8.
    pub fn new(read: impl Fn(&str) -> Option<OsString> + 'static) -> Result<Self, ConfigError> {
        let mut values = BTreeMap::new();
        for setting in SETTINGS {
            if let Some(value) = read(&setting.env()) {
                let value = value
                    .into_string()
                    .map_err(|_| ConfigError::new(setting.key(), "requires UTF-8"))?;
                values.insert(setting.key(), value);
            }
        }
        Ok(Self {
            values,
            read: Box::new(read),
        })
    }

    /// The value of the variable `name`, read now; used for secrets and
    /// `HOME`, never for settings.
    #[must_use]
    pub fn variable(&self, name: &str) -> Option<OsString> {
        (self.read)(name)
    }
}

/// The process environment, for the client constructors that read a
/// variable: provider keys, admin plane coordinates and Docker passthrough.
#[must_use]
pub fn process_environment() -> Environment {
    Environment::new(|name| std::env::var_os(name))
}

impl Layer for EnvLayer {
    fn get(&self, setting: &Setting) -> Option<Raw> {
        self.values.get(setting.key()).cloned().map(Raw::Text)
    }

    fn origin(&self, setting: &Setting) -> Origin {
        Origin::Env(setting.env())
    }
}
