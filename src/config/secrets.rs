//! Secret values, bound by variable name once a run's active roles are
//! known. The bound values feed the redactor and never enter a plan.

use super::layers::EnvLayer;
use super::settings::ConfigError;
use super::Redactor;
use crate::client::Secret;
use crate::domain::KeyEnv;

/// The longest secret value accepted.
const MAX_SECRET_BYTES: usize = 16 * 1024;

/// Binds the secrets a run uses, reading each variable once.
pub struct SecretBinder<'a> {
    env: &'a EnvLayer,
    bound: Vec<(KeyEnv, Secret)>,
}

impl<'a> SecretBinder<'a> {
    /// A binder reading variables through `env`.
    #[must_use]
    pub fn new(env: &'a EnvLayer) -> Self {
        Self {
            env,
            bound: Vec::new(),
        }
    }

    /// The value of `name`, which `setting` refers to.
    ///
    /// # Errors
    /// Refuses an unset variable, and a value that is empty, longer than
    /// 16 KiB or holds anything but visible ASCII.
    pub fn bind(&mut self, setting: &str, name: &KeyEnv) -> Result<Secret, ConfigError> {
        if let Some((_, secret)) = self.bound.iter().find(|(bound, _)| bound == name) {
            return Ok(secret.clone());
        }
        let value = self
            .env
            .variable(name.as_str())
            .ok_or_else(|| ConfigError::new(setting, "references an unset credential variable"))?;
        let secret = value
            .into_string()
            .ok()
            .filter(|value| {
                !value.is_empty()
                    && value.len() <= MAX_SECRET_BYTES
                    && value.bytes().all(|byte| byte.is_ascii_graphic())
            })
            .map(Secret::new)
            .ok_or_else(|| ConfigError::new(setting, "references an invalid credential"))?;
        self.bound.push((name.clone(), secret.clone()));
        Ok(secret)
    }

    /// The secrets bound.
    #[must_use]
    pub fn finish(self) -> Secrets {
        Secrets { bound: self.bound }
    }
}

/// The secrets a run bound, by variable name.
#[derive(Clone, Default)]
pub struct Secrets {
    bound: Vec<(KeyEnv, Secret)>,
}

impl Secrets {
    /// The value bound for `name`.
    #[must_use]
    pub fn get(&self, name: &KeyEnv) -> Option<&Secret> {
        self.bound
            .iter()
            .find(|(bound, _)| bound == name)
            .map(|(_, secret)| secret)
    }

    /// Whether `name` was bound.
    #[must_use]
    pub fn contains(&self, name: &KeyEnv) -> bool {
        self.get(name).is_some()
    }

    /// A redactor removing every bound value from output.
    #[must_use]
    pub fn redactor(&self) -> Redactor {
        Redactor::new(
            self.bound
                .iter()
                .map(|(_, secret)| secret.clone())
                .collect(),
        )
    }
}
