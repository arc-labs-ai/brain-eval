//! The datasets directory: the `data.dir` setting, resolved for the verbs
//! that read datasets outside a run (`datasets`, `diag probe`, `diag lanes`)
//! by the same rules a run resolves it.

use std::fmt;
use std::path::{Path, PathBuf};

use crate::client::Environment;
use crate::config::settings::{find, ConfigError, Setting};

const KEY: &str = "data.dir";

/// The directory every dataset path is joined onto, and whether the setting
/// or the default chose it.
///
/// Carried rather than reduced to a path because the choice is reportable: a
/// benchmark number means nothing without the corpus behind it, so every
/// entry point prints this value.
#[derive(Debug, Clone)]
pub struct DatasetsDir {
    path: PathBuf,
    from_env: bool,
}

impl DatasetsDir {
    /// The directory each loader joins its dataset path onto.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl fmt::Display for DatasetsDir {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let variable = setting().env();
        if self.from_env {
            write!(f, "{} (from {variable})", self.path.display())
        } else {
            write!(f, "{} (default; {variable} unset)", self.path.display())
        }
    }
}

/// Resolve the `data.dir` setting from `env`: its variable when set, else
/// `$HOME/brain-eval-datasets`.
///
/// # Errors
///
/// Refuses a value a run would refuse (not UTF-8, empty or holding control
/// characters), and an unset variable with no absolute home directory.
pub fn datasets_dir(env: &Environment) -> Result<DatasetsDir, ConfigError> {
    let setting = setting();
    match env.var_os(&setting.env()) {
        Some(raw) => {
            let value = raw
                .into_string()
                .map_err(|_| ConfigError::new(KEY, "requires UTF-8"))?;
            setting
                .kind()
                .check(&value)
                .map_err(|reason| ConfigError::new(KEY, reason))?;
            Ok(DatasetsDir {
                path: PathBuf::from(value),
                from_env: true,
            })
        }
        None => default_datasets_dir(env.var_os("HOME").map(PathBuf::from))
            .map(|path| DatasetsDir {
                path,
                from_env: false,
            })
            .ok_or_else(home_required),
    }
}

/// `<home>/brain-eval-datasets` when `home` is absolute.
#[must_use]
pub fn default_datasets_dir(home: Option<PathBuf>) -> Option<PathBuf> {
    home.filter(|home| home.is_absolute())
        .map(|home| home.join("brain-eval-datasets"))
}

/// The refusal when no directory is configured and none can be defaulted.
#[must_use]
pub fn home_required() -> ConfigError {
    ConfigError::new(KEY, "is required when HOME is unavailable")
}

fn setting() -> &'static Setting {
    find(KEY).expect("the settings table declares data.dir")
}

#[cfg(test)]
mod tests;
