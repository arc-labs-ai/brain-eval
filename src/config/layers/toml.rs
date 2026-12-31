//! Settings read from a sectioned TOML file, such as `eval.toml` or a run's
//! `resolved.toml`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use ::toml::{Table, Value};

use super::{Layer, Origin, Raw};
use crate::config::settings::{ConfigError, Kind, Setting, SETTINGS};

/// The largest settings file read.
const MAX_CONFIG_BYTES: usize = 1024 * 1024;

/// The settings one TOML file holds, keyed by setting.
#[derive(Debug, Clone)]
pub struct TomlLayer {
    file: String,
    values: BTreeMap<&'static str, Raw>,
}

impl TomlLayer {
    /// Whether a settings file exists at `path`.
    ///
    /// # Errors
    /// Refuses a path that cannot be inspected.
    pub fn exists(path: &Path) -> Result<bool, ConfigError> {
        match path.symlink_metadata() {
            Ok(_) => Ok(true),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(_) => Err(ConfigError::new(
                "config",
                "could not inspect the settings file",
            )),
        }
    }

    /// Read the settings file at `path`.
    ///
    /// # Errors
    /// Refuses environment and key files, anything but a regular UTF-8 file
    /// of at most 1 MiB, and contents [`Self::parse`] refuses.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let error = || ConfigError::new("config", "could not be read as an Eval TOML file");
        let allowed = |path: &Path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    name != ".env"
                        && !name.starts_with(".env.")
                        && !name.ends_with(".pem")
                        && !name.ends_with(".key")
                })
        };
        if !allowed(path) {
            return Err(error());
        }
        let resolved = path.canonicalize().map_err(|_| error())?;
        if !allowed(&resolved) || !resolved.is_file() {
            return Err(error());
        }
        let file = File::open(resolved).map_err(|_| error())?;
        let mut bytes = Vec::new();
        file.take((MAX_CONFIG_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|_| error())?;
        if bytes.len() > MAX_CONFIG_BYTES {
            return Err(ConfigError::new("config", "exceeds the 1 MiB size limit"));
        }
        let text = String::from_utf8(bytes).map_err(|_| error())?;
        Self::parse(&path.display().to_string(), &text)
    }

    /// Parse settings `text` read from `file`.
    ///
    /// # Errors
    /// Refuses malformed TOML, a path no setting declares, and a value of
    /// the wrong kind.
    pub fn parse(file: &str, text: &str) -> Result<Self, ConfigError> {
        let table: Table = text
            .parse()
            .map_err(|_| ConfigError::new("config", "contains malformed TOML"))?;
        let mut values = BTreeMap::new();
        collect(&table, "", &mut values)?;
        Ok(Self {
            file: file.to_owned(),
            values,
        })
    }
}

fn collect(
    table: &Table,
    prefix: &str,
    values: &mut BTreeMap<&'static str, Raw>,
) -> Result<(), ConfigError> {
    for (name, value) in table {
        let path = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}.{name}")
        };
        let setting = SETTINGS
            .iter()
            .find(|setting| setting.toml() == Some(path.as_str()));
        match (setting, value) {
            (Some(setting), value) => {
                values.insert(setting.key(), raw(setting, value)?);
            }
            (None, Value::Table(inner)) => collect(inner, &path, values)?,
            (None, _) => {
                return Err(ConfigError::new(
                    "config",
                    format!("names an unknown setting {path}"),
                ))
            }
        }
    }
    Ok(())
}

fn raw(setting: &Setting, value: &Value) -> Result<Raw, ConfigError> {
    let text = match (setting.kind(), value) {
        (Kind::Text, Value::String(text)) => text.clone(),
        (Kind::Text | Kind::Integer, Value::Integer(number)) => number.to_string(),
        (Kind::Float, Value::Float(number)) => number.to_string(),
        (Kind::Float, Value::Integer(number)) => number.to_string(),
        (Kind::Bool, Value::Boolean(flag)) => flag.to_string(),
        (Kind::List, Value::Array(items)) => {
            return items
                .iter()
                .map(|item| item.as_str().map(str::to_owned))
                .collect::<Option<Vec<_>>>()
                .map(Raw::List)
                .ok_or_else(|| invalid(setting));
        }
        _ => return Err(invalid(setting)),
    };
    Ok(Raw::Text(text))
}

fn invalid(setting: &Setting) -> ConfigError {
    ConfigError::new(setting.key(), "has an invalid TOML value")
}

impl Layer for TomlLayer {
    fn get(&self, setting: &Setting) -> Option<Raw> {
        self.values.get(setting.key()).cloned()
    }

    fn origin(&self, _setting: &Setting) -> Origin {
        Origin::Toml(self.file.clone())
    }
}
