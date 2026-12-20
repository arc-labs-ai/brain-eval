//! The plan of a resolved run: every setting with its value and origin, the
//! methodology and its hash, and the operator-supplied settings as
//! `resolved.toml`. Secret variables appear by name only.

use ::toml::{Table, Value};
use serde_json::json;

use super::builder::RunConfig;
use super::layers::Origin;
use super::settings::{ConfigError, Setting, SETTINGS};
use crate::domain::KeyEnv;

/// A read-only rendering of a [`RunConfig`].
pub struct PlanView<'a> {
    config: &'a RunConfig,
}

impl RunConfig {
    /// The plan of this run.
    #[must_use]
    pub const fn view(&self) -> PlanView<'_> {
        PlanView { config: self }
    }
}

impl PlanView<'_> {
    /// Every setting in table order with its value and origin (`null` when
    /// unset), the target and scoring mode, the methodology and
    /// `profile_sha256`. A secret setting shows `env:NAME (set)` when its
    /// variable was bound and `env:NAME (unused)` when its role is inactive.
    #[must_use]
    pub fn json(&self) -> serde_json::Value {
        let provenance = self.config.provenance();
        let settings: Vec<_> = SETTINGS
            .iter()
            .map(|setting| {
                let entry = provenance.get(setting.key());
                json!({
                    "key": setting.key(),
                    "value": entry.map(|entry| self.shown(setting, entry.value())),
                    "origin": entry.map(|entry| entry.origin().to_string()),
                })
            })
            .collect();
        let mut plan = json!({
            "settings": settings,
            "target": self.config.target().id(),
            "scoring": self.config.scoring().id(),
            "methodology": self.config.methodology(),
            "profile_sha256": self.config.profile_sha256(),
        });
        self.config.redactor().json(&mut plan);
        plan
    }

    /// One `key = value  # origin` line per resolved setting, then the
    /// methodology hash.
    #[must_use]
    pub fn text(&self) -> String {
        let provenance = self.config.provenance();
        let mut lines: Vec<String> = SETTINGS
            .iter()
            .filter_map(|setting| {
                let entry = provenance.get(setting.key())?;
                let value = match self.shown(setting, entry.value()) {
                    serde_json::Value::String(text) if setting.secret() => text,
                    _ => entry.value().to_string(),
                };
                Some(format!("{} = {value}  # {}", setting.key(), entry.origin()))
            })
            .collect();
        lines.push(format!("profile_sha256 = {}", self.config.profile_sha256()));
        self.config.redactor().text(&(lines.join("\n") + "\n"))
    }

    /// The settings a layer above the defaults supplied, as sectioned TOML
    /// in the table's spelling. Read back through the TOML layer, it
    /// resolves the same run; defaults are derived again.
    ///
    /// # Errors
    /// Refuses settings whose TOML paths collide.
    pub fn resolved_toml(&self) -> Result<String, ConfigError> {
        let provenance = self.config.provenance();
        let mut root = Table::new();
        for setting in SETTINGS {
            let (Some(entry), Some(path)) = (provenance.get(setting.key()), setting.toml()) else {
                continue;
            };
            if *entry.origin() != Origin::Default {
                insert(&mut root, path, entry.value().clone())?;
            }
        }
        let text = ::toml::to_string(&root)
            .map_err(|_| ConfigError::new("config", "cannot be serialised as TOML"))?;
        Ok(self.config.redactor().text(&text))
    }

    fn shown(&self, setting: &Setting, value: &Value) -> serde_json::Value {
        match value.as_str() {
            Some(name) if setting.secret() => {
                let bound = name
                    .parse::<KeyEnv>()
                    .is_ok_and(|key| self.config.secret(&key).is_some());
                let state = if bound { "set" } else { "unused" };
                serde_json::Value::String(format!("env:{name} ({state})"))
            }
            _ => serde_json::to_value(value).unwrap_or(serde_json::Value::Null),
        }
    }
}

fn insert(root: &mut Table, path: &str, value: Value) -> Result<(), ConfigError> {
    let collision = || ConfigError::new(path, "collides with another setting's TOML path");
    let (sections, leaf) = path
        .rsplit_once('.')
        .map_or((None, path), |(head, leaf)| (Some(head), leaf));
    let mut table = root;
    for section in sections.into_iter().flat_map(|head| head.split('.')) {
        table = table
            .entry(section)
            .or_insert_with(|| Value::Table(Table::new()))
            .as_table_mut()
            .ok_or_else(collision)?;
    }
    if table.insert(leaf.to_owned(), value).is_some() {
        return Err(collision());
    }
    Ok(())
}
