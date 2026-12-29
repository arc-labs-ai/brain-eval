//! The plan of a resolved run: every setting with its value and origin, the
//! target, each scoring role's endpoint, the methodology and its hash, and
//! the operator-supplied settings as `resolved.toml`. Secret variables
//! appear by name only.

use std::path::Path;

use ::toml::{Table, Value};
use serde_json::json;

use super::builder::RunConfig;
use super::layers::Origin;
use super::settings::{ConfigError, Setting, SETTINGS};
use crate::domain::{Endpoint, KeyEnv, ModelId, Provisioning, RunTarget, ScoringMode};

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
            "target": self.target(),
            "scoring": self.config.scoring().id(),
            "scorers": self.scorers(),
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
    /// in the table's spelling, with relative paths made absolute against
    /// `working_dir`. Read back through the TOML layer from any directory,
    /// it resolves the same run; defaults are derived again.
    ///
    /// # Errors
    /// Refuses settings whose TOML paths collide.
    pub fn resolved_toml(&self, working_dir: &Path) -> Result<String, ConfigError> {
        let provenance = self.config.provenance();
        let mut root = Table::new();
        for setting in SETTINGS {
            let (Some(entry), Some(path)) = (provenance.get(setting.key()), setting.toml()) else {
                continue;
            };
            if *entry.origin() != Origin::Default {
                insert(
                    &mut root,
                    path,
                    absolute(setting, entry.value(), working_dir),
                )?;
            }
        }
        let text = ::toml::to_string(&root)
            .map_err(|_| ConfigError::new("config", "cannot be serialised as TOML"))?;
        Ok(self.config.redactor().text(&text))
    }

    /// The target kind and what it names.
    fn target(&self) -> serde_json::Value {
        let turns = |scope: Option<crate::domain::IngestScope>| {
            scope.map_or_else(|| "none".to_owned(), |scope| scope.turns().to_string())
        };
        match self.config.target() {
            RunTarget::Fresh(fresh) => {
                let dashboard = matches!(fresh.provisioning(), Provisioning::Dashboard { .. });
                let gateway = self.config.connection().gateway_url();
                json!({
                    "kind": "fresh",
                    "provisioning": if dashboard { "dashboard" } else { "service" },
                    "gateway_url": dashboard.then(|| gateway.as_url().as_str()),
                    "record": fresh.record().map(|path| path.as_path().display().to_string()),
                    "ingest": turns(Some(fresh.ingest())),
                })
            }
            RunTarget::Existing(existing) => json!({
                "kind": "existing",
                "namespace": existing.space().namespace().as_str(),
                "space": existing.space().space().as_str(),
                "ingest": turns(existing.ingest()),
            }),
            RunTarget::Recorded(recorded) => json!({
                "kind": "recorded",
                "namespace": recorded.namespace().as_str(),
            }),
            RunTarget::Replay(replay) => json!({
                "kind": "replay",
                "manifest": replay.manifest().as_path().display().to_string(),
            }),
        }
    }

    /// Each scoring role's model, the endpoint its dialect resolves to (the
    /// dialect's public API when none is configured) and whether the role
    /// calls it.
    fn scorers(&self) -> serde_json::Value {
        let providers = self.config.providers();
        let role = |model: &ModelId, called: Option<&Endpoint>| {
            let endpoint = providers.for_model(model);
            json!({
                "model": model.as_str(),
                "provider": model.dialect().kind(),
                "base_url": endpoint.map_or(model.dialect().base_url(), |e| e.base().as_str()),
                "key_env": endpoint.map(|endpoint| endpoint.key().as_str()),
                "enabled": called.is_some(),
            })
        };
        let scoring = self.config.scoring();
        let models = scoring.models();
        let (judge, synth) = match scoring {
            ScoringMode::Full(scorers) => (scorers.judge(), scorers.synth()),
            ScoringMode::RetrievalOnly(_) | ScoringMode::ListOnly(_) => (None, None),
        };
        json!({
            "judge": role(models.judge(), judge),
            "synth": role(models.synth(), synth),
        })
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

/// `value` with a relative path setting, or a replay manifest, joined to
/// `working_dir`.
fn absolute(setting: &Setting, value: &Value, working_dir: &Path) -> Value {
    let Some(text) = value.as_str() else {
        return value.clone();
    };
    let join = |path: &str| {
        if Path::new(path).is_absolute() {
            path.to_owned()
        } else {
            working_dir.join(path).display().to_string()
        }
    };
    match (setting.domain(), text.split_once(':')) {
        ("PathBuf" | "ManifestPath", _) => Value::String(join(text)),
        ("RunTarget", Some(("replay", manifest))) => {
            Value::String(format!("replay:{}", join(manifest)))
        }
        _ => value.clone(),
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
