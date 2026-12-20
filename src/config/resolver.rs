//! Setting precedence, implemented once: command line, then environment,
//! then the TOML file, then the methodology profile, then the table
//! defaults. The first layer holding a value supplies it, and its origin is
//! recorded.

use super::layers::{CliLayer, Defaults, EnvLayer, Layer, Origin, ProfileLayer, Raw, TomlLayer};
use super::settings::{find, ConfigError, Kind, Setting};

/// A value and the layer it came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved<T> {
    value: T,
    origin: Origin,
}

impl<T> Resolved<T> {
    /// The value.
    #[must_use]
    pub const fn value(&self) -> &T {
        &self.value
    }

    /// Where it came from.
    #[must_use]
    pub const fn origin(&self) -> &Origin {
        &self.origin
    }

    /// The value, consuming the pair.
    #[must_use]
    pub fn into_value(self) -> T {
        self.value
    }
}

/// The layers of one invocation, highest precedence first.
pub struct Resolver<'a> {
    layers: Vec<&'a dyn Layer>,
}

impl<'a> Resolver<'a> {
    /// The layers in precedence order; an absent file or profile is skipped.
    #[must_use]
    pub fn new(
        cli: &'a CliLayer,
        env: &'a EnvLayer,
        toml: Option<&'a TomlLayer>,
        profile: Option<&'a ProfileLayer>,
    ) -> Self {
        let mut layers: Vec<&'a dyn Layer> = vec![cli, env];
        layers.extend(toml.map(|layer| layer as &dyn Layer));
        layers.extend(profile.map(|layer| layer as &dyn Layer));
        layers.push(&Defaults);
        Self { layers }
    }

    /// The raw value of the setting `key` from the highest layer holding
    /// one, checked against the setting's kind.
    ///
    /// # Errors
    /// Refuses a value, or a list item, of the wrong kind, and an empty list.
    ///
    /// # Panics
    /// When no setting is declared under `key`.
    pub fn lookup(&self, key: &str) -> Result<Option<Resolved<Raw>>, ConfigError> {
        let setting = find(key).unwrap_or_else(|| panic!("undeclared setting {key}"));
        let Some((raw, origin)) = self
            .layers
            .iter()
            .find_map(|layer| layer.get(setting).map(|raw| (raw, layer.origin(setting))))
        else {
            return Ok(None);
        };
        check(setting, &raw)?;
        Ok(Some(Resolved { value: raw, origin }))
    }
}

fn check(setting: &Setting, raw: &Raw) -> Result<(), ConfigError> {
    let refuse = |reason: &str| ConfigError::new(setting.key(), reason);
    match (setting.kind(), raw.text()) {
        (Kind::List, _) => {
            let items = raw.items();
            if items.is_empty() {
                return Err(refuse("requires a nonempty list"));
            }
            items
                .iter()
                .try_for_each(|item| Kind::List.check(item))
                .map_err(refuse)
        }
        (kind, Some(text)) => kind.check(text).map_err(refuse),
        (_, None) => Err(refuse("requires a single value")),
    }
}

/// One setting as the run resolved it.
#[derive(Debug, Clone)]
pub struct Entry {
    setting: &'static Setting,
    value: ::toml::Value,
    origin: Origin,
}

impl Entry {
    /// The setting.
    #[must_use]
    pub const fn setting(&self) -> &'static Setting {
        self.setting
    }

    /// The value, typed by the setting's kind.
    #[must_use]
    pub const fn value(&self) -> &::toml::Value {
        &self.value
    }

    /// Where it came from.
    #[must_use]
    pub const fn origin(&self) -> &Origin {
        &self.origin
    }
}

/// The value and origin of every setting a run resolved.
#[derive(Debug, Clone, Default)]
pub struct Provenance(Vec<Entry>);

impl Provenance {
    /// Record `value` from `origin` for the setting `key`, replacing an
    /// earlier record.
    ///
    /// # Panics
    /// When no setting is declared under `key`.
    pub fn record(&mut self, key: &str, value: ::toml::Value, origin: Origin) {
        let setting = find(key).unwrap_or_else(|| panic!("undeclared setting {key}"));
        self.0.retain(|entry| entry.setting.key() != key);
        self.0.push(Entry {
            setting,
            value,
            origin,
        });
    }

    /// The record for the setting `key`.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Entry> {
        self.0.iter().find(|entry| entry.setting.key() == key)
    }
}
