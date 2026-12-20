//! Sources of raw setting values, each answering for the settings it holds
//! and naming itself as their origin. Precedence among them belongs to the
//! resolver.

mod cli;
mod env;
mod profile;
mod toml;

pub use self::cli::CliLayer;
pub use self::env::{process_environment, EnvLayer};
pub use self::profile::{current_prompts, ProfileLayer};
pub use self::toml::TomlLayer;

use std::fmt;

use super::settings::{Kind, Setting};

/// A setting's value as a layer holds it, before it becomes a domain value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Raw {
    /// One value; a list setting splits it on commas.
    Text(String),
    /// A list given as a TOML array.
    List(Vec<String>),
}

impl Raw {
    /// The single value; `None` for a TOML array.
    #[must_use]
    pub fn text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text),
            Self::List(_) => None,
        }
    }

    /// The items: a TOML array as given, or text split on commas with
    /// surrounding spaces removed.
    #[must_use]
    pub fn items(&self) -> Vec<String> {
        match self {
            Self::Text(text) => text
                .split(',')
                .map(|item| item.trim_matches(' ').to_owned())
                .collect(),
            Self::List(items) => items.clone(),
        }
    }

    /// The value as TOML of the setting's kind, for plans and
    /// `resolved.toml`; `None` when it does not have that kind.
    #[must_use]
    pub fn to_toml(&self, kind: Kind) -> Option<::toml::Value> {
        use ::toml::Value;
        let text = self.text();
        Some(match kind {
            Kind::Text => Value::String(text?.to_owned()),
            Kind::Integer => Value::Integer(text?.parse().ok()?),
            Kind::Float => Value::Float(text?.parse().ok()?),
            Kind::Bool => Value::Boolean(text?.parse().ok()?),
            Kind::List => Value::Array(self.items().into_iter().map(Value::String).collect()),
        })
    }
}

/// Where a resolved value came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Origin {
    /// A command-line flag.
    Cli,
    /// The named environment variable.
    Env(String),
    /// The named TOML file.
    Toml(String),
    /// The named methodology profile.
    Profile(String),
    /// The setting's default, or a value derived when the run is built.
    Default,
}

impl fmt::Display for Origin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cli => f.write_str("cli"),
            Self::Env(name) => write!(f, "env:{name}"),
            Self::Toml(file) => write!(f, "toml:{file}"),
            Self::Profile(name) => write!(f, "profile:{name}"),
            Self::Default => f.write_str("default"),
        }
    }
}

/// One source of settings.
pub trait Layer {
    /// The raw value this layer holds for `setting`.
    fn get(&self, setting: &Setting) -> Option<Raw>;

    /// The origin reported for a value this layer supplied for `setting`.
    fn origin(&self, setting: &Setting) -> Origin;
}

/// The defaults declared in the settings table.
#[derive(Debug, Clone, Copy, Default)]
pub struct Defaults;

impl Layer for Defaults {
    fn get(&self, setting: &Setting) -> Option<Raw> {
        setting.default().map(|value| Raw::Text(value.to_owned()))
    }

    fn origin(&self, _setting: &Setting) -> Origin {
        Origin::Default
    }
}
