//! Validated names a run refers to: environment variables holding secrets,
//! Brain namespaces and spaces, and manifest files.

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

/// Why a name was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum NameError {
    /// Not a portable environment variable name.
    #[error("requires an environment variable name")]
    KeyEnv,
    /// Not a delegated Brain namespace.
    #[error("requires a namespace of at most 64 lowercase letters, digits, '_' or '-', starting with a letter or digit")]
    Namespace,
    /// Empty, or holds a '/', whitespace or a control character.
    #[error("requires a space name without '/', whitespace or control characters")]
    Space,
    /// Does not end in a file name.
    #[error("requires a manifest file path")]
    ManifestPath,
}

/// The name of the environment variable that holds a secret.
///
/// The run carries only the name; the value is bound once by the
/// configuration's secret binder and never enters a plan or report.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct KeyEnv(String);

impl KeyEnv {
    /// The variable name.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl FromStr for KeyEnv {
    type Err = NameError;

    /// Accepts `[A-Za-z_][A-Za-z0-9_]*`.
    fn from_str(name: &str) -> Result<Self, Self::Err> {
        let mut bytes = name.bytes();
        let head = bytes
            .next()
            .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_');
        if !head || !bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_') {
            return Err(NameError::KeyEnv);
        }
        Ok(Self(name.to_owned()))
    }
}

impl fmt::Display for KeyEnv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A Brain namespace the run's service delegation acts in.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Namespace(String);

impl Namespace {
    /// The namespace name.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl FromStr for Namespace {
    type Err = NameError;

    /// Accepts at most 64 bytes of `[a-z0-9_-]` starting with `[a-z0-9]`.
    fn from_str(name: &str) -> Result<Self, Self::Err> {
        let initial = |byte: u8| byte.is_ascii_lowercase() || byte.is_ascii_digit();
        let mut bytes = name.bytes();
        if name.len() > 64
            || !bytes.next().is_some_and(initial)
            || !bytes.all(|byte| initial(byte) || matches!(byte, b'_' | b'-'))
        {
            return Err(NameError::Namespace);
        }
        Ok(Self(name.to_owned()))
    }
}

impl fmt::Display for Namespace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A space inside a namespace: a dashboard space name or id, or a delegated
/// selector.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SpaceName(String);

impl SpaceName {
    /// The space name as given.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl FromStr for SpaceName {
    type Err = NameError;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        if name.is_empty()
            || name
                .chars()
                .any(|ch| ch == '/' || ch.is_whitespace() || ch.is_control())
        {
            return Err(NameError::Space);
        }
        Ok(Self(name.to_owned()))
    }
}

impl fmt::Display for SpaceName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A file that records, or is read as, the conversation → space map of an
/// ingested corpus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestPath(PathBuf);

impl ManifestPath {
    /// The manifest file path.
    #[must_use]
    pub fn as_path(&self) -> &Path {
        &self.0
    }
}

impl FromStr for ManifestPath {
    type Err = NameError;

    /// Refuses a path whose last component is empty, `.` or `..`.
    fn from_str(path: &str) -> Result<Self, Self::Err> {
        if matches!(path.rsplit('/').next(), Some("" | "." | ".."))
            || Path::new(path).file_name().is_none()
        {
            return Err(NameError::ManifestPath);
        }
        Ok(Self(PathBuf::from(path)))
    }
}

#[cfg(test)]
mod tests;
