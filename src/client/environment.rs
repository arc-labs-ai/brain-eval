//! The environment variables the client layer reads: provider keys, admin
//! plane coordinates and the variables a Docker-managed server inherits.

use std::ffi::OsString;
use std::fmt;
use std::sync::Arc;

type Reader = dyn Fn(&str) -> Option<OsString> + Send + Sync;

/// A read-only view of environment variables, passed to every client
/// constructor that takes a value from the environment.
#[derive(Clone)]
pub struct Environment {
    read: Arc<Reader>,
}

impl Environment {
    /// The variables `read` returns.
    pub fn new(read: impl Fn(&str) -> Option<OsString> + Send + Sync + 'static) -> Self {
        Self {
            read: Arc::new(read),
        }
    }

    /// No variable is set.
    #[must_use]
    pub fn empty() -> Self {
        Self::new(|_| None)
    }

    /// The variables `values` names; every other variable is unset.
    #[must_use]
    pub fn from_pairs(values: &[(&str, &str)]) -> Self {
        let values: Vec<(String, OsString)> = values
            .iter()
            .map(|(name, value)| ((*name).to_owned(), OsString::from(*value)))
            .collect();
        Self::new(move |name| {
            values
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, value)| value.clone())
        })
    }

    /// The raw value of `name`.
    #[must_use]
    pub fn var_os(&self, name: &str) -> Option<OsString> {
        (self.read)(name)
    }

    /// The value of `name`, or `Err` holding the raw value when it is not
    /// UTF-8; `Ok(None)` when unset.
    ///
    /// # Errors
    /// Returns the raw value when it is not UTF-8.
    pub fn var_utf8(&self, name: &str) -> Result<Option<String>, OsString> {
        self.var_os(name).map(OsString::into_string).transpose()
    }

    /// The value of `name` when it is set and UTF-8.
    #[must_use]
    pub fn var(&self, name: &str) -> Option<String> {
        self.var_utf8(name).ok().flatten()
    }
}

impl fmt::Debug for Environment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Environment")
    }
}
