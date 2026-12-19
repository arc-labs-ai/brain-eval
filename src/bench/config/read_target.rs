//! What a read-only run reads instead of ingesting: an operator-named
//! namespace, space, or both, written `namespace=<ns>;space=<space>`.

use std::fmt;

/// An already-ingested corpus a run reads without ingesting or settling.
///
/// Holds at least one of a namespace and a space. A space alone is read in
/// the run's namespace; a namespace alone makes each selected conversation
/// read the eval space this harness recorded for it there. A space is a
/// delegated selector, a dashboard space name or a dashboard space id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadTarget {
    namespace: Option<String>,
    space: Option<String>,
}

/// Why a read target was refused.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum ReadTargetError {
    /// The target names neither a namespace nor a space.
    #[error("requires namespace=<ns>, space=<space>, or namespace=<ns>;space=<space>")]
    Empty,
    /// A part is not `namespace=` or `space=`.
    #[error("accepts only namespace=<ns> and space=<space> parts")]
    UnknownPart,
    /// A part appears twice.
    #[error("names {0} more than once")]
    Duplicate(&'static str),
    /// A part has no value.
    #[error("requires a value for {0}")]
    Blank(&'static str),
}

impl ReadTarget {
    /// Parse `namespace=<ns>`, `space=<space>` or both, separated by `;`.
    ///
    /// # Errors
    /// Refuses an empty target, an unknown, repeated or blank part.
    pub fn parse(text: &str) -> Result<Self, ReadTargetError> {
        let mut target = Self {
            namespace: None,
            space: None,
        };
        for part in text
            .split(';')
            .map(str::trim)
            .filter(|part| !part.is_empty())
        {
            let (key, value) = part.split_once('=').ok_or(ReadTargetError::UnknownPart)?;
            let (name, slot) = match key.trim() {
                "namespace" => ("namespace", &mut target.namespace),
                "space" => ("space", &mut target.space),
                _ => return Err(ReadTargetError::UnknownPart),
            };
            if slot.is_some() {
                return Err(ReadTargetError::Duplicate(name));
            }
            let value = value.trim();
            if value.is_empty() {
                return Err(ReadTargetError::Blank(name));
            }
            *slot = Some(value.to_owned());
        }
        if target.namespace.is_none() && target.space.is_none() {
            return Err(ReadTargetError::Empty);
        }
        Ok(target)
    }

    /// The namespace the target names, if any.
    #[must_use]
    pub fn namespace(&self) -> Option<&str> {
        self.namespace.as_deref()
    }

    /// The space the target names, if any.
    #[must_use]
    pub fn space(&self) -> Option<&str> {
        self.space.as_deref()
    }
}

impl fmt::Display for ReadTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (&self.namespace, &self.space) {
            (Some(namespace), Some(space)) => write!(f, "namespace={namespace};space={space}"),
            (Some(namespace), None) => write!(f, "namespace={namespace}"),
            (None, Some(space)) => write!(f, "space={space}"),
            (None, None) => Ok(()),
        }
    }
}

impl serde::Serialize for ReadTarget {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}
