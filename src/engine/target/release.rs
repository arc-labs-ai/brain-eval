//! The spaces a run created, and their deletion when the run ends.
//!
//! A fresh corpus is scratch: once the run's reports are written, every
//! space it created is deleted, unless the corpus is recorded for later runs
//! or the operator keeps it. Deletion is best effort and space by space; a
//! space that could not be deleted is named with the reason, never hidden.

use std::sync::{Arc, Mutex};

use crate::client::harness::CheckedService;

use super::TargetSource;

/// A space this run created, and the route that deletes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CreatedSpace {
    /// Created through the service delegation; deleted through it.
    Delegated {
        /// The delegated selector.
        selector: String,
    },
    /// Created by the dashboard gateway; deleted through it.
    Product {
        /// The gateway space name.
        slug: String,
        /// The delegated selector the gateway returned.
        selector: String,
    },
}

impl CreatedSpace {
    /// The delegated selector of the space.
    #[must_use]
    pub fn selector(&self) -> &str {
        match self {
            Self::Delegated { selector } | Self::Product { selector, .. } => selector,
        }
    }
}

/// Every space a run created, shared by all of its passes.
#[derive(Clone, Default)]
pub struct CreatedSpaces {
    spaces: Arc<Mutex<Vec<CreatedSpace>>>,
}

impl CreatedSpaces {
    /// Record a created space once, however often its conversation reopens it.
    pub fn record(&self, space: CreatedSpace) {
        let mut spaces = self
            .spaces
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if !spaces
            .iter()
            .any(|known| known.selector() == space.selector())
        {
            spaces.push(space);
        }
    }

    /// Hand over the recorded spaces, leaving none recorded.
    #[must_use]
    pub fn take(&self) -> Vec<CreatedSpace> {
        std::mem::take(
            &mut *self
                .spaces
                .lock()
                .unwrap_or_else(|poison| poison.into_inner()),
        )
    }
}

/// What deleting a run's spaces achieved.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct SpaceRelease {
    /// Selectors of the spaces deleted.
    pub deleted: Vec<String>,
    /// Selectors of the spaces left in place, with why.
    pub failed: Vec<(String, String)>,
}

impl SpaceRelease {
    /// One line per space, deleted or not.
    #[must_use]
    pub fn lines(&self) -> Vec<String> {
        self.deleted
            .iter()
            .map(|selector| format!("eval: deleted space {selector}"))
            .chain(self.failed.iter().map(|(selector, reason)| {
                format!("eval: could not delete space {selector}: {reason}")
            }))
            .collect()
    }
}

/// Delete `spaces`, each through the route that created it.
pub async fn release_spaces(
    target: &TargetSource,
    service: &CheckedService,
    spaces: Vec<CreatedSpace>,
) -> SpaceRelease {
    let mut release = SpaceRelease::default();
    for space in spaces {
        let outcome = match &space {
            CreatedSpace::Delegated { selector } => delete_delegated(service, selector).await,
            CreatedSpace::Product { slug, .. } => match target {
                TargetSource::Fresh(fresh) => fresh.delete_product_space(slug).await,
                _ => Err("the run's target has no dashboard provisioner".to_owned()),
            },
        };
        let selector = space.selector().to_owned();
        match outcome {
            Ok(()) => release.deleted.push(selector),
            Err(reason) => release.failed.push((selector, reason)),
        }
    }
    release
}

async fn delete_delegated(service: &CheckedService, selector: &str) -> Result<(), String> {
    let harness = service
        .connect_conversation(selector.to_owned())
        .await
        .map_err(|error| error.to_string())?;
    let deleted = harness
        .delete_space()
        .await
        .map_err(|error| error.to_string());
    let closed = harness.close().await.map_err(|error| error.to_string());
    deleted.and(closed).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn delegated(selector: &str) -> CreatedSpace {
        CreatedSpace::Delegated {
            selector: selector.to_owned(),
        }
    }

    /// A conversation reopened on resume records its space once, and the
    /// recorded spaces are handed over exactly once.
    #[test]
    fn a_created_space_is_recorded_once_and_handed_over_once() {
        let spaces = CreatedSpaces::default();
        let pass = spaces.clone();
        spaces.record(delegated("eval:run:1:0"));
        pass.record(delegated("eval:run:1:0"));
        pass.record(CreatedSpace::Product {
            slug: "eval-locomo-conv-42-run".to_owned(),
            selector: "019bbaee-53f0-7f58-abc3-aba9a9bcaa76".to_owned(),
        });
        let taken = spaces.take();
        assert_eq!(taken.len(), 2);
        assert_eq!(taken[1].selector(), "019bbaee-53f0-7f58-abc3-aba9a9bcaa76");
        assert!(pass.take().is_empty());
    }

    /// Every space is accounted for: deleted, or left in place with why.
    #[test]
    fn a_release_names_every_space_deleted_or_left() {
        let release = SpaceRelease {
            deleted: vec!["eval:run:1:0".to_owned()],
            failed: vec![(
                "eval:run:1:1".to_owned(),
                "product space deletion returned HTTP 403".to_owned(),
            )],
        };
        assert_eq!(
            release.lines(),
            [
                "eval: deleted space eval:run:1:0",
                "eval: could not delete space eval:run:1:1: product space deletion returned HTTP 403",
            ]
        );
    }
}
