//! The spaces a run created, and their deletion when the run ends.
//!
//! A fresh corpus is scratch: once the run's reports are written, every
//! space it created is deleted, unless the corpus is recorded for later runs
//! or the operator keeps it. Deletion is space by space, each retried with a
//! fresh connection and backoff, so a server that restarted under the run
//! still has its spaces deleted. A space that could not be deleted is named
//! with the reason, never hidden, and stays recorded in the run's journal
//! for `brain-eval cleanup`.

use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::client::harness::CheckedService;
use crate::run::{Event, Journal, RunId};

use super::TargetSource;

pub use crate::run::CreatedSpace;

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

/// How often, and how far apart, a space's deletion is attempted.
#[derive(Debug, Clone, Copy)]
pub struct DeleteRetry {
    attempts: u32,
    first_backoff: Duration,
}

impl DeleteRetry {
    /// Five attempts over about fifteen seconds: long enough for a server
    /// that crashed under the run to come back.
    pub const RUN_END: Self = Self {
        attempts: 5,
        first_backoff: Duration::from_secs(1),
    };

    /// `attempts` tries (at least one), waiting `first_backoff` after the
    /// first failure and doubling after each later one.
    #[must_use]
    pub fn new(attempts: u32, first_backoff: Duration) -> Self {
        Self {
            attempts: attempts.max(1),
            first_backoff,
        }
    }

    /// Run `attempt` until it succeeds or the attempts run out. The error
    /// is the last attempt's, with how many attempts were made.
    async fn run<F, Fut>(self, mut attempt: F) -> Result<(), String>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<(), String>>,
    {
        let mut backoff = self.first_backoff;
        let mut made = 0;
        loop {
            made += 1;
            match attempt().await {
                Ok(()) => return Ok(()),
                Err(reason) if made >= self.attempts => {
                    return Err(format!("{reason} (after {made} attempts)"));
                }
                Err(_) => {
                    tokio::time::sleep(backoff).await;
                    backoff = backoff.saturating_mul(2);
                }
            }
        }
    }
}

/// What deleting a run's spaces achieved.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct SpaceRelease {
    /// Selectors of the spaces deleted.
    pub deleted: Vec<String>,
    /// Selectors of the spaces left in place, with why.
    pub failed: Vec<(String, String)>,
    /// The run whose journal recorded the deletions.
    pub run: Option<RunId>,
}

impl SpaceRelease {
    /// One line per space, deleted or not, then how many were left.
    #[must_use]
    pub fn lines(&self) -> Vec<String> {
        let left = (!self.failed.is_empty()).then(|| {
            let run = self
                .run
                .map_or_else(|| "<run-id>".to_owned(), |run| run.to_string());
            format!(
                "eval: {} space(s) left in place; `brain-eval cleanup {run}` deletes them",
                self.failed.len()
            )
        });
        self.deleted
            .iter()
            .map(|selector| format!("eval: deleted space {selector}"))
            .chain(self.failed.iter().map(|(selector, reason)| {
                format!("eval: could not delete space {selector}: {reason}")
            }))
            .chain(left)
            .collect()
    }

    /// Whether every space was deleted.
    #[must_use]
    pub fn complete(&self) -> bool {
        self.failed.is_empty()
    }
}

/// Delete `spaces`, each through the route that created it, retried per
/// `retry`. Each deletion is recorded in `journal`, so the spaces the run
/// still holds are the ones it created and did not record deleting.
pub async fn release_spaces(
    target: &TargetSource,
    service: &CheckedService,
    spaces: Vec<CreatedSpace>,
    journal: Option<&Journal>,
    retry: DeleteRetry,
) -> SpaceRelease {
    release_with(spaces, journal, retry, |space| {
        let space = space.clone();
        async move {
            match &space {
                CreatedSpace::Delegated { selector } => delete_delegated(service, selector).await,
                CreatedSpace::Product { slug, .. } => match target {
                    TargetSource::Fresh(fresh) => fresh.delete_product_space(slug).await,
                    _ => Err("the run's target has no dashboard provisioner".to_owned()),
                },
            }
        }
    })
    .await
}

async fn release_with<F, Fut>(
    spaces: Vec<CreatedSpace>,
    journal: Option<&Journal>,
    retry: DeleteRetry,
    delete: F,
) -> SpaceRelease
where
    F: Fn(&CreatedSpace) -> Fut,
    Fut: Future<Output = Result<(), String>>,
{
    let mut release = SpaceRelease {
        run: journal.map(Journal::run_id),
        ..SpaceRelease::default()
    };
    for space in spaces {
        let outcome = retry.run(|| delete(&space)).await;
        let selector = space.selector().to_owned();
        match outcome {
            Ok(()) => {
                let recorded = match journal {
                    Some(journal) => journal
                        .record(Event::SpaceDeleted {
                            selector: selector.clone(),
                        })
                        .await
                        .map_err(|error| {
                            format!("deleted, but the run journal did not record it: {error}")
                        }),
                    None => Ok(()),
                };
                match recorded {
                    Ok(()) => release.deleted.push(selector),
                    Err(reason) => release.failed.push((selector, reason)),
                }
            }
            Err(reason) => release.failed.push((selector, reason)),
        }
    }
    release
}

/// Delete one delegated space over a fresh connection. A space that is
/// already absent counts as deleted.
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
            run: None,
        };
        assert_eq!(
            release.lines(),
            [
                "eval: deleted space eval:run:1:0",
                "eval: could not delete space eval:run:1:1: product space deletion returned HTTP 403",
                "eval: 1 space(s) left in place; `brain-eval cleanup <run-id>` deletes them",
            ]
        );
        assert!(!release.complete());
    }

    fn quick() -> DeleteRetry {
        DeleteRetry::new(3, Duration::from_millis(1))
    }

    /// A deletion that fails while the server is unreachable is retried over
    /// a fresh attempt and succeeds once the server is back.
    #[tokio::test]
    async fn a_deletion_is_retried_until_the_server_answers() {
        let calls = std::sync::atomic::AtomicU32::new(0);
        let release = release_with(vec![delegated("eval:run:1:0")], None, quick(), |_| {
            let call = calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            async move {
                if call < 2 {
                    Err("Brain service connection failed".to_owned())
                } else {
                    Ok(())
                }
            }
        })
        .await;
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 3);
        assert_eq!(release.deleted, ["eval:run:1:0"]);
        assert!(release.complete());
    }

    /// A space whose every attempt fails is left in place, named with the
    /// last reason and the attempts made; the other spaces are still deleted.
    #[tokio::test]
    async fn a_space_that_cannot_be_deleted_is_reported_left_after_its_attempts() {
        let release = release_with(
            vec![delegated("eval:run:1:0"), delegated("eval:run:1:1")],
            None,
            quick(),
            |space| {
                let down = space.selector() == "eval:run:1:0";
                async move {
                    if down {
                        Err("Brain service connection failed".to_owned())
                    } else {
                        Ok(())
                    }
                }
            },
        )
        .await;
        assert_eq!(release.deleted, ["eval:run:1:1"]);
        assert_eq!(
            release.failed,
            [(
                "eval:run:1:0".to_owned(),
                "Brain service connection failed (after 3 attempts)".to_owned()
            )]
        );
    }
}
