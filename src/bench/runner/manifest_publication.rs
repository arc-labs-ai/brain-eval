//! Bounded execution of synchronous manifest publication and verified reuse.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use tokio::sync::{Semaphore, TryAcquireError};
use tokio::task::JoinError;

use crate::bench::space_manifest::{CorpusFingerprint, CorpusMismatch, SpaceManifest};

/// One queued-or-running manifest job per runner family, with fail-fast admission.
#[derive(Clone)]
pub struct ManifestPublisher {
    permits: Arc<Semaphore>,
}

/// A completed durable publication; the manifest itself stays on the worker.
#[derive(Debug)]
pub struct PublicationReceipt {
    path: PathBuf,
    spaces: usize,
}

impl PublicationReceipt {
    /// Destination whose transaction completed successfully.
    pub fn path(&self) -> &Path {
        &self.path
    }
    /// Number of conversation spaces recorded by the published snapshot.
    pub const fn spaces(&self) -> usize {
        self.spaces
    }
}

/// A publication refusal retains its original executor or filesystem cause.
#[derive(Debug, thiserror::Error)]
pub enum PublicationFailure {
    /// The runner family's one publication slot is occupied; no job was queued.
    #[error("space manifest publication is busy; no transaction was queued")]
    Busy {
        /// Admission refused before submitting blocking work.
        #[source]
        source: TryAcquireError,
    },
    /// A failed filesystem transaction may already have installed its snapshot.
    #[error("space manifest publication to {} failed: {source}. A new snapshot may already be visible; durability is unconfirmed", path.display())]
    Filesystem {
        /// Destination attempted by the synchronous transaction.
        path: PathBuf,
        /// The original filesystem refusal or synchronization error.
        #[source]
        source: io::Error,
    },
    /// The job could not be joined; its completion must not be assumed.
    #[error("space manifest publication job failed: {source}. A new snapshot may already be visible; completion and durability are unconfirmed")]
    Join {
        /// Original task cancellation or panic cause.
        #[source]
        source: JoinError,
    },
}

impl PublicationFailure {
    /// Preserve typed causes inside the core's dependency-neutral IO envelope.
    pub fn into_io(self) -> io::Error {
        let kind = match &self {
            Self::Busy { .. } => io::ErrorKind::WouldBlock,
            Self::Filesystem { source, .. } => source.kind(),
            Self::Join { .. } => io::ErrorKind::Other,
        };
        io::Error::new(kind, self)
    }
}

/// Admission or execution failure shared by both manifest operations.
#[derive(Debug, thiserror::Error)]
pub enum ManifestJobFailure {
    /// The runner family's slot is occupied.
    #[error("the manifest slot is busy; no job was queued")]
    Busy(#[source] TryAcquireError),
    /// A submitted job could not be joined.
    #[error("blocking manifest job could not be joined: {0}")]
    Join(#[source] JoinError),
}

impl From<ManifestJobFailure> for PublicationFailure {
    fn from(failure: ManifestJobFailure) -> Self {
        match failure {
            ManifestJobFailure::Busy(source) => Self::Busy { source },
            ManifestJobFailure::Join(source) => Self::Join { source },
        }
    }
}

/// A read-only manifest refusal with its original cause.
#[derive(Debug, thiserror::Error)]
pub enum ReuseFailure {
    /// The worker could not run the load to completion.
    #[error("read-only space manifest: {0}")]
    Job(#[from] ManifestJobFailure),
    /// The source could not be opened, decoded or validated.
    #[error("read-only space manifest {}: {source}", path.display())]
    Load {
        /// The configured source path.
        path: PathBuf,
        /// The original load or validation error.
        #[source]
        source: io::Error,
    },
    /// The loaded snapshot does not answer the requested corpus.
    #[error("read-only space manifest {}: {source}. Re-ingest this corpus with BRAIN_EVAL_PERSIST_SPACES=<new path>, or point BRAIN_EVAL_READ_ONLY_SPACES at its matching manifest; retain the existing corpus record.", path.display())]
    Corpus {
        /// The configured source path.
        path: PathBuf,
        /// The typed fingerprint refusal.
        #[source]
        source: CorpusMismatch,
    },
}

impl ReuseFailure {
    /// Preserve the typed refusal in the core's I/O envelope.
    pub fn into_io(self) -> io::Error {
        let kind = match &self {
            Self::Job(ManifestJobFailure::Busy(_)) => io::ErrorKind::WouldBlock,
            Self::Job(ManifestJobFailure::Join(_)) => io::ErrorKind::Other,
            Self::Load { source, .. } => source.kind(),
            Self::Corpus { .. } => io::ErrorKind::InvalidData,
        };
        io::Error::new(kind, self)
    }
}

impl Default for ManifestPublisher {
    fn default() -> Self {
        Self::new()
    }
}

impl ManifestPublisher {
    /// Resolve the manifest job budget once for a parent and its sub-runners.
    pub fn new() -> Self {
        Self {
            permits: Arc::new(Semaphore::new(1)),
        }
    }

    /// Move the complete transaction off the async worker without cloning its manifest.
    pub async fn publish(
        &self,
        manifest: SpaceManifest,
        path: PathBuf,
    ) -> Result<PublicationReceipt, PublicationFailure> {
        self.run_job(move || {
            let spaces = manifest.len();
            match manifest.save(&path) {
                Ok(()) => Ok(PublicationReceipt { path, spaces }),
                Err(source) => Err(PublicationFailure::Filesystem { path, source }),
            }
        })
        .await?
    }

    /// Load and verify the requested corpus under one owned blocking job.
    pub async fn load_verified(
        &self,
        path: PathBuf,
        corpus: CorpusFingerprint,
    ) -> Result<SpaceManifest, ReuseFailure> {
        self.run_job(move || {
            let manifest = match SpaceManifest::load(&path) {
                Ok(manifest) => manifest,
                Err(source) => return Err(ReuseFailure::Load { path, source }),
            };
            match manifest.verify_for(&corpus) {
                Ok(()) => Ok(manifest),
                Err(source) => Err(ReuseFailure::Corpus { path, source }),
            }
        })
        .await?
    }

    async fn run_job<F, T>(&self, job: F) -> Result<T, ManifestJobFailure>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        let permit = Arc::clone(&self.permits)
            .try_acquire_owned()
            .map_err(ManifestJobFailure::Busy)?;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            job()
        })
        .await
        .map_err(ManifestJobFailure::Join)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;
    use tokio::sync::oneshot;

    const TEST_BOUND: Duration = Duration::from_secs(5);

    #[tokio::test(flavor = "current_thread")]
    async fn held_job_allows_runtime_heartbeat_and_second_admission_is_not_queued() {
        let publisher = ManifestPublisher::new();
        let executor_thread = std::thread::current().id();
        let (entered, ready) = oneshot::channel();
        let (release, held) = mpsc::sync_channel(1);
        let worker = publisher.clone();
        let running = tokio::spawn(async move {
            worker
                .run_job(move || {
                    entered.send(std::thread::current().id()).unwrap();
                    held.recv_timeout(TEST_BOUND)
                        .expect("bounded worker release");
                    7
                })
                .await
        });
        let thread = tokio::time::timeout(TEST_BOUND, ready)
            .await
            .unwrap()
            .unwrap();
        assert_ne!(thread, executor_thread);
        assert_eq!(
            tokio::spawn(async { 11 }).await.unwrap(),
            11,
            "runtime heartbeat before release"
        );
        let invoked = Arc::new(AtomicBool::new(false));
        let second_invoked = Arc::clone(&invoked);
        let refusal = publisher
            .run_job(move || {
                second_invoked.store(true, Ordering::SeqCst);
            })
            .await
            .unwrap_err();
        assert!(matches!(refusal, ManifestJobFailure::Busy(_)));
        assert!(!invoked.load(Ordering::SeqCst));
        release.send(()).unwrap();
        assert_eq!(running.await.unwrap().unwrap(), 7);
        assert_eq!(publisher.run_job(|| 13).await.unwrap(), 13);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cancelling_waiter_keeps_slot_until_the_blocking_job_releases_it() {
        let publisher = ManifestPublisher::new();
        let (entered, ready) = oneshot::channel();
        let (release, held) = mpsc::sync_channel(1);
        let worker = publisher.clone();
        let waiting = tokio::spawn(async move {
            worker
                .run_job(move || {
                    entered.send(()).unwrap();
                    held.recv_timeout(TEST_BOUND)
                        .expect("bounded cancelled-job release");
                })
                .await
        });
        tokio::time::timeout(TEST_BOUND, ready)
            .await
            .unwrap()
            .unwrap();
        waiting.abort();
        assert!(waiting.await.unwrap_err().is_cancelled());
        assert!(matches!(
            publisher.run_job(|| ()).await,
            Err(ManifestJobFailure::Busy(_))
        ));
        release.send(()).unwrap();
        let idle = tokio::time::timeout(TEST_BOUND, Arc::clone(&publisher.permits).acquire_owned())
            .await
            .unwrap()
            .unwrap();
        drop(idle);
        assert!(publisher.run_job(|| ()).await.is_ok());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn filesystem_error_preserves_kind_cause_and_visibility_uncertainty() {
        let publisher = ManifestPublisher::new();
        let failure = publisher
            .run_job(|| {
                Err::<(), _>(PublicationFailure::Filesystem {
                    path: PathBuf::from("snapshot.json"),
                    source: io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "directory sync refused",
                    ),
                })
            })
            .await
            .unwrap()
            .unwrap_err();
        let io = failure.into_io();
        assert_eq!(io.kind(), io::ErrorKind::PermissionDenied);
        let original = io
            .get_ref()
            .unwrap()
            .downcast_ref::<PublicationFailure>()
            .unwrap();
        assert!(
            matches!(original, PublicationFailure::Filesystem { source, .. } if source.kind() == io::ErrorKind::PermissionDenied)
        );
        assert!(io
            .to_string()
            .contains("new snapshot may already be visible"));
        assert!(publisher.run_job(|| ()).await.is_ok());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn panic_join_retains_typed_cause_and_releases_capacity() {
        let publisher = ManifestPublisher::new();
        let failure = publisher
            .run_job::<_, ()>(|| panic!("controlled publication panic"))
            .await
            .unwrap_err();
        let failure = PublicationFailure::from(failure);
        assert!(matches!(&failure, PublicationFailure::Join { source } if source.is_panic()));
        let io = failure.into_io();
        assert_eq!(io.kind(), io::ErrorKind::Other);
        assert!(
            matches!(io.get_ref().unwrap().downcast_ref::<PublicationFailure>(), Some(PublicationFailure::Join { source }) if source.is_panic())
        );
        assert!(publisher.run_job(|| ()).await.is_ok());
    }
}
