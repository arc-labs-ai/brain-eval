//! A recorded corpus's manifest, and the namespace LLM credential every
//! write needs.
//!
//! A replaying run takes its spaces from a recorded manifest, which is
//! reusable only while it names the corpus this run describes; a recording
//! run lands a manifest that says so. Brain refuses every write in a
//! namespace with no LLM credential, and the run stops on the first such
//! refusal.

use std::path::PathBuf;

use super::manifest_publication::{ManifestPublisher, PublicationReceipt};

use crate::bench::core::benchmark::EvalError;
use crate::bench::space_manifest::{CorpusFingerprint, SpaceManifest};
use crate::client::harness::HarnessError;

/// Load a delegated snapshot and verify its corpus before opening workers.
pub async fn load_delegated_manifest(
    path: PathBuf,
    corpus: CorpusFingerprint,
) -> Result<SpaceManifest, EvalError> {
    let span = tracing::Span::current();
    tokio::task::spawn_blocking(move || {
        span.in_scope(|| {
            let manifest = SpaceManifest::load_delegated(&path, &corpus.namespace)?;
            manifest
                .verify_for(&corpus)
                .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
            Ok::<_, std::io::Error>(manifest)
        })
    })
    .await
    .map_err(std::io::Error::other)?
    .map_err(EvalError::Io)
}

/// Publish an owned snapshot off the async worker, failing on uncertain completion.
///
/// An IO or join error can occur after rename: a new snapshot may already be
/// visible without confirmed durability. The original cause remains available.
pub async fn save_space_manifest(
    publisher: &ManifestPublisher,
    manifest: SpaceManifest,
    path: PathBuf,
) -> Result<PublicationReceipt, EvalError> {
    publisher
        .publish(manifest, path)
        .await
        .map_err(|error| EvalError::Io(error.into_io()))
}

/// The run's refusal when Brain refuses a write for want of the
/// namespace's LLM credential.
pub fn delegated_credential_refusal(namespace: &str) -> EvalError {
    EvalError::NotAResult(format!(
        "Brain refused ENCODE because namespace '{namespace}' has no LLM credential. Ask the Brain operator to provision the namespace LLM credential before running Eval."
    ))
}

/// Whether Brain refused for want of the namespace's LLM credential.
pub fn is_missing_llm_credential(error: &HarnessError) -> bool {
    matches!(error, HarnessError::Sdk(error) if error.is_llm_credential_missing())
}

/// Landing the manifest that describes a recorded corpus: an ingesting run
/// whose manifest did not land leaves a corpus nothing can address.
#[cfg(test)]
mod reused_corpus_tests {
    use super::*;
    use crate::bench::report::shape::DatasetBundle;
    use crate::bench::space_manifest::CorpusSelector;
    use std::path::Path;

    fn bundle(sha: &str) -> DatasetBundle {
        DatasetBundle {
            path: "locomo/locomo10.json".to_owned(),
            size_bytes: 128,
            sha256: sha.to_owned(),
        }
    }

    /// The corpus of an ingest of every LoCoMo question into `namespace`.
    fn corpus(namespace: &str) -> CorpusFingerprint {
        CorpusFingerprint::new(
            "locomo",
            namespace,
            &[bundle("aa")],
            &CorpusSelector::default(),
            199,
            1,
        )
    }

    /// A manifest written by an ingest of that corpus.
    fn manifest_for(namespace: &str) -> SpaceManifest {
        let mut m = SpaceManifest::new("127.0.0.1:9090", corpus(namespace));
        m.record("conv-26", [7u8; 16]);
        m
    }

    struct OwnedManifestPath(PathBuf);

    impl std::ops::Deref for OwnedManifestPath {
        type Target = PathBuf;
        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }

    impl AsRef<Path> for OwnedManifestPath {
        fn as_ref(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for OwnedManifestPath {
        fn drop(&mut self) {
            if let Some(parent) = self.0.parent() {
                let _ = std::fs::remove_dir_all(parent);
            }
        }
    }

    fn temp_path(label: &str) -> OwnedManifestPath {
        let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join(".work/scratchpad/080-brain-eval-pr-14-integration/runner-manifest-tests")
            .join(format!("{label}-{}", uuid::Uuid::now_v7()));
        std::fs::create_dir_all(&directory).unwrap();
        OwnedManifestPath(directory.join("manifest.json"))
    }

    /// A failed publication refuses the run and retains its filesystem cause.
    #[tokio::test(flavor = "current_thread")]
    async fn a_save_that_does_not_land_fails_the_run() {
        let target = temp_path("clobber");
        manifest_for("eval").save(&target).expect("first save");

        let err = save_space_manifest(
            &ManifestPublisher::new(),
            manifest_for("eval-2"),
            target.to_path_buf(),
        )
        .await
        .unwrap_err();
        let msg = format!("{err}");
        assert!(matches!(err, EvalError::Io(_)), "{msg}");
        assert!(msg.contains("different corpus"), "{msg}");
        assert!(msg.contains(&target.display().to_string()), "{msg}");

        // The corpus already on disk survives, which is why the refusal is
        // the right behaviour rather than a last-writer-wins overwrite.
        let kept = SpaceManifest::load(&target).expect("load");
        assert_eq!(kept.space_for("conv-26"), Some([7u8; 16]));
        let _ = std::fs::remove_file(&target);
    }

    /// An unwritable location is the plain filesystem case, and it must fail
    /// the run too rather than leaving the corpus unaddressable.
    #[tokio::test(flavor = "current_thread")]
    async fn an_unwritable_manifest_path_fails_the_run() {
        let blocker = temp_path("blocker");
        std::fs::write(&blocker, b"not a directory").expect("write blocker");
        let under_a_file = blocker.join("spaces.json");
        let err = save_space_manifest(
            &ManifestPublisher::new(),
            manifest_for("eval"),
            under_a_file,
        )
        .await
        .unwrap_err();
        let msg = format!("{err}");
        assert!(matches!(err, EvalError::Io(_)), "{msg}");
        assert!(msg.contains("space manifest"), "{msg}");
        let _ = std::fs::remove_file(&blocker);
    }

    /// A successful publication carries the required corpus identity.
    #[tokio::test(flavor = "current_thread")]
    async fn the_runner_attaches_a_fingerprint_before_saving() {
        let target = temp_path("fingerprinted");
        save_space_manifest(
            &ManifestPublisher::new(),
            manifest_for("eval"),
            target.to_path_buf(),
        )
        .await
        .expect("save");
        let loaded = SpaceManifest::load(&target).expect("load");
        assert_eq!(loaded.corpus, corpus("eval"));
        let _ = std::fs::remove_file(&target);
    }

    /// A read-only run records `write.drain = null` and zero writes of its
    /// own, so the only route for the ingesting run's caveats is the
    /// manifest. The runner prints these; the check here is that a corpus
    /// with an unattested ingest produces them at all.
    #[test]
    fn an_unattested_corpus_carries_caveats_into_a_reusing_run() {
        let m = manifest_for("eval");
        let caveats = m.reuse_caveats();
        assert!(
            caveats.iter().any(|c| c.contains("no drain verdict")),
            "{caveats:?}"
        );
        assert!(
            caveats.iter().any(|c| c.contains("no recorded ingest")),
            "{caveats:?}"
        );
    }
}

#[cfg(test)]
mod ingest_failure_tests {
    use super::is_missing_llm_credential;
    use crate::client::harness::HarnessError;
    use brain_db_sdk::wire::types::{ErrorCategoryWire, ErrorCodeWire, ErrorResponse};
    use brain_db_sdk::BrainError;

    fn sdk_error(code: ErrorCodeWire) -> HarnessError {
        HarnessError::Sdk(BrainError::from_server(ErrorResponse {
            code,
            category: ErrorCategoryWire::Conflict,
            message: "test failure".to_owned(),
            details: None,
            retry_after_ms: None,
        }))
    }

    #[test]
    fn only_missing_credential_is_fatal() {
        assert!(is_missing_llm_credential(&sdk_error(
            ErrorCodeWire::LlmCredentialMissing
        )));
        assert!(!is_missing_llm_credential(&sdk_error(
            ErrorCodeWire::Internal
        )));
        assert!(!is_missing_llm_credential(&HarnessError::Sdk(
            BrainError::Closed
        )));
    }
}
