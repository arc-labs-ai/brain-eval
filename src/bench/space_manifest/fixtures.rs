//! Shared fixtures for this module's tests.

use super::{CorpusFingerprint, CorpusSelector, SpaceManifest};
use crate::bench::report::shape::DatasetBundle;

pub fn bundle(path: &str, sha: &str) -> DatasetBundle {
    DatasetBundle {
        path: path.to_owned(),
        size_bytes: 128,
        sha256: sha.to_owned(),
    }
}

pub fn fingerprint() -> CorpusFingerprint {
    CorpusFingerprint::new(
        "locomo",
        "eval",
        &[bundle("locomo/locomo10.json", "aa")],
        &CorpusSelector::default(),
        199,
        1,
    )
}

pub fn manifest() -> SpaceManifest {
    let mut m = SpaceManifest::new("locomo", "127.0.0.1:9090").with_corpus(fingerprint());
    m.record("conv-26", [7u8; 16]);
    m
}

/// Owned task-scratch directory, including persistent lock sidecars.
pub struct FixturePath {
    path: std::path::PathBuf,
}

impl std::ops::Deref for FixturePath {
    type Target = std::path::Path;
    fn deref(&self) -> &Self::Target {
        &self.path
    }
}

impl AsRef<std::path::Path> for FixturePath {
    fn as_ref(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for FixturePath {
    fn drop(&mut self) {
        if let Some(parent) = self.path.parent() {
            let _ = std::fs::remove_dir_all(parent);
        }
    }
}

pub fn temp_path(label: &str) -> FixturePath {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join(".work/scratchpad/080-brain-eval-pr-14-integration/manifest-unit-tests")
        .join(format!("{label}-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&root).unwrap();
    FixturePath {
        path: root.join("manifest.json"),
    }
}
