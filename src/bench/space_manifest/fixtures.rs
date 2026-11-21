//! Shared fixtures for this module's tests.

use super::{CorpusFingerprint, CorpusSelector, SpaceManifest};
use crate::bench::report::shape::DatasetBundle;

pub(super) fn bundle(path: &str, sha: &str) -> DatasetBundle {
    DatasetBundle {
        path: path.to_owned(),
        size_bytes: 128,
        sha256: sha.to_owned(),
    }
}

pub(super) fn fingerprint() -> CorpusFingerprint {
    CorpusFingerprint::new(
        "locomo",
        "eval",
        &[bundle("locomo/locomo10.json", "aa")],
        &CorpusSelector::default(),
        199,
        1,
    )
}

pub(super) fn manifest() -> SpaceManifest {
    let mut m = SpaceManifest::new("locomo", "127.0.0.1:9090").with_corpus(fingerprint());
    m.record("conv-26", [7u8; 16]);
    m
}

/// Unique per-test path: these run in parallel in one process.
pub(super) fn temp_path(label: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "brain_eval_spaces_{}_{}.json",
        std::process::id(),
        label
    ))
}
