//! Space manifest — the `conversation_key → space_id` map that lets an
//! eval **ingest once and read many times** without re-ingesting.
//!
//! Each benchmark conversation is ingested under its own space id (so a
//! question can only retrieve its own haystack). A normal run mints a
//! fresh space per conversation and throws it away. With
//! `BRAIN_EVAL_PERSIST_SPACES=<path>` the run records each
//! `conversation_key → space_id` here; a later run with
//! `BRAIN_EVAL_READ_ONLY_SPACES=<path>` reconnects to those same spaces,
//! **skips ingest entirely**, and runs only retrieval + judging against
//! the already-populated store. That makes read-path iteration free of
//! the (slow, sometimes rate-limited) write pipeline.
//!
//! Reuse is therefore a claim about data this process never saw: the
//! questions come from the dataset on disk NOW, the haystack came from
//! whatever an earlier process wrote THEN. A manifest that records only a
//! `SpaceId` cannot tell a reader whether those two halves belong
//! together — so every space id is accompanied by a
//! [`CorpusFingerprint`] of the inputs that produced it and, where the
//! ingesting run reported them, the write-path facts that bound what the
//! corpus is worth ([`SpaceManifest::reuse_caveats`]).
//!
//! # What identity still cannot promise
//!
//! A verified fingerprint says the right bytes were ingested. It does not
//! say the store stopped changing afterwards, and two mechanisms make it
//! move on its own:
//!
//! - The extractor's HyPE refresh sweep regenerates a memory's question
//!   vectors when its neighbourhood changes, which moves the memory's
//!   semantic score. That is what the ingesting run's drain verdict is
//!   doing in this file — see [`SpaceManifest::ingest_drain`] and
//!   `client::drain::DRAIN_HYPE_QUIET_POLLS`.
//! - Reads are not side-effect-free: every returned hit is recorded in the
//!   access buffer, which the access-boost worker drains on a 10 s cycle
//!   and applies as a salience multiplier. It was inert in the LoCoMo runs
//!   in `reports/` (nothing was below the salience floor), but with a
//!   nonzero floor the Nth read-only run over a manifest depends on the
//!   N−1th. Repeat reads off one manifest are therefore not independent
//!   samples by construction; they are only as independent as that floor
//!   makes them.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use brain_db_sdk::wire::types::WireUuid;

use crate::bench::report::run_report::DrainBarrierStats;

mod caveats;
mod fingerprint;
mod hex;
mod mismatch;
mod publication;

#[cfg(test)]
mod fixtures;

pub use fingerprint::{CorpusFingerprint, CorpusSelector};
pub use mismatch::CorpusMismatch;

use self::hex::{hex16, unhex16};

/// What the ingesting run observed for one conversation.
///
/// Recorded AFTER its ingest, unlike the space id, which is recorded
/// before: a space id only says "a space was minted for this key", and a
/// conversation whose writes all failed leaves exactly the same entry as
/// one that succeeded.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationIngest {
    /// Turns the ingest tried to ENCODE.
    pub attempted: u64,
    /// Memories the substrate accepted as fresh.
    pub stored: u64,
    /// Whether the conversation's ingest failed outright.
    pub failed: bool,
}

/// Persisted `conversation_key → space_id` map plus the context it was
/// captured in (so a mismatched reuse is at least visible).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpaceManifest {
    /// Benchmark id the spaces were ingested for (e.g. `longmemeval-s`).
    pub benchmark: String,
    /// Endpoint the data was ingested into. Advisory — the read-only run
    /// uses its own configured endpoint; this just documents provenance.
    pub endpoint: String,
    /// Required identity of the corpus whose spaces are recorded here.
    pub corpus: CorpusFingerprint,
    /// The ingesting run's drain verdict. Carried because a read-only run
    /// has no write phase and therefore records `write.drain = null` in its
    /// own report: without this, a corpus whose ingest never settled hands
    /// out numbers that print no caveat at all.
    #[serde(default)]
    pub ingest_drain: Option<DrainBarrierStats>,
    /// Per-conversation ingest outcome, keyed as [`Self::spaces`] is.
    #[serde(default)]
    pub ingest: BTreeMap<String, ConversationIngest>,
    /// `conversation_key → 32-char lowercase hex of the 16-byte space id`.
    pub spaces: BTreeMap<String, String>,
}

impl SpaceManifest {
    /// A new, empty manifest with the required corpus identity and endpoint.
    /// The manifest's benchmark comes from the corpus.
    #[must_use]
    pub fn new(endpoint: impl Into<String>, corpus: CorpusFingerprint) -> Self {
        Self {
            benchmark: corpus.benchmark.clone(),
            endpoint: endpoint.into(),
            corpus,
            ingest_drain: None,
            ingest: BTreeMap::new(),
            spaces: BTreeMap::new(),
        }
    }

    /// Record the space a conversation's haystack was ingested under.
    pub fn record(&mut self, conversation_key: &str, space: WireUuid) {
        self.spaces
            .insert(conversation_key.to_owned(), hex16(&space));
    }

    /// Record what a conversation's ingest actually achieved.
    pub fn record_ingest(&mut self, conversation_key: &str, ingest: ConversationIngest) {
        self.ingest.insert(conversation_key.to_owned(), ingest);
    }

    /// Record the drain verdict of the run that filled these spaces.
    pub fn record_drain(&mut self, drain: DrainBarrierStats) {
        self.ingest_drain = Some(drain);
    }

    /// The space id for a conversation key, if recorded and well-formed.
    #[must_use]
    pub fn space_for(&self, conversation_key: &str) -> Option<WireUuid> {
        self.spaces.get(conversation_key).and_then(|h| unhex16(h))
    }

    /// Number of conversations recorded.
    #[must_use]
    pub fn len(&self) -> usize {
        self.spaces.len()
    }

    /// Whether no conversations are recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.spaces.is_empty()
    }

    /// Internal consistency of the manifest's corpus identity and space records.
    ///
    /// Checked on [`Self::load`] rather than left to [`Self::space_for`],
    /// which answers `None` for a malformed entry — indistinguishable, in
    /// every report it reaches, from a conversation that was never
    /// ingested.
    ///
    /// # Errors
    ///
    /// [`std::io::ErrorKind::InvalidData`] with the specific defect,
    /// retaining a typed [`CorpusMismatch`] for invalid identity.
    pub fn validate(&self) -> std::io::Result<()> {
        fingerprint::validate_corpus(self)
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
        let bad = |msg: String| std::io::Error::new(std::io::ErrorKind::InvalidData, msg);
        if self.spaces.is_empty() {
            return Err(bad(
                "space manifest records no spaces; a read-only run against it would score \
                 every question as a retrieval failure"
                    .to_owned(),
            ));
        }
        let mut owner: BTreeMap<WireUuid, &str> = BTreeMap::new();
        for (key, hex) in &self.spaces {
            let id = unhex16(hex).ok_or_else(|| {
                bad(format!(
                    "conversation {key:?} has a malformed space id {hex:?} (want 32 hex chars)"
                ))
            })?;
            // Two conversations in one space breaks the isolation the
            // per-conversation space exists for: a question could retrieve
            // the other conversation's turns and score as correct.
            if let Some(other) = owner.insert(id, key.as_str()) {
                return Err(bad(format!(
                    "conversations {other:?} and {key:?} share space id {hex:?}; each \
                     conversation must own its space or a question can retrieve another's turns"
                )));
            }
        }
        for key in self.ingest.keys() {
            if !self.spaces.contains_key(key) {
                return Err(bad(format!(
                    "ingest outcome recorded for conversation {key:?}, which has no space id"
                )));
            }
        }
        Ok(())
    }

    /// Publish pretty JSON under an exclusive, fail-fast destination lock.
    ///
    /// The corpus check, reserved same-directory temporary write, file sync, rename and
    /// parent-directory sync share one guard. A busy writer returns WouldBlock;
    /// same-corpus refresh remains allowed. Corrupt or unverifiable existing
    /// manifests are never overwritten. A reserved-prefix persistent lock artifact
    /// protects each destination without overlapping accepted manifest names.
    ///
    /// Pre-rename failures preserve the previous manifest. A directory-sync
    /// error after rename can leave the complete new manifest visible, without
    /// confirming durable success. Unsupported filesystem operations propagate.
    /// Owned temporary cleanup is attempted on returned errors and unwinding;
    /// abrupt process termination can leave an ignored reserved-prefix temporary.
    ///
    /// # Errors
    ///
    /// Filesystem errors retain their causes, including WouldBlock. InvalidData
    /// refuses different corpus identity or invalid manifest contents.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        self.validate()?;
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        publication::publish(path, json.as_bytes(), |target| self.check_existing(target))
    }

    fn check_existing(&self, path: &Path) -> std::io::Result<()> {
        let existing = match Self::load(path) {
            Ok(manifest) => manifest,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error),
        };
        let existing = existing.corpus;
        if self.corpus != existing {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "{} already holds a manifest for a different corpus \
                     (dataset_sha256 {}, selector {}); refusing to overwrite it — give \
                     this run its own BRAIN_EVAL_PERSIST_SPACES path",
                    path.display(),
                    existing.dataset_sha256,
                    existing.selector
                ),
            ));
        }
        Ok(())
    }

    /// Load a manifest written by a prior `--persist-spaces` run.
    ///
    /// # Errors
    ///
    /// [`std::io::ErrorKind::InvalidInput`] for a path in the reserved
    /// publication namespace, including its resolved form.
    /// [`std::io::ErrorKind::InvalidData`] for unparseable JSON or a manifest
    /// that fails [`Self::validate`]. Filesystem errors propagate unchanged.
    pub fn load(path: &Path) -> std::io::Result<Self> {
        let bytes = publication::read_snapshot(path)?;
        let manifest: Self = serde_json::from_slice(&bytes)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        manifest.validate()?;
        Ok(manifest)
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::{bundle, fingerprint, manifest, temp_path};
    use super::*;

    #[test]
    fn manifest_record_and_lookup() {
        let mut m = SpaceManifest::new(
            "127.0.0.1:8080",
            CorpusFingerprint::new(
                "longmemeval-s",
                "eval",
                &[],
                &CorpusSelector::default(),
                1,
                1,
            ),
        );
        let space: WireUuid = [7u8; 16];
        m.record("conv-1", space);
        assert_eq!(m.space_for("conv-1"), Some(space));
        assert_eq!(m.space_for("missing"), None);
        assert_eq!(m.len(), 1);
    }

    #[test]
    fn manifest_save_load_round_trip() {
        let path = temp_path("round_trip");
        let mut m = SpaceManifest::new("127.0.0.1:18080", fingerprint());
        m.record("conv-a", [1u8; 16]);
        m.record("conv-b", [2u8; 16]);
        m.save(&path).unwrap();
        let loaded = SpaceManifest::load(&path).unwrap();
        assert_eq!(loaded.benchmark, "locomo");
        assert_eq!(loaded.space_for("conv-a"), Some([1u8; 16]));
        assert_eq!(loaded.space_for("conv-b"), Some([2u8; 16]));
        assert_eq!(loaded.corpus, fingerprint());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn missing_fingerprint_is_not_a_manifest() {
        let json = r#"{"benchmark":"locomo","endpoint":"127.0.0.1:9090",
                       "spaces":{"conv-26":"07070707070707070707070707070707"}}"#;
        let error = serde_json::from_str::<SpaceManifest>(json).unwrap_err();
        assert!(error.to_string().contains("corpus"));
    }

    // ---- validation and durability ----

    #[test]
    fn an_empty_manifest_is_rejected() {
        let m = SpaceManifest::new("127.0.0.1:9090", fingerprint());
        let err = m.validate().unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("no spaces"), "{err}");
    }

    #[test]
    fn a_malformed_space_id_is_rejected_at_load() {
        let path = temp_path("malformed");
        let mut value = serde_json::to_value(manifest()).unwrap();
        value["spaces"] = serde_json::json!({"conv-26":"nothex"});
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let err = SpaceManifest::load(&path).unwrap_err();
        assert!(err.to_string().contains("malformed space id"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_corrupt_manifest_is_rejected_at_load() {
        let path = temp_path("corrupt");
        // What a crash mid-write used to leave behind.
        std::fs::write(&path, r#"{"benchmark":"locomo","endpo"#).unwrap();
        let err = SpaceManifest::load(&path).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_missing_manifest_reports_not_found() {
        let err = SpaceManifest::load(&temp_path("absent-manifest")).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
        assert!(err.raw_os_error().is_some());
    }

    #[test]
    fn reserved_publication_artifacts_are_not_loadable() {
        use std::fs;
        use std::io::ErrorKind;

        let path = temp_path("reserved-load");
        let expected = manifest();
        expected.save(&path).unwrap();
        let bytes = fs::read(&path).unwrap();

        let parent = path.parent().unwrap();
        for name in [
            ".brn0-pub-tmp-0193aa00-0000-7000-8000-000000000000",
            ".BRN0-PUB-TMP-0193aa00-0000-7000-8000-000000000001",
            ".brn0-pub-lock-auxiliary.json",
        ] {
            let artifact = parent.join(name);
            fs::write(&artifact, &bytes).unwrap();
            let error = SpaceManifest::load(&artifact).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
            assert!(error.to_string().contains("reserved publication namespace"));
            assert_eq!(fs::read(artifact).unwrap(), bytes);
        }

        let loaded = SpaceManifest::load(&path).unwrap();
        loaded.verify_for(&expected.corpus).unwrap();
        assert_eq!(loaded.space_for("conv-26"), Some([7; 16]));
        assert_eq!(fs::read(&path).unwrap(), bytes);
    }

    #[cfg(unix)]
    #[test]
    fn manifest_load_follows_only_ordinary_path_aliases() {
        use std::fs;
        use std::io::ErrorKind;
        use std::os::unix::fs::symlink;

        let path = temp_path("reserved-load-alias");
        let expected = manifest();
        expected.save(&path).unwrap();
        let bytes = fs::read(&path).unwrap();
        let parent = path.parent().unwrap();

        let orphan = parent.join(".brn0-pub-tmp-0193aa00-0000-7000-8000-000000000000");
        fs::write(&orphan, &bytes).unwrap();
        let alias = parent.join("file-alias.json");
        symlink(&orphan, &alias).unwrap();

        let reserved_parent = parent.join(".brn0-pub-directory");
        fs::create_dir(&reserved_parent).unwrap();
        let nested = reserved_parent.join("manifest.json");
        fs::write(&nested, &bytes).unwrap();
        let parent_alias = parent.join("parent-alias");
        symlink(&reserved_parent, &parent_alias).unwrap();

        for disallowed in [&alias, &parent_alias.join("manifest.json")] {
            let error = SpaceManifest::load(disallowed).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
            assert!(error.to_string().contains("reserved publication namespace"));
        }
        assert_eq!(fs::read_link(&alias).unwrap(), orphan);
        assert_eq!(fs::read(orphan).unwrap(), bytes);
        assert_eq!(fs::read_link(&parent_alias).unwrap(), reserved_parent);
        assert_eq!(fs::read(nested).unwrap(), bytes);

        let ordinary_alias = parent.join("published-alias.json");
        symlink(&path, &ordinary_alias).unwrap();
        let loaded = SpaceManifest::load(&ordinary_alias).unwrap();
        loaded.verify_for(&expected.corpus).unwrap();
        assert_eq!(loaded.space_for("conv-26"), Some([7; 16]));
        assert_eq!(fs::read(&path).unwrap(), bytes);
    }

    #[test]
    fn two_conversations_sharing_one_space_are_rejected() {
        let mut m = SpaceManifest::new("127.0.0.1:9090", fingerprint());
        m.record("conv-a", [9u8; 16]);
        m.record("conv-b", [9u8; 16]);
        let err = m.validate().unwrap_err();
        assert!(err.to_string().contains("share space id"), "{err}");
    }

    #[test]
    fn an_ingest_outcome_without_a_space_is_rejected() {
        let mut m = manifest();
        m.record_ingest("conv-ghost", ConversationIngest::default());
        let err = m.validate().unwrap_err();
        assert!(err.to_string().contains("no space id"), "{err}");
    }

    #[test]
    fn missing_and_null_fingerprint_refuse_load_without_mutating_input() {
        for null in [false, true] {
            let path = temp_path("missing_fingerprint");
            let mut value = serde_json::to_value(manifest()).unwrap();
            if null {
                value["corpus"] = serde_json::Value::Null;
            } else {
                value.as_object_mut().unwrap().remove("corpus");
            }
            let bytes = serde_json::to_vec(&value).unwrap();
            std::fs::write(&path, &bytes).unwrap();
            let error = SpaceManifest::load(&path).unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
            let cause = error
                .get_ref()
                .and_then(|cause| cause.downcast_ref::<serde_json::Error>())
                .expect("manifest decode error should retain the serde JSON cause");
            assert_eq!(cause.classify(), serde_json::error::Category::Data);
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
        }
    }

    #[test]
    fn invalid_identity_refuses_load_save_and_reuse() {
        let cases = [
            ("/benchmark", "benchmark", "manifest", "other".to_owned()),
            (
                "/corpus/benchmark",
                "benchmark",
                "recorded corpus",
                String::new(),
            ),
            (
                "/corpus/namespace",
                "namespace",
                "recorded corpus",
                " ".to_owned(),
            ),
            (
                "/corpus/selector",
                "selector",
                "recorded corpus",
                String::new(),
            ),
            (
                "/corpus/dataset_sha256",
                "dataset_sha256",
                "recorded corpus",
                "A".repeat(64),
            ),
        ];
        let expected = fingerprint();
        for (pointer, field, identity, invalid) in cases {
            let path = temp_path("invalid_identity");
            let mut value = serde_json::to_value(manifest()).unwrap();
            *value.pointer_mut(pointer).unwrap() = serde_json::Value::String(invalid);
            let bytes = serde_json::to_vec(&value).unwrap();
            std::fs::write(&path, &bytes).unwrap();
            let invalid: SpaceManifest = serde_json::from_slice(&bytes).unwrap();

            let mismatch = invalid.verify_for(&expected).unwrap_err();
            assert!(matches!(
                &mismatch,
                CorpusMismatch::InvalidIdentity {
                    field: actual_field,
                    identity: actual_identity,
                    ..
                } if *actual_field == field && *actual_identity == identity
            ));
            let load = SpaceManifest::load(&path).unwrap_err();
            let save = invalid.save(&path).unwrap_err();
            for error in [load, save] {
                assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
                assert_eq!(
                    error.get_ref().unwrap().downcast_ref::<CorpusMismatch>(),
                    Some(&mismatch)
                );
            }
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
        }
    }

    /// Two runs sharing one `persist_spaces` path: the second must not
    /// quietly become the corpus the next read-only run reuses.
    #[test]
    fn overwriting_a_different_corpus_is_refused() {
        let path = temp_path("clobber");
        manifest().save(&path).unwrap();
        let mut other = SpaceManifest::new(
            "127.0.0.1:9090",
            CorpusFingerprint::new(
                "longmemeval-s",
                "eval",
                &[bundle("longmemeval_s.json", "cc")],
                &CorpusSelector::default(),
                500,
                1,
            ),
        );
        other.record("conv-x", [3u8; 16]);
        let err = other.save(&path).unwrap_err();
        assert!(err.to_string().contains("different corpus"), "{err}");
        // The first run's manifest survives intact.
        let kept = SpaceManifest::load(&path).unwrap();
        assert_eq!(kept.space_for("conv-26"), Some([7u8; 16]));
        let _ = std::fs::remove_file(&path);
    }

    /// Re-ingesting the same corpus to the same path is the supported
    /// refresh and must still work.
    #[test]
    fn overwriting_the_same_corpus_is_allowed() {
        let path = temp_path("refresh");
        manifest().save(&path).unwrap();
        let mut again = SpaceManifest::new("127.0.0.1:9090", fingerprint());
        again.record("conv-26", [8u8; 16]);
        again.save(&path).unwrap();
        assert_eq!(
            SpaceManifest::load(&path).unwrap().space_for("conv-26"),
            Some([8u8; 16])
        );
        let _ = std::fs::remove_file(&path);
    }

    /// The save is a rename over the target, so no reader can observe a
    /// partially written manifest and no temp file is left behind.
    #[test]
    fn saving_leaves_no_temp_file() {
        let path = temp_path("atomic");
        manifest().save(&path).unwrap();
        assert!(std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .all(|entry| {
                !entry
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".brn0-pub-tmp-")
            }));
        assert!(SpaceManifest::load(&path).is_ok());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn case_variant_space_aliases_refuse_load_and_publication() {
        let path = temp_path("case_alias");
        let mut value = serde_json::to_value(manifest()).unwrap();
        value["spaces"] = serde_json::json!({
            "one": "abababababababababababababababab",
            "two": "ABABABABABABABABABABABABABABABAB"
        });
        let bytes = serde_json::to_vec(&value).unwrap();
        std::fs::write(&path, &bytes).unwrap();
        let error = SpaceManifest::load(&path).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("one") && error.to_string().contains("two"));
        let invalid: SpaceManifest = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            invalid.validate().unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );
        assert_eq!(
            invalid.save(&path).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        let _ = std::fs::remove_file(&path);
        assert!(invalid.save(&path).is_err());
        assert!(!path.exists());
    }

    #[test]
    fn distinct_space_ids_keep_mixed_case_spellings() {
        let path = temp_path("distinct_case");
        let value = serde_json::json!({"benchmark":"beam", "endpoint":"e",
            "corpus": CorpusFingerprint::new("beam", "eval", &[], &CorpusSelector::default(), 2, 1), "spaces":{
            "one":"ABABABABABABABABABABABABABABABAB",
            "two":"cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd"}});
        std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
        let loaded = SpaceManifest::load(&path).unwrap();
        assert_eq!(loaded.space_for("one"), Some([0xab; 16]));
        assert_eq!(loaded.space_for("two"), Some([0xcd; 16]));
        assert_eq!(
            serde_json::to_value(&loaded).unwrap()["spaces"],
            value["spaces"]
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn corrupt_or_unverifiable_existing_manifest_is_preserved() {
        for bytes in [
            b"{broken".as_slice(),
            br#"{"benchmark":"beam","endpoint":"e","spaces":{"one":"abababababababababababababababab"}}"#.as_slice(),
        ] {
            let path = temp_path("refuse_unknown");
            std::fs::write(&path, bytes).unwrap();
            let error = manifest().save(&path).unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
            assert!(std::fs::read_dir(path.parent().unwrap()).unwrap().all(|entry| !entry.unwrap().file_name().to_string_lossy().starts_with(".brn0-pub-tmp-")));
        }
    }

    #[test]
    fn existing_read_error_is_not_treated_as_absence() {
        let path = temp_path("read_error");
        std::fs::create_dir(&path).unwrap();
        std::fs::write(path.join("sentinel"), b"retained").unwrap();
        let error = manifest().save(&path).unwrap_err();
        assert_ne!(error.kind(), std::io::ErrorKind::NotFound);
        assert!(path.is_dir());
        assert_eq!(std::fs::read(path.join("sentinel")).unwrap(), b"retained");
    }
}
