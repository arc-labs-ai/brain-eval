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
//! What the fingerprint deliberately EXCLUDES is as load-bearing as what
//! it includes: read-path knobs (`max_results`, judge model, arms) must
//! not enter it, because varying them over one corpus is the entire
//! purpose of read-only reuse. Only inputs that changed what was WRITTEN
//! belong here.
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

use crate::bench::config::RunConfig;
use crate::bench::report::run_report::DrainBarrierStats;
use crate::bench::report::shape::DatasetBundle;
use crate::client::drain::DrainVerdict;

/// The knobs that decide WHICH instances an ingest covers.
///
/// Grouped because they are one question — "what was in scope?" — and
/// because each of them, left out, lets a narrower corpus stand in for a
/// wider one: the manifest resolves, the missing conversations simply score
/// as retrieval failures.
#[derive(Debug, Clone, Copy, Default)]
pub struct CorpusSelector<'a> {
    /// `question_types` filter, or `None` for every type.
    pub question_types: Option<&'a [String]>,
    /// `max_questions` cap, or `None` for every question.
    pub max_questions: Option<usize>,
    /// `only_conversation` selector, or `None` for every conversation.
    pub only_conversation: Option<&'a str>,
}

/// Identity of the corpus a set of persisted spaces was filled from.
///
/// Recorded by the ingesting run, compared by the reusing run
/// ([`SpaceManifest::verify_for`]). Each field is here because changing it
/// changes the haystack while leaving the space ids — and therefore every
/// published number — looking untouched.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusFingerprint {
    /// Benchmark id (e.g. `locomo`). Benchmarks derive conversation keys
    /// independently, so two of them can mint the same key for different
    /// data; without this field a cross-benchmark reuse resolves to a real
    /// space holding the wrong conversation.
    pub benchmark: String,
    /// Tenant namespace the data-plane keys were minted into. A space id is
    /// only meaningful inside its namespace: reusing a manifest under a
    /// different one addresses a space that exists but is empty, which
    /// reads as "retrieval failed" rather than as a configuration error.
    pub namespace: String,
    /// SHA-256 over every loaded dataset bundle's path, size and content
    /// hash. Hashed from the same [`DatasetBundle`] values the report
    /// publishes in its comparability block, so a mismatch here and a
    /// changed `sha256` there can never disagree.
    pub dataset_sha256: String,
    /// The bundle paths that went into [`Self::dataset_sha256`]. Carried
    /// only so a mismatch can say WHICH files it is talking about.
    pub dataset_paths: Vec<String>,
    /// The instance filter in force during ingest — see
    /// [`CorpusSelector`]. A filtered ingest reused by an unfiltered run is
    /// a corpus with holes in it.
    pub selector: String,
    /// Instances loaded after filtering. A cheap integrity digit: it moves
    /// when the dataset grows even if a loader change leaves the file
    /// hashes alone.
    pub instance_count: usize,
    /// `repetitions` the ingest ran with. Above 1 an ingest stores every
    /// turn once PER repetition — measured: 838 memories for 419 distinct
    /// turns — and nothing downstream can tell that corpus from a clean
    /// one. `runner::guard_repetitions` now refuses the combination, but
    /// corpora persisted before it exists are still on disk.
    pub ingest_repetitions: usize,
}

impl CorpusFingerprint {
    /// Fingerprint the inputs of an ingesting run.
    ///
    /// `bundles` are the report's own [`DatasetBundle`] values, so the
    /// manifest's notion of "this corpus" is byte-identical to the one the
    /// published report attributes its numbers to.
    #[must_use]
    pub fn new(
        benchmark: impl Into<String>,
        namespace: impl Into<String>,
        bundles: &[DatasetBundle],
        selector: &CorpusSelector<'_>,
        instance_count: usize,
        ingest_repetitions: usize,
    ) -> Self {
        let mut rows: Vec<String> = bundles
            .iter()
            .map(|b| format!("{}|{}|{}", b.path, b.size_bytes, b.sha256))
            .collect();
        // Bundle order is loader-dependent and carries no meaning, so sort
        // before hashing: a reordered `dataset_files` must not read as a
        // different corpus.
        rows.sort();
        let dataset_sha256 = crate::bench::datasets::sha256_hex(rows.join("\n").as_bytes());
        let mut dataset_paths: Vec<String> = bundles.iter().map(|b| b.path.clone()).collect();
        dataset_paths.sort();
        Self {
            benchmark: benchmark.into(),
            namespace: namespace.into(),
            dataset_sha256,
            dataset_paths,
            selector: selector_label(selector),
            instance_count,
            ingest_repetitions,
        }
    }

    /// Fingerprint an ingesting run from its own config.
    ///
    /// The form the runner uses. Reading the knobs off [`RunConfig`] rather
    /// than taking them one by one is deliberate: a knob added to the
    /// config that shapes an ingest is then one edit away from entering the
    /// fingerprint, instead of silently staying out of it.
    #[must_use]
    pub fn for_run(
        benchmark: impl Into<String>,
        config: &RunConfig,
        bundles: &[DatasetBundle],
        instance_count: usize,
    ) -> Self {
        Self::new(
            benchmark,
            config.namespace.clone(),
            bundles,
            &CorpusSelector {
                question_types: config.question_types.as_deref(),
                max_questions: config.max_questions,
                only_conversation: config.only_conversation.as_deref(),
            },
            instance_count,
            config.repetitions,
        )
    }
}

/// The instance filter as one comparable string. Question types are sorted
/// because the set, not the order, selects instances.
fn selector_label(selector: &CorpusSelector<'_>) -> String {
    let types = match selector.question_types {
        Some(types) if !types.is_empty() => {
            let mut sorted: Vec<&str> = types.iter().map(String::as_str).collect();
            sorted.sort_unstable();
            sorted.join(",")
        }
        _ => "all".to_owned(),
    };
    let questions = selector
        .max_questions
        .map_or_else(|| "all".to_owned(), |n| n.to_string());
    let conversation = selector.only_conversation.unwrap_or("all");
    format!("types={types};questions={questions};conversation={conversation}")
}

/// Why a manifest may not be reused for the run that asked for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CorpusMismatch {
    /// The manifest predates fingerprinting. Its space ids may be correct;
    /// nothing in the file can establish that, which is the whole problem.
    Unfingerprinted,
    /// A fingerprint field differs between the recorded corpus and the one
    /// this run would have ingested.
    Changed {
        /// The differing field, named as the reader sees it in the JSON.
        field: &'static str,
        /// What the ingesting run recorded.
        recorded: String,
        /// What this run's inputs produce.
        requested: String,
    },
}

impl std::fmt::Display for CorpusMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            // Every manifest written before `CorpusFingerprint` existed lands
            // here, and a re-ingest of LoCoMo is hours, so the message has to
            // offer the override as well — with its scope, because
            // `verify_reused_corpus` honours it for THIS variant only.
            Self::Unfingerprinted => write!(
                f,
                "space manifest records no corpus fingerprint, so nothing proves its spaces \
                 hold the dataset these questions were written against; re-ingest with \
                 BRAIN_EVAL_PERSIST_SPACES to produce a manifest that can be checked, or \
                 set {}=1 to reuse this one unverified — that override waives a MISSING \
                 fingerprint only, never one that is present and disagrees",
                crate::bench::config::ENV_ALLOW_UNVERIFIED_SPACES,
            ),
            Self::Changed {
                field,
                recorded,
                requested,
            } => write!(
                f,
                "space manifest was ingested from a different corpus: {field} recorded as \
                 {recorded}, this run would ingest {requested}. Reusing it would score this \
                 run's questions against the other corpus's haystack"
            ),
        }
    }
}

impl std::error::Error for CorpusMismatch {}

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
    /// Identity of the corpus behind these spaces. `None` only for a
    /// manifest written before fingerprinting existed, which
    /// [`Self::verify_for`] refuses rather than trusts.
    #[serde(default)]
    pub corpus: Option<CorpusFingerprint>,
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
    /// A new, empty manifest tagged with the benchmark id and endpoint it
    /// was produced against.
    ///
    /// The corpus fingerprint is attached separately
    /// ([`Self::with_corpus`]) because the runner knows the endpoint before
    /// it has loaded and hashed the dataset.
    #[must_use]
    pub fn new(benchmark: impl Into<String>, endpoint: impl Into<String>) -> Self {
        Self {
            benchmark: benchmark.into(),
            endpoint: endpoint.into(),
            corpus: None,
            ingest_drain: None,
            ingest: BTreeMap::new(),
            spaces: BTreeMap::new(),
        }
    }

    /// Attach the corpus identity. Without it [`Self::save`] refuses to
    /// write, because an unfingerprinted manifest is the artifact this
    /// module exists to stop producing.
    #[must_use]
    pub fn with_corpus(mut self, corpus: CorpusFingerprint) -> Self {
        self.corpus = Some(corpus);
        self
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

    /// Whether this manifest's corpus is the one `want` describes.
    ///
    /// The check a read-only run owes its reader: the space ids resolve
    /// either way, so a mismatch is not an error the store will raise. It
    /// surfaces only as plausible-looking accuracy taken off the wrong
    /// haystack.
    ///
    /// # Errors
    ///
    /// [`CorpusMismatch`] naming the first field that differs, or
    /// [`CorpusMismatch::Unfingerprinted`] when the manifest records no
    /// fingerprint at all.
    pub fn verify_for(&self, want: &CorpusFingerprint) -> Result<(), CorpusMismatch> {
        let have = self
            .corpus
            .as_ref()
            .ok_or(CorpusMismatch::Unfingerprinted)?;
        let changed =
            |field, recorded: &dyn std::fmt::Display, requested: &dyn std::fmt::Display| {
                CorpusMismatch::Changed {
                    field,
                    recorded: recorded.to_string(),
                    requested: requested.to_string(),
                }
            };
        if have.benchmark != want.benchmark {
            return Err(changed("benchmark", &have.benchmark, &want.benchmark));
        }
        if have.namespace != want.namespace {
            return Err(changed("namespace", &have.namespace, &want.namespace));
        }
        if have.dataset_sha256 != want.dataset_sha256 {
            return Err(CorpusMismatch::Changed {
                field: "dataset_sha256",
                recorded: format!(
                    "{} over {}",
                    have.dataset_sha256,
                    paths_label(&have.dataset_paths)
                ),
                requested: format!(
                    "{} over {}",
                    want.dataset_sha256,
                    paths_label(&want.dataset_paths)
                ),
            });
        }
        if have.selector != want.selector {
            return Err(changed("selector", &have.selector, &want.selector));
        }
        if have.instance_count != want.instance_count {
            return Err(changed(
                "instance_count",
                &have.instance_count,
                &want.instance_count,
            ));
        }
        if have.ingest_repetitions != want.ingest_repetitions {
            return Err(changed(
                "ingest_repetitions",
                &have.ingest_repetitions,
                &want.ingest_repetitions,
            ));
        }
        Ok(())
    }

    /// Facts about the ingest that bound what any figure off this corpus is
    /// worth. Empty when the ingest was clean and fully attested.
    ///
    /// These are not reuse refusals: the corpus is the right one, it is
    /// just incomplete or unproven, and a reader of the read-only report
    /// has no other way to learn that — its own `write` block is empty by
    /// construction.
    #[must_use]
    pub fn reuse_caveats(&self) -> Vec<String> {
        let mut out = Vec::new();
        match &self.ingest_drain {
            Some(drain) if !drain.flushed => {
                // `None` counters mean no scrape ever succeeded. Printing `0`
                // for them re-flattens the exact ambiguity the `Option`s
                // removed: a reader cannot tell a server that wrote nothing
                // from a metrics endpoint that was never reachable. The
                // verdict is what separates the two, so it goes in the
                // message rather than being inferred from the counters.
                let counters = (drain.extractor_items_written, drain.statement_rows_embedded);
                let observed = match counters {
                    (Some(items), Some(rows)) => format!(
                        "{items} extractor item(s) written, {rows} statement row(s) embedded"
                    ),
                    _ => "no counters were read at all".to_owned(),
                };
                let why = drain
                    .verdict
                    .map_or("the ingesting run did not record why", DrainVerdict::as_str);
                out.push(format!(
                    "the ingest that filled these spaces never proved its write path \
                     settled — {why} ({observed}); every figure taken off this corpus is \
                     a floor, not a measurement"
                ));
            }
            Some(_) => {}
            None => out.push(
                "the ingesting run recorded no drain verdict, so nothing attests that \
                 extraction had finished when this corpus stopped being written"
                    .to_owned(),
            ),
        }
        let failed = self.ingest.values().filter(|i| i.failed).count();
        if failed > 0 {
            out.push(format!(
                "{failed} conversation(s) failed to ingest but kept their space id, so their \
                 questions are scored against an empty or partial haystack"
            ));
        }
        let empty = self
            .ingest
            .values()
            .filter(|i| !i.failed && i.attempted > 0 && i.stored == 0)
            .count();
        if empty > 0 {
            out.push(format!(
                "{empty} conversation(s) stored nothing despite attempting writes"
            ));
        }
        let unattested = self
            .spaces
            .keys()
            .filter(|key| !self.ingest.contains_key(*key))
            .count();
        if unattested > 0 {
            out.push(format!(
                "{unattested} of {} conversation(s) carry a space id with no recorded ingest \
                 outcome; a space id is minted BEFORE the first write, so it alone does not \
                 show the haystack was filled",
                self.spaces.len()
            ));
        }
        out
    }

    /// Internal consistency of a loaded manifest.
    ///
    /// Checked on [`Self::load`] rather than left to [`Self::space_for`],
    /// which answers `None` for a malformed entry — indistinguishable, in
    /// every report it reaches, from a conversation that was never
    /// ingested.
    ///
    /// # Errors
    ///
    /// [`std::io::ErrorKind::InvalidData`] with the specific defect.
    pub fn validate(&self) -> std::io::Result<()> {
        let bad = |msg: String| std::io::Error::new(std::io::ErrorKind::InvalidData, msg);
        if self.spaces.is_empty() {
            return Err(bad(
                "space manifest records no spaces; a read-only run against it would score \
                 every question as a retrieval failure"
                    .to_owned(),
            ));
        }
        let mut owner: BTreeMap<&str, &str> = BTreeMap::new();
        for (key, hex) in &self.spaces {
            if unhex16(hex).is_none() {
                return Err(bad(format!(
                    "conversation {key:?} has a malformed space id {hex:?} (want 32 hex chars)"
                )));
            }
            // Two conversations in one space breaks the isolation the
            // per-conversation space exists for: a question could retrieve
            // the other conversation's turns and score as correct.
            if let Some(other) = owner.insert(hex.as_str(), key.as_str()) {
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

    /// Write the manifest as pretty JSON, creating parent dirs.
    ///
    /// Writes a sibling temp file and renames it over `path`, so a crash or
    /// a full disk mid-write leaves the previous manifest intact instead of
    /// a truncated one. The rename is atomic within a filesystem, which is
    /// also what keeps a concurrent reader from seeing half a file.
    ///
    /// Refuses two cases rather than producing an unusable artifact: a
    /// manifest with no fingerprint (nothing could ever check it), and
    /// overwriting a manifest whose recorded corpus differs from ours —
    /// two runs sharing one `persist_spaces` path otherwise silently
    /// last-writer-wins, and the next read-only run reuses whichever
    /// corpus finished last.
    ///
    /// # Errors
    ///
    /// Any filesystem error, or [`std::io::ErrorKind::InvalidData`] for the
    /// two refusals and for a manifest that fails [`Self::validate`].
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        self.validate()?;
        if self.corpus.is_none() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "refusing to write a space manifest with no corpus fingerprint: a later \
                 read-only run could not tell whether its questions match these spaces",
            ));
        }
        if let Some(existing) = Self::load(path).ok().and_then(|m| m.corpus) {
            if self.corpus.as_ref() != Some(&existing) {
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
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let tmp = tmp_sibling(path);
        std::fs::write(&tmp, json)?;
        match std::fs::rename(&tmp, path) {
            Ok(()) => Ok(()),
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                Err(e)
            }
        }
    }

    /// Load a manifest written by a prior `--persist-spaces` run.
    ///
    /// # Errors
    ///
    /// Any filesystem error, or [`std::io::ErrorKind::InvalidData`] for
    /// unparseable JSON or a manifest that fails [`Self::validate`].
    pub fn load(path: &Path) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        let manifest: Self = serde_json::from_slice(&bytes)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        manifest.validate()?;
        Ok(manifest)
    }
}

/// Temp path beside `path` — same directory, so the rename stays within one
/// filesystem. The pid keeps two concurrent runs from sharing a temp file
/// even when they target the same manifest.
fn tmp_sibling(path: &Path) -> std::path::PathBuf {
    let name = path.file_name().map_or_else(
        || "manifest".to_owned(),
        |n| n.to_string_lossy().into_owned(),
    );
    let tmp = format!(".{name}.tmp.{}", std::process::id());
    path.parent().map_or_else(
        || std::path::PathBuf::from(&tmp),
        |parent| parent.join(&tmp),
    )
}

/// Dataset paths for a mismatch message, abbreviated past the first few.
fn paths_label(paths: &[String]) -> String {
    match paths.len() {
        0 => "no dataset files".to_owned(),
        1..=3 => paths.join(", "),
        n => format!("{} and {} more file(s)", paths[..3].join(", "), n - 3),
    }
}

/// 16 bytes → 32-char lowercase hex.
fn hex16(b: &[u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for x in b {
        s.push_str(&format!("{x:02x}"));
    }
    s
}

/// 32-char hex → 16 bytes, or `None` on bad length / non-hex.
fn unhex16(s: &str) -> Option<WireUuid> {
    if s.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bundle(path: &str, sha: &str) -> DatasetBundle {
        DatasetBundle {
            path: path.to_owned(),
            size_bytes: 128,
            sha256: sha.to_owned(),
        }
    }

    fn fingerprint() -> CorpusFingerprint {
        CorpusFingerprint::new(
            "locomo",
            "eval",
            &[bundle("locomo/locomo10.json", "aa")],
            &CorpusSelector::default(),
            199,
            1,
        )
    }

    fn manifest() -> SpaceManifest {
        let mut m = SpaceManifest::new("locomo", "127.0.0.1:9090").with_corpus(fingerprint());
        m.record("conv-26", [7u8; 16]);
        m
    }

    /// Unique per-test path: these run in parallel in one process.
    fn temp_path(label: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "brain_eval_spaces_{}_{}.json",
            std::process::id(),
            label
        ))
    }

    #[test]
    fn hex_round_trips() {
        let id: WireUuid = [
            0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54,
            0x32, 0x10,
        ];
        let h = hex16(&id);
        assert_eq!(h.len(), 32);
        assert_eq!(unhex16(&h), Some(id));
    }

    #[test]
    fn unhex_rejects_malformed() {
        assert_eq!(unhex16("abc"), None); // wrong length
        assert_eq!(unhex16(&"zz".repeat(16)), None); // non-hex
    }

    #[test]
    fn manifest_record_and_lookup() {
        let mut m = SpaceManifest::new("longmemeval-s", "127.0.0.1:8080");
        let space: WireUuid = [7u8; 16];
        m.record("conv-1", space);
        assert_eq!(m.space_for("conv-1"), Some(space));
        assert_eq!(m.space_for("missing"), None);
        assert_eq!(m.len(), 1);
    }

    #[test]
    fn manifest_save_load_round_trip() {
        let path = temp_path("round_trip");
        let mut m = SpaceManifest::new("locomo", "127.0.0.1:18080").with_corpus(fingerprint());
        m.record("conv-a", [1u8; 16]);
        m.record("conv-b", [2u8; 16]);
        m.save(&path).unwrap();
        let loaded = SpaceManifest::load(&path).unwrap();
        assert_eq!(loaded.benchmark, "locomo");
        assert_eq!(loaded.space_for("conv-a"), Some([1u8; 16]));
        assert_eq!(loaded.space_for("conv-b"), Some([2u8; 16]));
        assert_eq!(loaded.corpus.as_ref(), Some(&fingerprint()));
        let _ = std::fs::remove_file(&path);
    }

    // ---- corpus identity ----

    #[test]
    fn the_same_inputs_fingerprint_identically() {
        assert_eq!(fingerprint(), fingerprint());
    }

    /// Bundle order is a loader detail, not a corpus difference.
    #[test]
    fn bundle_order_does_not_change_the_fingerprint() {
        let a = CorpusFingerprint::new(
            "locomo",
            "eval",
            &[bundle("one.json", "aa"), bundle("two.json", "bb")],
            &CorpusSelector::default(),
            2,
            1,
        );
        let b = CorpusFingerprint::new(
            "locomo",
            "eval",
            &[bundle("two.json", "bb"), bundle("one.json", "aa")],
            &CorpusSelector::default(),
            2,
            1,
        );
        assert_eq!(a, b);
    }

    /// Question-type order is a set, not a sequence.
    #[test]
    fn question_type_order_does_not_change_the_fingerprint() {
        let types_a = ["temporal".to_owned(), "single_hop".to_owned()];
        let types_b = ["single_hop".to_owned(), "temporal".to_owned()];
        let label = |types: &[String]| {
            selector_label(&CorpusSelector {
                question_types: Some(types),
                ..CorpusSelector::default()
            })
        };
        assert_eq!(label(&types_a), label(&types_b));
    }

    /// Every selector dimension has to reach the label, or a narrower
    /// ingest can stand in for a wider one.
    #[test]
    fn each_selector_dimension_changes_the_label() {
        let base = selector_label(&CorpusSelector::default());
        let types = ["single_hop".to_owned()];
        for narrowed in [
            CorpusSelector {
                question_types: Some(&types),
                ..CorpusSelector::default()
            },
            CorpusSelector {
                max_questions: Some(50),
                ..CorpusSelector::default()
            },
            CorpusSelector {
                only_conversation: Some("conv-26"),
                ..CorpusSelector::default()
            },
        ] {
            assert_ne!(selector_label(&narrowed), base, "{narrowed:?}");
        }
    }

    /// An ingest of one conversation must not verify against a full run:
    /// the manifest covers one space and the other 25 questions would score
    /// as retrieval failures.
    #[test]
    fn a_single_conversation_ingest_does_not_verify_against_a_full_run() {
        let one = CorpusFingerprint::new(
            "locomo",
            "eval",
            &[bundle("locomo/locomo10.json", "aa")],
            &CorpusSelector {
                only_conversation: Some("conv-26"),
                ..CorpusSelector::default()
            },
            199,
            1,
        );
        let m = SpaceManifest::new("locomo", "127.0.0.1:9090").with_corpus(one);
        assert!(matches!(
            m.verify_for(&fingerprint()).unwrap_err(),
            CorpusMismatch::Changed {
                field: "selector",
                ..
            }
        ));
    }

    /// The runner's entry point must produce exactly what the explicit
    /// constructor does, or the check passes in tests and not in a run.
    #[test]
    fn the_config_form_matches_the_explicit_form() {
        let mut config = RunConfig::default_for("127.0.0.1:9090".parse().unwrap());
        config.namespace = "eval".to_owned();
        config.repetitions = 1;
        let bundles = [bundle("locomo/locomo10.json", "aa")];
        assert_eq!(
            CorpusFingerprint::for_run("locomo", &config, &bundles, 199),
            fingerprint()
        );
    }

    #[test]
    fn a_matching_corpus_verifies() {
        assert_eq!(manifest().verify_for(&fingerprint()), Ok(()));
    }

    /// The headline case: same benchmark, same questions, different dataset
    /// bytes. Every space id still resolves, so only this check can catch it.
    #[test]
    fn a_changed_dataset_file_is_refused() {
        let want = CorpusFingerprint::new(
            "locomo",
            "eval",
            &[bundle("locomo/locomo10.json", "bb")],
            &CorpusSelector::default(),
            199,
            1,
        );
        let err = manifest().verify_for(&want).unwrap_err();
        assert!(
            matches!(
                &err,
                CorpusMismatch::Changed {
                    field: "dataset_sha256",
                    ..
                }
            ),
            "{err:?}"
        );
        assert!(err.to_string().contains("locomo/locomo10.json"), "{err}");
    }

    #[test]
    fn a_different_benchmark_is_refused() {
        let mut want = fingerprint();
        want.benchmark = "longmemeval-s".to_owned();
        assert!(matches!(
            manifest().verify_for(&want).unwrap_err(),
            CorpusMismatch::Changed {
                field: "benchmark",
                ..
            }
        ));
    }

    #[test]
    fn a_different_namespace_is_refused() {
        let mut want = fingerprint();
        want.namespace = "eval-2".to_owned();
        assert!(matches!(
            manifest().verify_for(&want).unwrap_err(),
            CorpusMismatch::Changed {
                field: "namespace",
                ..
            }
        ));
    }

    /// A filtered ingest reused by an unfiltered run: the manifest only
    /// covers the conversations the filter let through.
    #[test]
    fn a_different_question_filter_is_refused() {
        let filtered = CorpusFingerprint::new(
            "locomo",
            "eval",
            &[bundle("locomo/locomo10.json", "aa")],
            &CorpusSelector {
                question_types: Some(&["single_hop".to_owned()]),
                ..CorpusSelector::default()
            },
            32,
            1,
        );
        let m = SpaceManifest::new("locomo", "127.0.0.1:9090").with_corpus(filtered);
        let err = m.verify_for(&fingerprint()).unwrap_err();
        assert!(
            matches!(
                &err,
                CorpusMismatch::Changed {
                    field: "selector",
                    ..
                }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn a_duplicating_multi_repetition_ingest_is_refused() {
        let doubled = CorpusFingerprint::new(
            "locomo",
            "eval",
            &[bundle("locomo/locomo10.json", "aa")],
            &CorpusSelector::default(),
            199,
            3,
        );
        let m = SpaceManifest::new("locomo", "127.0.0.1:9090").with_corpus(doubled);
        assert!(matches!(
            m.verify_for(&fingerprint()).unwrap_err(),
            CorpusMismatch::Changed {
                field: "ingest_repetitions",
                ..
            }
        ));
    }

    /// A manifest from before fingerprinting cannot be waved through: the
    /// absence of evidence is the defect being fixed.
    #[test]
    fn a_legacy_manifest_without_a_fingerprint_is_refused() {
        let mut m = SpaceManifest::new("locomo", "127.0.0.1:9090");
        m.record("conv-26", [7u8; 16]);
        assert_eq!(
            m.verify_for(&fingerprint()).unwrap_err(),
            CorpusMismatch::Unfingerprinted
        );
    }

    /// The refusal an operator actually reads has to name the one override
    /// that applies to it — and the changed-corpus refusal must NOT, because
    /// `runner::verify_reused_corpus` honours `allow_unverified_spaces` for
    /// `Unfingerprinted` alone. Pointing a changed fingerprint at a flag that
    /// cannot waive it costs a run to find out.
    #[test]
    fn only_the_unfingerprinted_refusal_offers_the_override() {
        let var = crate::bench::config::ENV_ALLOW_UNVERIFIED_SPACES;
        let missing = CorpusMismatch::Unfingerprinted.to_string();
        assert!(missing.contains(var), "{missing}");
        let changed = CorpusMismatch::Changed {
            field: "dataset_sha256",
            recorded: "aa over locomo/locomo10.json".to_owned(),
            requested: "bb over locomo/locomo10.json".to_owned(),
        }
        .to_string();
        assert!(!changed.contains(var), "{changed}");
    }

    /// Deserialising a pre-fingerprint manifest must keep working, so the
    /// refusal above is reached instead of a parse error that hides it.
    #[test]
    fn a_legacy_manifest_still_deserialises() {
        let json = r#"{"benchmark":"locomo","endpoint":"127.0.0.1:9090",
                       "spaces":{"conv-26":"07070707070707070707070707070707"}}"#;
        let m: SpaceManifest = serde_json::from_str(json).unwrap();
        assert_eq!(m.space_for("conv-26"), Some([7u8; 16]));
        assert!(m.corpus.is_none());
    }

    // ---- ingest attestation ----

    #[test]
    fn a_clean_fully_attested_ingest_has_no_caveats() {
        let mut m = manifest();
        m.record_drain(DrainBarrierStats {
            extractor_items_written: Some(675),
            statement_rows_embedded: Some(370),
            flushed: true,
            ..DrainBarrierStats::default()
        });
        m.record_ingest(
            "conv-26",
            ConversationIngest {
                attempted: 419,
                stored: 419,
                failed: false,
            },
        );
        assert_eq!(m.reuse_caveats(), Vec::<String>::new());
    }

    /// The reports in `reports/conv26-llmjudge*` are read-only runs off an
    /// ingest whose `write.drain.flushed` was false. Their own write block
    /// is empty, so the caveat has to travel in the manifest.
    #[test]
    fn an_unsettled_ingest_drain_is_carried_to_the_reusing_run() {
        let mut m = manifest();
        m.record_drain(DrainBarrierStats {
            extractor_items_written: Some(5315),
            statement_rows_embedded: Some(369),
            flushed: false,
            ..DrainBarrierStats::default()
        });
        m.record_ingest(
            "conv-26",
            ConversationIngest {
                attempted: 419,
                stored: 419,
                failed: false,
            },
        );
        let caveats = m.reuse_caveats();
        assert_eq!(caveats.len(), 1, "{caveats:?}");
        assert!(caveats[0].contains("never proved its write path settled"));
        assert!(caveats[0].contains("369"));
    }

    /// A wait that never reached the metrics endpoint measured nothing, and
    /// the caveat has to read that way. Printing the counters as `0` puts a
    /// measured idle server where there is no measurement at all — the
    /// confusion `Option` on those fields exists to remove.
    #[test]
    fn an_unscraped_ingest_drain_reports_no_counters_rather_than_zeros() {
        let mut m = manifest();
        m.record_drain(DrainBarrierStats {
            extractor_items_written: None,
            statement_rows_embedded: None,
            flushed: false,
            verdict: Some(DrainVerdict::NeverScraped),
        });
        let caveats = m.reuse_caveats();
        let unsettled = caveats
            .iter()
            .find(|c| c.contains("never proved its write path settled"))
            .unwrap_or_else(|| panic!("{caveats:?}"));
        assert!(unsettled.contains("no counters"), "{unsettled}");
        assert!(
            unsettled.contains(DrainVerdict::NeverScraped.as_str()),
            "the verdict is the only thing that distinguishes this from a server \
             that wrote nothing: {unsettled}"
        );
        assert!(
            !unsettled.contains('0'),
            "no digit may stand in for the counters that were never read: {unsettled}"
        );
    }

    #[test]
    fn a_missing_drain_verdict_is_itself_a_caveat() {
        let mut m = manifest();
        m.record_ingest(
            "conv-26",
            ConversationIngest {
                attempted: 419,
                stored: 419,
                failed: false,
            },
        );
        let caveats = m.reuse_caveats();
        assert!(
            caveats.iter().any(|c| c.contains("no drain verdict")),
            "{caveats:?}"
        );
    }

    #[test]
    fn a_failed_ingest_keeps_its_space_and_is_reported() {
        let mut m = manifest();
        m.record_drain(DrainBarrierStats::default());
        m.record_ingest(
            "conv-26",
            ConversationIngest {
                attempted: 419,
                stored: 0,
                failed: true,
            },
        );
        let caveats = m.reuse_caveats();
        assert!(
            caveats.iter().any(|c| c.contains("failed to ingest")),
            "{caveats:?}"
        );
    }

    #[test]
    fn a_conversation_that_stored_nothing_is_reported() {
        let mut m = manifest();
        m.record_drain(DrainBarrierStats::default());
        m.record_ingest(
            "conv-26",
            ConversationIngest {
                attempted: 419,
                stored: 0,
                failed: false,
            },
        );
        let caveats = m.reuse_caveats();
        assert!(
            caveats.iter().any(|c| c.contains("stored nothing")),
            "{caveats:?}"
        );
    }

    /// A space id is minted before the first write, so a manifest whose
    /// conversations carry no ingest outcome proves nothing about the
    /// haystack — including every manifest written before this field.
    #[test]
    fn a_space_with_no_recorded_ingest_is_unattested() {
        let mut m = manifest();
        m.record_drain(DrainBarrierStats::default());
        let caveats = m.reuse_caveats();
        assert!(
            caveats.iter().any(|c| c.contains("no recorded ingest")),
            "{caveats:?}"
        );
    }

    // ---- validation and durability ----

    #[test]
    fn an_empty_manifest_is_rejected() {
        let m = SpaceManifest::new("locomo", "127.0.0.1:9090").with_corpus(fingerprint());
        let err = m.validate().unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("no spaces"), "{err}");
    }

    #[test]
    fn a_malformed_space_id_is_rejected_at_load() {
        let path = temp_path("malformed");
        std::fs::write(
            &path,
            r#"{"benchmark":"locomo","endpoint":"e","spaces":{"conv-26":"nothex"}}"#,
        )
        .unwrap();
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
    }

    #[test]
    fn two_conversations_sharing_one_space_are_rejected() {
        let mut m = SpaceManifest::new("locomo", "127.0.0.1:9090").with_corpus(fingerprint());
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
    fn saving_without_a_fingerprint_is_refused() {
        let path = temp_path("unfingerprinted");
        let mut m = SpaceManifest::new("locomo", "127.0.0.1:9090");
        m.record("conv-26", [7u8; 16]);
        let err = m.save(&path).unwrap_err();
        assert!(err.to_string().contains("no corpus fingerprint"), "{err}");
        assert!(!path.exists(), "nothing may be written");
    }

    /// Two runs sharing one `persist_spaces` path: the second must not
    /// quietly become the corpus the next read-only run reuses.
    #[test]
    fn overwriting_a_different_corpus_is_refused() {
        let path = temp_path("clobber");
        manifest().save(&path).unwrap();
        let mut other = SpaceManifest::new("longmemeval-s", "127.0.0.1:9090").with_corpus(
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
        let mut again = SpaceManifest::new("locomo", "127.0.0.1:9090").with_corpus(fingerprint());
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
        assert!(!super::tmp_sibling(&path).exists());
        assert!(SpaceManifest::load(&path).is_ok());
        let _ = std::fs::remove_file(&path);
    }
}
