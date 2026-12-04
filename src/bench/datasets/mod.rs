//! Dataset implementations.
//!
//! One module per dataset.
//!
//! | Module | Benchmark | Year | Questions | Notes |
//! |---|---|---|---|---|
//! | [`smoke`]        | Smoke (Aurora) | —    | 12    | Compiled-in; zero download; fast inner-loop Recall@1 canary. 12 questions over an 18-memory corpus. |
//! | [`lexical_stress`]| Lexical stress | —    | 12    | Compiled-in; question shares no token with gold/memory — proves semantic, not substring, retrieval. |
//! | [`paraphrase_stress`]| Paraphrase stress | — | 39 | Compiled-in; procedurally-generated triples whose question shares no token with its gold, plus 40 distractors — anti-overfit retrieval probe. The no-overlap property is the question-to-gold one: 31 of the 40 distractors deliberately reuse a name a question also asks about, separated only by a `-Dnn` suffix. |
//! | [`supersession_stress`]| Supersession stress | — | 40 | Compiled-in; 20 generated OLD→NEW updates, two questions each; current-vs-prior probes knowledge-update direction. |
//! | [`rule_execution`]| Rule execution | — | 32 | Compiled-in; seeded rules, same-topic distractors, and concrete application questions. |
//! | [`dmr`]          | DMR (MemGPT)   | 2023 | 500? | Single-hop fact retrieval; simplest shape. **Count unverified** — see below. |
//! | [`longmemeval`]  | LongMemEval-S  | 2025 | 500   | Multi-session, multi-dimension; heuristic-judge is directional, LLM judge for honest numbers. |
//! | [`locomo`]       | LoCoMo         | 2024 | 1,986 | Multi-hop, temporal, adversarial; samples expand to many instances. |
//! | [`beam`]         | BEAM-100K      | 2025 | 320  | 20 shared conversations, 16 questions each; eight graded abilities at 40 questions apiece. Counted off the converted file. |
//!
//! ## Where these counts come from
//!
//! A count in the table above is only worth as much as the file it was taken
//! off. The compiled-in sets are counted from their own generators, so they
//! are exact by construction and pinned by a test in each module. Of the
//! file-backed four:
//!
//! - **LongMemEval-S — 500, counted.** From `longmemeval_s.json` as fetched
//!   by `scripts/fetch-datasets.sh`. Its per-type split is in
//!   [`longmemeval`], along with the 30 abstention rows the release marks with
//!   an `_abs` id suffix rather than a `question_type`.
//! - **LoCoMo — 1,986, counted.** From `locomo10.json`. The figure once
//!   quoted here was ~1,540, which is 1,986 − 446: the total after dropping
//!   every category-5 question. [`locomo`] argues against that exclusion, so
//!   quoting it as the size of the file contradicted the module that owns it.
//! - **DMR — unverified.** Nothing is published in our normalized shape;
//!   `fetch-datasets.sh` asks for a manual conversion, and no `dmr/dmr.jsonl`
//!   exists in the local dataset cache. The 500 is the figure the MemGPT paper
//!   reports, not one measured off a file here.
//! - **BEAM-100K — 320, counted.** Conversion is manual:
//!   `scripts/convert-beam.py` turns a parquet release into
//!   `beam/beam-100K.jsonl`. The 320 is counted off that file, not off a
//!   fixture. The release holds 400 questions at exactly 40 per ability
//!   across ten abilities; the conversion drops the 80
//!   `instruction_following` and `preference_following` questions, which ship
//!   a compliance rubric rather than a gold answer this harness can judge,
//!   leaving eight abilities at 40 apiece. What stays unverified is which
//!   ability label means which
//!   [`crate::bench::core::instance::QuestionType`], but not for want of
//!   evidence pointers: 276 of the 320 reach the loader with a non-empty
//!   `source_chat_ids` and 240 with a reference list, so the per-category
//!   evidence count that settled LoCoMo's mapping is available to run. See
//!   [`beam`] for the pointer fields per ability, and for the session date
//!   every turn of a session carries.
//!
//! Follow-ups: BEAM (1M–10M scale).

pub mod beam;
pub mod dmr;
pub mod lexical_stress;
pub mod locomo;
pub mod longmemeval;
pub mod matrix;
pub mod paraphrase_stress;
pub mod pin;
pub mod rule_execution;
pub mod smoke;
pub mod supersession_stress;

pub use pin::{
    contamination_report, pin_instances, verify_pin, ContaminationReport, DatasetPin, PinMismatch,
};

use std::path::Path;

use crate::bench::core::benchmark::{Benchmark, EvalError};

/// Every benchmark this crate ships, in matrix order.
///
/// The one registry of them. A dataset absent from here is absent from the
/// offline matrix and from the cross-dataset declaration checks in
/// [`crate::bench::datasets`], so it ships without either.
fn all_benchmarks() -> [Box<dyn Benchmark>; 9] {
    [
        Box::new(crate::bench::datasets::smoke::SmokeBenchmark),
        Box::new(crate::bench::datasets::lexical_stress::LexicalStressBenchmark),
        Box::new(crate::bench::datasets::paraphrase_stress::ParaphraseStressBenchmark),
        Box::new(crate::bench::datasets::supersession_stress::SupersessionStressBenchmark),
        Box::new(crate::bench::datasets::rule_execution::RuleExecutionBenchmark),
        Box::new(crate::bench::datasets::dmr::DmrBenchmark),
        Box::new(crate::bench::datasets::longmemeval::LongMemEvalS),
        Box::new(crate::bench::datasets::locomo::LocomoBenchmark),
        Box::new(crate::bench::datasets::beam::BeamBenchmark),
    ]
}

/// Read a dataset file's bytes. Distinguishes a genuinely-missing file
/// ([`EvalError::DatasetNotFound`]) from any other IO failure —
/// permissions, a directory where a file was expected, etc. — which must
/// surface as [`EvalError::ParseError`] rather than being misreported as
/// "dataset not found". Shared by every file-backed loader
/// ([`beam`], [`dmr`], [`locomo`], [`longmemeval`]).
fn read_dataset_file(path: &Path) -> Result<Vec<u8>, EvalError> {
    std::fs::read(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            EvalError::DatasetNotFound {
                path: path.display().to_string(),
            }
        } else {
            EvalError::ParseError {
                path: path.display().to_string(),
                reason: format!("could not read dataset: {e}"),
            }
        }
    })
}

mod digest {
    use sha2::{Digest, Sha256};

    /// SHA256 of the exact source bytes used by an evaluation artifact.
    pub struct ContentDigest {
        bytes: [u8; 32],
    }

    impl ContentDigest {
        /// Compute the digest of the supplied bytes.
        #[must_use]
        pub fn from_bytes(bytes: &[u8]) -> Self {
            let digest = Sha256::digest(bytes);
            let mut hash_bytes = [0; 32];
            hash_bytes.copy_from_slice(&digest);
            Self { bytes: hash_bytes }
        }

        /// Consume the digest into 64 lowercase hexadecimal characters.
        #[must_use]
        pub fn into_hex(self) -> String {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            let mut encoded = String::with_capacity(64);
            for byte in self.bytes {
                encoded.push(char::from(HEX[usize::from(byte >> 4)]));
                encoded.push(char::from(HEX[usize::from(byte & 0x0f)]));
            }
            encoded
        }
    }
}

pub use digest::ContentDigest;

/// Parse one JSON value per non-empty, non-`#`-comment line — the
/// row-oriented JSONL shape some dataset releases ship instead of a
/// single JSON array. A parse failure reports the 1-based line number so
/// a malformed row is easy to find in a 500+ line release file.
fn parse_jsonl<T: serde::de::DeserializeOwned>(
    text: &str,
    path: &Path,
) -> Result<Vec<T>, EvalError> {
    let mut out = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let row: T = serde_json::from_str(trimmed).map_err(|e| EvalError::ParseError {
            path: path.display().to_string(),
            reason: format!("line {}: {e}", lineno + 1),
        })?;
        out.push(row);
    }
    Ok(out)
}

#[cfg(test)]
mod hash_tests {
    use super::ContentDigest;

    #[test]
    fn content_digest_matches_standard_sha256_lowercase_hex() {
        for (bytes, expected) in [
            (
                b"".as_slice(),
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                b"abc".as_slice(),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
        ] {
            let encoded = ContentDigest::from_bytes(bytes).into_hex();
            assert_eq!(encoded, expected);
            assert_eq!(encoded.len(), 64);
            assert!(encoded
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()));
        }
    }

    #[test]
    fn identical_dataset_bytes_have_stable_hashes() {
        assert_eq!(
            ContentDigest::from_bytes(b"same").into_hex(),
            ContentDigest::from_bytes(b"same").into_hex()
        );
    }

    #[test]
    fn changed_dataset_bytes_have_different_hashes() {
        assert_ne!(
            ContentDigest::from_bytes(b"before").into_hex(),
            ContentDigest::from_bytes(b"after").into_hex()
        );
    }
}

/// What every dataset must declare consistently about how it can be graded.
#[cfg(test)]
mod declaration_tests {
    use super::all_benchmarks;
    use crate::bench::score::metrics::SignalMetric;

    /// A benchmark may be graded without composing an answer exactly when its
    /// gold is a verbatim substring of the memory that stores it, which is
    /// also the condition that makes `SignalMetric::SubstringRecall` the
    /// figure to read: under it both the metric and the judge reduce to "did
    /// the target memory surface?". Every other benchmark's gold is prose
    /// that has to be composed before a verdict means anything, and its
    /// `signal_metric()` says so by naming anything else.
    ///
    /// So the two ids below are closed by that condition rather than by
    /// taste. `smoke` states as a design rule that each answer is a verbatim
    /// substring of its target memory and of no other, and `dmr` is
    /// single-hop fact retrieval. BEAM is the incident this pins: free-form
    /// `ideal_response` prose claiming it could be scored on retrieval alone.
    #[test]
    fn only_substring_gold_benchmarks_read_substring_recall() {
        let benchmarks = all_benchmarks();
        let substring_gold: Vec<&str> = benchmarks
            .iter()
            .filter(|benchmark| benchmark.signal_metric() == SignalMetric::SubstringRecall)
            .map(|benchmark| benchmark.id())
            .collect();
        assert_eq!(
            substring_gold,
            ["smoke", "dmr"],
            "a benchmark reads SubstringRecall only when every one of its gold strings is a \
             verbatim substring of the memory that stores it; any other gold has to have an \
             answer composed before a verdict means anything",
        );
    }

    /// The rule above is only as wide as the registry it reads, so the
    /// registry must hold every dataset module that ships a `Benchmark`.
    #[test]
    fn the_registry_covers_every_dataset_module() {
        let declared = include_str!("mod.rs")
            .lines()
            .filter_map(|line| line.strip_prefix("pub mod "))
            .filter_map(|line| line.strip_suffix(';'))
            // `pin` is the contamination check and `matrix` the inventory;
            // neither is a benchmark.
            .filter(|module| !matches!(*module, "pin" | "matrix"))
            .count();
        assert_eq!(
            all_benchmarks().len(),
            declared,
            "every dataset module but `pin` and `matrix` must be in the registry"
        );
    }
}
