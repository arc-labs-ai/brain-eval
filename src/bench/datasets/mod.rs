//! Dataset implementations.
//!
//! One module per dataset, plus what every dataset shares: the evidence a
//! question cites ([`Evidence`]) and the selection of the questions a run
//! scores ([`SelectedInstances`]).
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
//!   [`crate::domain::QuestionType`], but not for want of
//!   evidence pointers: 276 of the 320 reach the loader with a non-empty
//!   `source_chat_ids` and 240 with a reference list, so the per-category
//!   evidence count that settled LoCoMo's mapping is available to run. See
//!   [`beam`] for the pointer fields per ability, and for the session date
//!   every turn of a session carries.
//!
//! Follow-ups: BEAM (1M–10M scale).

pub mod beam;
pub mod dmr;
mod evidence;
pub mod lexical_stress;
pub mod locomo;
pub mod longmemeval;
pub mod matrix;
pub mod paraphrase_stress;
pub mod pin;
pub mod rule_execution;
mod selection;
pub mod smoke;
pub mod supersession_stress;

pub use evidence::{parse_turn_refs, Evidence, EvidenceKind, Reach, TurnReach, TurnRef};
pub use pin::{
    contamination_report, pin_instances, verify_pin, ContaminationReport, DatasetPin, PinMismatch,
};
pub use selection::{
    answerable_under, smallest_cap, survey, Admission, SelectedInstances, SelectionSurvey,
};

use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use serde::de::{DeserializeOwned, Error, SeqAccess, Visitor};
use serde::Deserializer;

use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::report::shape::DatasetBundle;
use digest::DigestReader;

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

const DATASET_BUFFER_BYTES: usize = 64 * 1024;

fn visit_file(
    path: &Path,
    parse: impl FnOnce(&mut BufReader<DigestReader<File>>) -> Result<(), EvalError>,
) -> Result<DatasetBundle, EvalError> {
    let file = File::open(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            EvalError::DatasetNotFound {
                path: path.display().to_string(),
            }
        } else {
            parse_error(path, format!("could not read dataset: {error}"))
        }
    })?;
    // All successful parsers read through EOF. Digest the raw source below
    // the buffer, including whitespace and JSONL comment lines.
    let mut reader = BufReader::with_capacity(DATASET_BUFFER_BYTES, DigestReader::new(file));
    parse(&mut reader)?;
    let (digest, size_bytes) = reader.into_inner().finish();
    Ok(DatasetBundle {
        path: path.display().to_string(),
        size_bytes,
        sha256: digest.into_hex(),
    })
}

fn parse_error(path: &Path, reason: String) -> EvalError {
    EvalError::ParseError {
        path: path.display().to_string(),
        reason,
    }
}

fn visit_json_array<T: DeserializeOwned>(
    path: &Path,
    visit: impl FnMut(T) -> Result<(), EvalError>,
) -> Result<DatasetBundle, EvalError> {
    visit_file(path, |reader| read_json_array(reader, path, visit))
}

fn visit_jsonl<T: DeserializeOwned>(
    path: &Path,
    visit: impl FnMut(T) -> Result<(), EvalError>,
) -> Result<DatasetBundle, EvalError> {
    visit_file(path, |reader| read_jsonl(reader, path, 0, visit))
}

fn visit_json_array_or_lines<T: DeserializeOwned>(
    path: &Path,
    visit: impl FnMut(T) -> Result<(), EvalError>,
) -> Result<DatasetBundle, EvalError> {
    visit_file(path, |reader| read_json_array_or_lines(reader, path, visit))
}

fn read_json_array_or_lines<T: DeserializeOwned>(
    mut reader: impl BufRead,
    path: &Path,
    visit: impl FnMut(T) -> Result<(), EvalError>,
) -> Result<(), EvalError> {
    let mut skipped_lines = 0;
    loop {
        let bytes = reader
            .fill_buf()
            .map_err(|error| parse_error(path, format!("could not read dataset: {error}")))?;
        if bytes.is_empty() {
            return Ok(());
        }
        let first = bytes
            .iter()
            .copied()
            .find(|byte| !matches!(byte, b' ' | b'\t' | b'\r' | b'\n'));
        match first {
            Some(b'[') => return read_json_array(reader, path, visit),
            Some(_) => return read_jsonl(reader, path, skipped_lines, visit),
            None => {
                skipped_lines += bytes.iter().filter(|&&byte| byte == b'\n').count();
                let consumed = bytes.len();
                reader.consume(consumed);
            }
        }
    }
}

struct DatasetRows<'a, T> {
    visit: &'a mut dyn FnMut(T) -> Result<(), EvalError>,
    row_error: &'a mut Option<EvalError>,
}

impl<'de, T: DeserializeOwned> Visitor<'de> for DatasetRows<'_, T> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an array of dataset rows")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut rows: A) -> Result<(), A::Error> {
        while let Some(row) = rows.next_element()? {
            if let Err(error) = (self.visit)(row) {
                *self.row_error = Some(error);
                return Err(A::Error::custom("invalid dataset row"));
            }
        }
        Ok(())
    }
}

fn read_json_array<T: DeserializeOwned>(
    reader: impl Read,
    path: &Path,
    mut visit: impl FnMut(T) -> Result<(), EvalError>,
) -> Result<(), EvalError> {
    let mut row_error = None;
    let mut deserializer = serde_json::Deserializer::from_reader(reader);
    deserializer
        .deserialize_seq(DatasetRows {
            visit: &mut visit,
            row_error: &mut row_error,
        })
        .and_then(|()| deserializer.end())
        .map_err(|error| row_error.unwrap_or_else(|| parse_error(path, error.to_string())))
}

/// Visit each non-empty JSONL record, skipping lines that start with `#`.
fn read_jsonl<T: DeserializeOwned>(
    mut reader: impl BufRead,
    path: &Path,
    mut line_number: usize,
    mut visit: impl FnMut(T) -> Result<(), EvalError>,
) -> Result<(), EvalError> {
    let mut bytes = Vec::new();
    loop {
        let read = reader
            .read_until(b'\n', &mut bytes)
            .map_err(|error| parse_error(path, format!("could not read dataset: {error}")))?;
        if read == 0 {
            return Ok(());
        }
        line_number += 1;
        let text = std::str::from_utf8(&bytes).map_err(|error| {
            parse_error(path, format!("line {line_number}: non-UTF-8: {error}"))
        })?;
        let trimmed = text.trim();
        if !trimmed.is_empty() && !trimmed.starts_with('#') {
            let row = serde_json::from_str(trimmed)
                .map_err(|error| parse_error(path, format!("line {line_number}: {error}")))?;
            visit(row)?;
        }
        bytes.clear();
    }
}

mod digest {
    use std::io::{self, Read};

    use sha2::{Digest, Sha256};

    /// SHA256 of the exact source bytes used by an evaluation artifact.
    pub struct ContentDigest {
        bytes: [u8; 32],
    }

    impl ContentDigest {
        /// Compute the digest of the supplied bytes.
        #[must_use]
        pub fn from_bytes(bytes: &[u8]) -> Self {
            Self {
                bytes: Sha256::digest(bytes).into(),
            }
        }

        /// Compute the digest and the size of the consumed byte stream.
        pub fn from_reader(reader: impl Read) -> io::Result<(Self, u64)> {
            let mut reader = DigestReader::new(reader);
            let mut buffer = [0; super::DATASET_BUFFER_BYTES];
            loop {
                match reader.read(&mut buffer) {
                    Ok(0) => return Ok(reader.finish()),
                    Ok(_) => {}
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(error) => return Err(error),
                }
            }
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

    pub struct DigestReader<R> {
        inner: R,
        digest: Sha256,
        size: u64,
    }

    impl<R> DigestReader<R> {
        pub fn new(inner: R) -> Self {
            Self {
                inner,
                digest: Sha256::new(),
                size: 0,
            }
        }

        pub fn finish(self) -> (ContentDigest, u64) {
            (
                ContentDigest {
                    bytes: self.digest.finalize().into(),
                },
                self.size,
            )
        }
    }

    impl<R: Read> Read for DigestReader<R> {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            let size = self.inner.read(buffer)?;
            self.digest.update(&buffer[..size]);
            self.size += size as u64;
            Ok(size)
        }
    }
}

pub use digest::ContentDigest;

#[cfg(test)]
fn parse_jsonl<T: serde::de::DeserializeOwned>(
    text: &str,
    path: &Path,
) -> Result<Vec<T>, EvalError> {
    let mut out = Vec::new();
    read_jsonl(text.as_bytes(), path, 0, |row| {
        out.push(row);
        Ok(())
    })?;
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
            let (from_reader, size) = ContentDigest::from_reader(bytes).expect("read");
            assert_eq!(from_reader.into_hex(), expected);
            assert_eq!(size, bytes.len() as u64);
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
