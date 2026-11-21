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
//! | [`beam`]         | BEAM-100K      | 2025 | 400  | 20 shared conversations, 20 questions each; ten abilities at 40 questions apiece. Counted off the converted file. |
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
//! - **BEAM-100K — counted, but its category mapping cannot be checked.**
//!   Conversion is manual: `scripts/convert-beam.py` turns a parquet release
//!   into `beam/beam-100K.jsonl`. The 400 is counted off that file, not off a
//!   fixture. What stays unverified is which ability label means which
//!   [`crate::bench::core::instance::QuestionType`]: BEAM ships no evidence
//!   pointers, so the per-category evidence count that settled LoCoMo's
//!   mapping is unavailable for this dataset.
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

use crate::bench::core::benchmark::EvalError;

/// Read a dataset file's bytes. Distinguishes a genuinely-missing file
/// ([`EvalError::DatasetNotFound`]) from any other IO failure —
/// permissions, a directory where a file was expected, etc. — which must
/// surface as [`EvalError::ParseError`] rather than being misreported as
/// "dataset not found". Shared by every file-backed loader
/// ([`beam`], [`dmr`], [`locomo`], [`longmemeval`]).
pub(crate) fn read_dataset_file(path: &Path) -> Result<Vec<u8>, EvalError> {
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

/// Hash the exact bytes loaded from disk so a report identifies the data that
/// was actually evaluated, rather than only naming a dataset release.
#[must_use]
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(bytes);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Parse one JSON value per non-empty, non-`#`-comment line — the
/// row-oriented JSONL shape some dataset releases ship instead of a
/// single JSON array. A parse failure reports the 1-based line number so
/// a malformed row is easy to find in a 500+ line release file.
pub(crate) fn parse_jsonl<T: serde::de::DeserializeOwned>(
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
    use super::sha256_hex;

    #[test]
    fn identical_dataset_bytes_have_stable_hashes() {
        assert_eq!(sha256_hex(b"same"), sha256_hex(b"same"));
    }

    #[test]
    fn changed_dataset_bytes_have_different_hashes() {
        assert_ne!(sha256_hex(b"before"), sha256_hex(b"after"));
    }
}
