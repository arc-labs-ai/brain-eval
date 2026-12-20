//! LoCoMo (ACL 2024) — long conversational memory benchmark with
//! multi-hop, temporal, and adversarial categories.
//!
//! Paper: <https://arxiv.org/abs/2402.17753>.
//! Release: <https://github.com/snap-research/LoCoMo>.
//!
//! ## Shape
//!
//! Each LoCoMo *sample* is a single long conversation between two
//! speakers, broken into multiple sessions, paired with many QA
//! pairs that share that conversation as their haystack. Counted off
//! the canonical `locomo10.json`, it ships 10 samples — 19 to 32
//! sessions and 105 to 260 QA pairs each — for **1,986** questions in
//! total, split by category 1 → 282, 2 → 321, 3 → 96, 4 → 841,
//! 5 → 446.
//!
//! A count of ~1,540 for the same file is 1,986 − 446: the total after
//! dropping every category-5 question. That subtraction is the exclusion
//! the honest-scoring note below argues against, so 1,986 is the
//! denominator this crate reports against.
//!
//! We expand one sample into many [`EvalInstance`]s sharing the
//! same `conversation_id` so [`crate::bench::runner::EvalRunner`] ingests
//! the conversation once and queries it per-question.
//! The evaluator receives utterance text and separate source context for
//! each turn in numeric session order and original turn order.
//!
//! ## Categories
//!
//! LoCoMo tags each QA with a numeric category 1..=5:
//!
//! | Category | Description           | Maps to                     |
//! |----------|-----------------------|-----------------------------|
//! | 1        | Multi-hop             | `QuestionType::MultiHop`    |
//! | 2        | Temporal              | `QuestionType::Temporal`    |
//! | 3        | Open-domain           | `QuestionType::Other`       |
//! | 4        | Single-hop            | `QuestionType::SingleHop`   |
//! | 5        | Adversarial / unanswerable | `QuestionType::Adversarial` |
//!
//! The 1/4 pairing is the one that reads backwards and was wrong here until
//! `category_ids_follow_locomo_semantics` pinned it. In locomo10.json category
//! 1 carries a mean of 3.13 evidence turns with 97.9% of questions citing more
//! than one, and category 4 a mean of 1.07 with 94.5% citing exactly one — so
//! 1 is the multi-hop set and 4 the single-hop set, not the other way round.
//!
//! ## Honest-scoring note
//!
//! Category 5 is the abstention class — the correct answer is to
//! refuse. The Zep team [excluded category 5 from the
//! denominator](https://github.com/getzep/zep-papers/issues/5) while
//! still counting correct abstentions in the numerator, inflating
//! their reported LoCoMo score by ~25 points (0.833 reported vs.
//! 0.5844 corrected).
//!
//! `compute_full_metrics` includes every category in the denominator,
//! matching the standard protocol. The discrepancy is documented in
//! [`crate::bench::report::locomo_competitor_baselines`] so any report we
//! publish ships the call-out alongside the numbers.
//!
//! ## File layout
//!
//! `$BRAIN_EVAL_DATASETS_DIR/locomo/locomo10.json` — JSON array of
//! samples, each matching the wire shape below.
//!
//! ## Wire shape
//!
//! ```jsonc
//! [
//!   {
//!     "sample_id": "sample-0",
//!     "conversation": {
//!       "speaker_a": "Alice",
//!       "speaker_b": "Bob",
//!       "session_1_date_time": "1:56 pm on 8 May, 2023",
//!       "session_1": [
//!         {"speaker": "Alice", "text": "Hi Bob.", "dia_id": "D1:1"},
//!         {"speaker": "Bob",   "text": "Hey.", "dia_id": "D1:2"}
//!       ],
//!       "session_2": [ ... ]
//!     },
//!     "qa": [
//!       {
//!         "question": "Who did Alice greet first?",
//!         "answer":   "Bob",
//!         "category": 1
//!       }
//!     ]
//!   }
//! ]
//! ```

use std::path::Path;

use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::EvalInstance;
use crate::bench::datasets::EvidenceKind;
use crate::bench::report::shape::DatasetBundle;
use crate::bench::score::metrics::SignalMetric;

mod category;
mod dates;
mod sessions;
mod wire;

pub use dates::parse_locomo_datetime;

use wire::LocomoSample;

/// LoCoMo — drives the hybrid path under multi-hop / adversarial load.
pub struct LocomoBenchmark;

impl Benchmark for LocomoBenchmark {
    /// LoCoMo expects free-form answers, so no gold string is a verbatim
    /// substring of the memory that stores it; reliable scoring needs an LLM
    /// judge and the heuristic judge is a directional signal only.
    fn signal_metric(&self) -> SignalMetric {
        SignalMetric::ContextRecall
    }
    fn id(&self) -> &'static str {
        "locomo"
    }

    /// Every question cites the `dia_id`s its answer is grounded in.
    fn evidence(&self) -> EvidenceKind {
        EvidenceKind::Turns
    }

    fn display_name(&self) -> &'static str {
        "LoCoMo (ACL 2024)"
    }

    fn url(&self) -> &'static str {
        "https://arxiv.org/abs/2402.17753"
    }

    /// The loaded corpus is the whole file: a sample whose conversation
    /// cannot be read in full fails the load, naming the file, the sample and
    /// the session, so no run measures fewer sessions than the file holds.
    fn load(&self, datasets_dir: &Path) -> Result<Vec<EvalInstance>, EvalError> {
        let mut instances = Vec::new();
        self.visit_instances(datasets_dir, &mut |instance| instances.push(instance))?;
        Ok(instances)
    }

    fn visit_instances(
        &self,
        datasets_dir: &Path,
        emit: &mut dyn FnMut(EvalInstance),
    ) -> Result<Vec<DatasetBundle>, EvalError> {
        let path = datasets_dir.join("locomo").join("locomo10.json");
        Ok(vec![visit_file(&path, emit)?])
    }

    fn dataset_files(&self, datasets_dir: &Path) -> Vec<std::path::PathBuf> {
        vec![datasets_dir.join("locomo").join("locomo10.json")]
    }
}

/// Load every instance of the LoCoMo file at `path`, in file order.
///
/// # Errors
///
/// Returns [`EvalError::DatasetNotFound`] when the file is missing and
/// [`EvalError::ParseError`] when a sample cannot be read.
pub fn load_file(path: &Path) -> Result<Vec<EvalInstance>, EvalError> {
    let mut instances = Vec::new();
    visit_file(path, &mut |instance| instances.push(instance))?;
    Ok(instances)
}

fn visit_file(path: &Path, emit: &mut dyn FnMut(EvalInstance)) -> Result<DatasetBundle, EvalError> {
    let mut sample_instances = Vec::new();
    super::visit_json_array(path, |sample: LocomoSample| {
        sample
            .expand_into(&mut sample_instances)
            .map_err(|reason| super::parse_error(path, reason))?;
        sample_instances.drain(..).for_each(&mut *emit);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// This module's own doc comment, flattened to one line with
    /// digit-grouping commas removed so `1,986` reads as a single number.
    fn module_doc_comment() -> String {
        let prose = include_str!("mod.rs")
            .lines()
            .take_while(|line| line.starts_with("//!"))
            .map(|line| line.trim_start_matches("//!").trim())
            .collect::<Vec<_>>()
            .join(" ");
        let chars: Vec<char> = prose.chars().collect();
        chars
            .iter()
            .enumerate()
            .filter(|&(i, &c)| {
                c != ','
                    || i == 0
                    || !chars[i - 1].is_ascii_digit()
                    || !chars.get(i + 1).is_some_and(|next| next.is_ascii_digit())
            })
            .map(|(_, &c)| c)
            .collect()
    }

    /// Every run of digits in `text`, in order of appearance.
    fn integers(text: &str) -> Vec<u32> {
        text.split(|c: char| !c.is_ascii_digit())
            .filter_map(|run| run.parse().ok())
            .collect()
    }

    /// `text` up to its first sentence or clause break — the numbers being
    /// read belong to one clause each, and the doc comment continues with
    /// unrelated figures (evidence-turn means, competitor scores).
    fn clause(text: &str) -> &str {
        text.split(['.', ':']).next().unwrap_or(text)
    }

    /// The question counts in this module's docs, read back out of the doc
    /// comment and pinned against each other.
    ///
    /// The figures themselves are right against `locomo10.json`; the
    /// arithmetic between them in the prose is what went wrong — the docs
    /// quoted ~1,540 as the size of the file, while 1,540 is the file minus
    /// the 446 category-5 questions, the exclusion the honest-scoring note
    /// rejects. Reading the numbers out of the source is what makes that
    /// failure reachable: the same assertions over consts declared in the test
    /// body pin the test against itself and pass whatever the docs say.
    ///
    /// Hermetic on purpose. The claim under test is the prose's internal
    /// arithmetic, not the dataset — no test in this crate opens a dataset
    /// file, because the datasets are a cache download neither CI nor a fresh
    /// checkout has, and this crate has no `#[ignore]` convention to hang a
    /// conditional read on.
    #[test]
    fn locomo10_question_counts_in_docs_are_consistent() {
        let docs = module_doc_comment();

        // "... for **1,986** questions in total, split by category
        //  1 -> 282, 2 -> 321, 3 -> 96, 4 -> 841, 5 -> 446."
        let (before_total, split) = docs
            .split_once("questions in total")
            .expect("the docs must state a question total");
        let total = *integers(before_total)
            .last()
            .expect("the stated total must be a number");
        let listed = integers(clause(split));
        assert_eq!(
            listed.len(),
            10,
            "the per-category split must read as five `<category> -> <count>` pairs: {listed:?}"
        );
        let ids: Vec<u32> = listed.iter().step_by(2).copied().collect();
        let counts: Vec<u32> = listed.iter().skip(1).step_by(2).copied().collect();
        assert_eq!(
            ids,
            vec![1, 2, 3, 4, 5],
            "the split must label categories 1..=5 in order"
        );
        assert_eq!(
            counts.iter().sum::<u32>(),
            total,
            "the per-category counts must sum to the total the docs quote"
        );

        // "A count of ~1,540 for the same file is 1,986 - 446: ..."
        let (_, subtraction) = docs
            .split_once("A count of ~")
            .expect("the docs must account for the ~1,540 figure");
        let subtraction = integers(clause(subtraction));
        assert_eq!(
            subtraction.len(),
            3,
            "the ~1,540 clause must read as `<excluded> ... is <total> - <category 5>`: \
             {subtraction:?}"
        );
        assert_eq!(
            subtraction[1], total,
            "the subtraction must start from the total stated above"
        );
        assert_eq!(
            subtraction[2], counts[4],
            "the subtraction must remove the stated category-5 count"
        );
        assert_eq!(
            total - counts[4],
            subtraction[0],
            "~1,540 is the total minus category 5, not the size of the file"
        );
    }

    #[test]
    fn missing_dataset_returns_not_found() {
        let tmp = std::env::temp_dir().join("definitely-not-there-locomo");
        let err = LocomoBenchmark.load(&tmp).unwrap_err();
        assert!(matches!(err, EvalError::DatasetNotFound { .. }));
    }

    /// A `session_<N>` the loader cannot read fails the load, and the error
    /// names both the file and the session.
    ///
    /// The alternative the loader used to take was to skip it, which is the
    /// only way the ingested corpus could come out shorter than the file with
    /// nothing in the run saying so — and a short corpus scores lower in a way
    /// no figure in the report separates from a model result.
    #[test]
    fn a_malformed_session_fails_the_load_and_names_it() {
        // The pid keeps two concurrent `cargo test` invocations apart: a
        // fixed path lets one run delete the dataset the other is loading,
        // and the loser reports a parse error it never wrote.
        let root =
            std::env::temp_dir().join(format!("brain-eval-locomo-corrupt-{}", std::process::id()));
        std::fs::create_dir_all(root.join("locomo")).expect("create test dataset dir");
        let path = root.join("locomo/locomo10.json");
        std::fs::write(
            &path,
            br#"[
              {
                "sample_id": "sample-0",
                "conversation": {
                  "session_1": [{"speaker": "Alice", "text": "s1"}],
                  "session_2": {"speaker": "Alice", "text": "not an array"}
                },
                "qa": [{"question": "q", "answer": "a", "category": 1}]
              }
            ]"#,
        )
        .expect("write dataset with one unreadable session");

        let err = LocomoBenchmark.load(&root).expect_err(
            "a session that is not an array of turns must fail the load, \
             not shorten the corpus silently",
        );
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(root.join("locomo"));
        let _ = std::fs::remove_dir(&root);

        let EvalError::ParseError { path, reason } = err else {
            panic!("expected a parse error naming the file, got {err}");
        };
        assert!(
            path.ends_with("locomo10.json"),
            "the error must name the dataset file: {path}"
        );
        assert!(
            reason.contains("session_2"),
            "the error must name the session that could not be read: {reason}"
        );
        assert!(
            reason.contains("sample-0"),
            "the error must name the sample the session belongs to: {reason}"
        );
    }
}
