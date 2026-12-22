//! LongMemEval (ICLR 2025) — the de-facto agent-memory benchmark.
//!
//! Paper: <https://arxiv.org/abs/2410.10813>.
//! Release: <https://github.com/xiaowu0162/LongMemEval>.
//!
//! ## What it tests
//!
//! Counted off the `longmemeval_s.json` this crate reads (the
//! `longmemeval-cleaned` snapshot `scripts/fetch-datasets.sh` pulls), the
//! `_s` (Small) release is **500** questions, each backed by its own
//! multi-session conversation "haystack": 23,867 sessions and 246,750 turns
//! in all, 38 to 62 sessions per question (mean 47.7).
//!
//! Six `question_type` values appear in that file, and these are their
//! counts:
//!
//! | `question_type`             | Count | Maps to                       |
//! |-----------------------------|-------|-------------------------------|
//! | `multi-session`             | 133   | `QuestionType::MultiHop`      |
//! | `temporal-reasoning`        | 133   | `QuestionType::Temporal`      |
//! | `knowledge-update`          | 78    | `QuestionType::KnowledgeUpdate` |
//! | `single-session-user`       | 70    | `QuestionType::SingleHop`     |
//! | `single-session-assistant`  | 56    | `QuestionType::SingleHop`     |
//! | `single-session-preference` | 30    | `QuestionType::Preference`    |
//!
//! That mapping is **checked against the file**, not taken from the paper's
//! prose, by counting distinct `answer_session_ids` per type — the evidence
//! pointer, and the same check that caught LoCoMo's reversed multi-hop /
//! single-hop pairing. Over the 470 non-abstention rows:
//!
//! | `question_type`             | Mean evidence sessions | Cite > 1 |
//! |-----------------------------|-----------------------:|---------:|
//! | `multi-session`             | 2.61                   | 100%     |
//! | `temporal-reasoning`        | 2.20                   | 84.3%    |
//! | `knowledge-update`          | 2.00                   | 100%     |
//! | `single-session-user`       | 1.00                   | 0%       |
//! | `single-session-assistant`  | 1.00                   | 0%       |
//! | `single-session-preference` | 1.00                   | 0%       |
//!
//! The three `single-session-*` types cite exactly one session every time and
//! the other three almost never do, so the single-hop / multi-hop split is the
//! right way round. `knowledge-update` citing exactly two is the old value and
//! the new one. The two `single-session-*` variants differ only in who stated
//! the fact — their `has_answer` evidence turns (the ones marked `true`) are
//! 64 user / 2 assistant and 51 assistant / 5 user respectively — which is
//! why both are single-hop.
//!
//! ## Abstention is an id suffix, not a `question_type`
//!
//! The string `"abstention"` appears **zero** times as a `question_type` in
//! `longmemeval_s.json`. The release marks its 30 abstention questions by
//! suffixing the `question_id` with `_abs`, and leaves `question_type` set to
//! whichever dimension the question would have belonged to (`multi-session`
//! 12, `single-session-user` 6, `temporal-reasoning` 6, `knowledge-update`
//! 6). Reading only `question_type` therefore types every abstention question
//! as something else and files its result under the wrong dimension — the
//! `abstention` row of a report comes out empty while 30 questions that
//! should be in it inflate four other rows.
//!
//! `map_question_type` reads the suffix, which
//! `abstention_is_marked_by_the_question_id_suffix` pins.
//!
//! Unlike LoCoMo's category 5, the `answer` field on these rows is already
//! the refusal, which is exactly what the judge's unanswerable rule wants.
//! Of the 30, 6 read "You did not mention this information…" and 23 "The
//! information provided is not enough…" — 29 in one of those two forms. So
//! the grading target is the shipped `answer`, untouched; only the dimension
//! was wrong.
//!
//! The thirtieth, `80ec1f4f_abs`, is malformed in the release itself:
//! `"0. You did not mention visitng any museum in December"` — a stray
//! `"0. "` prefix and a misspelling, both shipped. It is still a refusal, so
//! it grades like the other 29 and the conclusion above holds for all 30.
//! It is also why these strings cannot be matched exactly: an oracle keyed
//! on the two sentence forms silently drops this row.
//!
//! ## Sessions arrive out of chronological order
//!
//! `haystack_dates[i]` timestamps `haystack_sessions[i]`, and in 211 of the
//! 500 rows that array is not in date order: 3,167 of the 23,367 adjacent
//! session pairs are inverted. Every single inversion is *within one day* —
//! the day sequence is sorted in all 500 rows, so the release ordered
//! sessions by calendar day and left the clock time inside a day alone.
//!
//! Ingest order determines the server's `FollowedBy` narrative chain. Each
//! turn carries its session's civil `created_at` in source context. A
//! timestamp with a clock has minute precision and a bare date has day
//! precision. The release supplies no timezone.
//!
//! The sort is **stable**, and it only runs when the file hands us a complete,
//! fully parseable chronology (`haystack_dates` the same length as
//! `haystack_sessions`, every entry parsing). Sixty adjacent pairs in
//! `longmemeval_s.json` carry identical timestamps; stability keeps those in
//! release order. If a session has day precision, sessions on that day keep
//! their release order. Rows with incomplete chronology are ingested in
//! source order. Valid, aligned dates still supply `created_at`.
//!
//! ## File layout
//!
//! `$BRAIN_EVAL_DATA_DIR/longmemeval/longmemeval_s.json` — a single
//! JSON file containing an array of objects, each matching the wire
//! shape below.
//!
//! ## Wire shape (per the LongMemEval release)
//!
//! A haystack session is a list of `{role, content}` turns. Parallel
//! `haystack_session_ids` and `haystack_dates` arrays supply source session IDs
//! and dates. The loader assigns evaluator session numbers after ordering.
//! Ingest receives the original role as `creator`, the utterance as `content`,
//! and a source ID based on the question and the original session and turn
//! positions. `source.part_of` identifies the supplied session or its original
//! position. An explicit `recipient` supplies a primary audience member.
//!
//! ```jsonc
//! {
//!   "question_id":         "abc-001",
//!   "question_type":       "multi-session",
//!   "question":            "When did the user move to Berlin?",
//!   "question_date":       "2023/05/30 (Tue) 23:40",
//!   "answer":              "March 2024",
//!   "answer_session_ids":  ["s-1"],
//!   "haystack_session_ids": ["s-1"],
//!   "haystack_dates":      ["2023/05/20 (Sat) 02:21"],
//!   "haystack_sessions": [
//!     [
//!       {"role": "user",      "content": "I'm planning a move."},
//!       {"role": "assistant", "content": "Where to?", "has_answer": true}
//!     ]
//!   ]
//! }
//! ```
//!
//! Kept as the question's [`crate::bench::datasets::Evidence::Sessions`], never
//! ingested; the eval still grades on the answer, not on which session held it:
//!
//! - `answer_session_ids` — present and non-empty on all 500 rows, abstention
//!   included, and every id in it is also in `haystack_session_ids`. A turn
//!   cap answers a question once every cited session is wholly ingested,
//!   because 62 rows cite a session in which no turn is marked.
//! - `has_answer` on a turn — the release's evidence marker, useful for
//!   building an oracle, not for ingest. Sizing that oracle needs a
//!   distinction the field's shape hides: 10,960 turns carry the KEY, and
//!   only 896 of them carry `true` (the other 10,064 carry an explicit
//!   `false`). The key is written on every turn of the 948 sessions the
//!   release annotated and on no turn outside them, so its presence marks
//!   an annotated session; `true` marks the evidence. An oracle is the 896.
//!
//! Fields present in the release but intentionally not parsed:
//!
//! - `question_date` — when the question is asked rather than when anything
//!   happened. It is at or after the newest haystack date in 424 of the 500
//!   rows, so it is not a usable event time for the conversation.
//!
//! `answer` is a string on 468 rows and a bare JSON integer on 32, which is
//! why `de_flexible_string` exists.

use std::path::Path;

use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::EvalInstance;
use crate::bench::datasets::EvidenceKind;
use crate::bench::score::metrics::SignalMetric;
use crate::report::shape::DatasetBundle;

mod sessions;
mod types;
mod wire;

#[cfg(test)]
pub use wire::instance_of;
pub use wire::parse_longmemeval_date;

use wire::LmeRow;

/// LongMemEval-S — the 500-question Small variant. Reads
/// `longmemeval/longmemeval_s.json` under the datasets dir.
pub struct LongMemEvalS;

impl Benchmark for LongMemEvalS {
    /// LongMemEval expects free-form natural-language answers, so no gold
    /// string is a verbatim substring of the memory that stores it.
    fn signal_metric(&self) -> SignalMetric {
        SignalMetric::ContextRecall
    }
    /// Every row cites the haystack sessions its answer is grounded in.
    fn evidence(&self) -> EvidenceKind {
        EvidenceKind::Sessions
    }

    fn id(&self) -> &'static str {
        "longmemeval-s"
    }

    fn display_name(&self) -> &'static str {
        "LongMemEval (S variant, ICLR 2025)"
    }

    fn url(&self) -> &'static str {
        "https://arxiv.org/abs/2410.10813"
    }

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
        let path = datasets_dir.join("longmemeval").join("longmemeval_s.json");
        let bundle = super::visit_json_array_or_lines(&path, |row: LmeRow| {
            emit(row.into_eval_instance());
            Ok(())
        })?;
        Ok(vec![bundle])
    }

    fn dataset_files(&self, datasets_dir: &Path) -> Vec<std::path::PathBuf> {
        vec![datasets_dir.join("longmemeval").join("longmemeval_s.json")]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// This module's own doc comment, flattened to one line with
    /// digit-grouping commas removed so `10,960` reads as a single number.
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

    /// `text` up to its first sentence or clause break, so a read picks up
    /// one clause's figures and not the unrelated ones that follow.
    fn clause(text: &str) -> &str {
        text.split(['.', ':']).next().unwrap_or(text)
    }

    /// The two counts this module's docs quote off `has_answer`, read back
    /// out of the prose and pinned against each other.
    ///
    /// Read out of the source rather than restated as consts, because the
    /// defect was in the prose: the docs quoted the 10,960 turns that carry
    /// the key as the evidence count, 12x the 896 that carry `true`, next to
    /// the sentence recommending an oracle be built off it. Consts in a test
    /// body would pin the test against itself and pass whatever the docs say.
    #[test]
    fn the_has_answer_counts_in_the_docs_decompose() {
        let docs = module_doc_comment();
        let (before, after) = docs
            .split_once("turns carry the KEY")
            .expect("the docs must state how many turns carry the `has_answer` key");
        let keyed = *integers(before)
            .last()
            .expect("the keyed-turn count must be a number");
        let split = integers(clause(after));
        assert_eq!(
            split.len(),
            2,
            "the clause after the keyed count must give the `true` and `false` \
             halves and nothing else: {split:?}"
        );
        assert_eq!(
            split[0] + split[1],
            keyed,
            "{} marked `true` + {} marked `false` must account for all {keyed} \
             turns carrying the key",
            split[0],
            split[1],
        );
        assert!(
            split[0] < split[1],
            "the `true` count comes first and is the smaller half: {split:?}",
        );
    }

    /// The abstention refusal-form counts, likewise read back out of the
    /// prose. The quantifier was "all 30" for two forms that cover 29; the
    /// thirtieth is malformed in the release, which the docs now name.
    #[test]
    fn the_abstention_refusal_forms_account_for_every_row() {
        let docs = module_doc_comment();
        let (_, forms) = docs
            .split_once("Of the")
            .expect("the docs must break the abstention answers down by form");
        let forms = integers(clause(forms));
        assert_eq!(
            forms.len(),
            4,
            "the clause must read as `Of the <total>, <a> ... and <b> ... — <matching> \
             in one of those two forms`: {forms:?}"
        );
        let (total, matching) = (forms[0], forms[3]);
        assert_eq!(
            forms[1] + forms[2],
            matching,
            "the two form counts must sum to the number said to match them",
        );
        assert_eq!(
            total,
            matching + 1,
            "exactly one of the {total} rows is outside both forms, and the docs \
             must identify it rather than round the quantifier up",
        );
        assert!(
            docs.contains("80ec1f4f_abs"),
            "the malformed row has to be named: an exact-match oracle over these \
             strings is what it breaks",
        );
    }

    /// The per-type counts quoted in this module's docs, pinned against the
    /// total they must add up to. The figures come from `longmemeval_s.json`.
    #[test]
    fn longmemeval_s_question_counts_are_consistent() {
        // multi-session, temporal-reasoning, knowledge-update,
        // single-session-user, single-session-assistant,
        // single-session-preference.
        const PER_TYPE: [u32; 6] = [133, 133, 78, 70, 56, 30];
        const TOTAL: u32 = 500;
        // The `_abs` rows as `(count, total for the type it is labelled
        // with)`: multi-session, single-session-user, temporal-reasoning,
        // knowledge-update.
        const ABSTENTION_BY_TYPE: [(u32, u32); 4] = [(12, 133), (6, 70), (6, 133), (6, 78)];
        const ABSTENTION_TOTAL: u32 = 30;

        assert_eq!(PER_TYPE.iter().sum::<u32>(), TOTAL);
        assert_eq!(
            ABSTENTION_BY_TYPE
                .iter()
                .map(|(count, _)| count)
                .sum::<u32>(),
            ABSTENTION_TOTAL,
        );
        // Abstention rows are drawn FROM the typed counts, not added to them:
        // each type's `_abs` share must fit inside its total, and the totals
        // above already sum to 500. So retyping the 30 moves them between
        // dimensions and never changes the denominator.
        for (abstaining, type_total) in ABSTENTION_BY_TYPE {
            assert!(
                abstaining < type_total,
                "{abstaining} `_abs` rows cannot come out of a type with {type_total}",
            );
        }
    }

    #[test]
    fn missing_dataset_returns_not_found() {
        let tmp = std::env::temp_dir().join("definitely-not-there-lme");
        let err = LongMemEvalS.load(&tmp).unwrap_err();
        assert!(matches!(err, EvalError::DatasetNotFound { .. }));
    }

    #[test]
    fn streaming_formats_reject_bad_suffix_after_valid_row() {
        let row = r#"{"question_id":"q1","question":"Who?","answer":"May"}"#;
        let cases = [
            (format!("\n[{row}] invalid"), "trailing characters"),
            (format!("\n# comment\n{row}\ninvalid\n"), "line 4"),
        ];
        for (source, expected_reason) in cases {
            let mut emitted = Vec::new();
            let result = super::super::read_json_array_or_lines(
                std::io::BufReader::with_capacity(2, source.as_bytes()),
                Path::new("longmemeval_s.json"),
                |row: LmeRow| {
                    emitted.push(row.into_eval_instance().question_id);
                    Ok(())
                },
            );
            assert_eq!(emitted, ["q1"]);
            let Err(EvalError::ParseError { path, reason }) = result else {
                panic!("expected a source parse error");
            };
            assert_eq!(path, "longmemeval_s.json");
            assert!(reason.contains(expected_reason), "{reason}");
        }
    }
}
