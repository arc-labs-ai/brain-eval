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
//! Order is load-bearing because it is *ingest* order. On the server a memory
//! row carries ingest time (`created_at_unix_ms`) and client event time
//! (`occurred_at_unix_nanos`) as two separate fields; the space-timeline index
//! is keyed on `created_at`, and the temporal-edge worker walks that index to
//! choose each new memory's predecessor for its `FollowedBy` narrative edge.
//! So the sequence we push sessions in is the narrative chain the server
//! builds, whatever per-turn event times we also send. `chronological_sessions`
//! therefore sorts on `haystack_dates` before ingest, and
//! `sessions_are_ordered_by_date_not_by_array_position` pins it.
//!
//! The sort is **stable**, and it only runs when the file hands us a complete,
//! fully parseable chronology (`haystack_dates` the same length as
//! `haystack_sessions`, every entry parsing). Sixty adjacent pairs in
//! `longmemeval_s.json` carry identical timestamps; stability keeps those in
//! release order rather than at the mercy of a sort's pivot choice. A row
//! without usable dates is ingested in its source order, undisturbed.
//!
//! ## File layout
//!
//! `$BRAIN_EVAL_DATASETS_DIR/longmemeval/longmemeval_s.json` — a single
//! JSON file containing an array of objects, each matching the wire
//! shape below.
//!
//! ## Wire shape (per the LongMemEval release)
//!
//! Each haystack session is a BARE list of `{role, content}` turns — not a
//! `{session_id, turns}` object. The session ids live in a parallel
//! `haystack_session_ids` array and the dates in a parallel `haystack_dates`
//! array; the loader assigns sessions positional ids (`session-0`,
//! `session-1`, …) *after* ordering them, so `session-0` is the earliest.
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
//! Fields present in the release but intentionally not parsed:
//!
//! - `haystack_session_ids` — sessions are indexed positionally. Thirteen of
//!   the 500 rows repeat a session id inside one row, so the positional id is
//!   the one that stays unique.
//! - `answer_session_ids` — the eval grades on the answer, not on which
//!   session held it. Present and non-empty on all 500 rows, abstention
//!   included, and every id in it is also in `haystack_session_ids`.
//! - `question_date` — when the question is asked rather than when anything
//!   happened. It is at or after the newest haystack date in 424 of the 500
//!   rows, so it is not a usable event time for the conversation.
//! - `has_answer` on a turn — the release's evidence marker, useful for
//!   building an oracle, not for ingest. Sizing that oracle needs a
//!   distinction the field's shape hides: 10,960 turns carry the KEY, and
//!   only 896 of them carry `true` (the other 10,064 carry an explicit
//!   `false`). The key is written on every turn of the 948 sessions the
//!   release annotated and on no turn outside them, so its presence marks
//!   an annotated session; `true` marks the evidence. An oracle is the 896.
//!
//! `answer` is a string on 468 rows and a bare JSON integer on 32, which is
//! why `de_flexible_string` exists.

use std::path::Path;

use serde::Deserialize;

use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::{EvalInstance, QuestionType, Session, TurnRecord};
use crate::bench::datasets::locomo::parse_locomo_datetime;
use crate::bench::score::metrics::SignalMetric;

/// LongMemEval-S — the 500-question Small variant. Reads
/// `longmemeval/longmemeval_s.json` under the datasets dir.
pub struct LongMemEvalS;

impl Benchmark for LongMemEvalS {
    fn signal_metric(&self) -> SignalMetric {
        SignalMetric::ContextRecall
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
        let path = datasets_dir.join("longmemeval").join("longmemeval_s.json");
        let bytes = crate::bench::datasets::read_dataset_file(&path)?;

        // The release ships either a JSON array or one-object-per-line
        // JSONL depending on the snapshot. Try the array first; fall
        // back to lenient line-by-line if that fails so we can read
        // both shapes without a separate command.
        let rows: Vec<LmeRow> = serde_json::from_slice(&bytes).or_else(|_| {
            let text = std::str::from_utf8(&bytes).map_err(|e| EvalError::ParseError {
                path: path.display().to_string(),
                reason: format!("non-UTF-8: {e}"),
            })?;
            crate::bench::datasets::parse_jsonl(text, &path)
        })?;

        Ok(rows.into_iter().map(LmeRow::into_eval_instance).collect())
    }

    fn dataset_files(&self, datasets_dir: &Path) -> Vec<std::path::PathBuf> {
        vec![datasets_dir.join("longmemeval").join("longmemeval_s.json")]
    }

    /// LongMemEval expects free-form natural-language answers — the
    /// runner should hand candidate retrievals to a real LLM for
    /// synthesis. Heuristic mode still works as a directional signal.
    fn requires_synthesis(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// Wire shapes
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct LmeRow {
    question_id: String,
    #[serde(default = "default_qtype")]
    question_type: String,
    question: String,
    // Some LongMemEval answers are bare JSON numbers (e.g. counts) rather
    // than strings; coerce any scalar to its string form so one off-type
    // row can't reject the whole 500-question array.
    #[serde(deserialize_with = "de_flexible_string")]
    answer: String,
    // One timestamp per haystack session, parallel to `haystack_sessions`.
    // This is the conversation's chronology, and the release does NOT use it
    // to order the sessions array — see the module docs.
    #[serde(default)]
    haystack_dates: Vec<String>,
    // The real LongMemEval release ships each haystack session as a BARE
    // list of {role, content} turns (not a {session_id, turns} object);
    // session ids live in the parallel `haystack_session_ids` array. We
    // index sessions positionally, after ordering them by date.
    #[serde(default)]
    haystack_sessions: Vec<Vec<LmeTurn>>,
}

#[derive(Debug, Deserialize)]
struct LmeTurn {
    role: String,
    #[serde(default)]
    content: String,
}

fn default_qtype() -> String {
    "single-session-user".to_owned()
}

/// Deserialize a field that may arrive as a JSON string OR a bare scalar
/// (number / bool) into a `String`. LongMemEval mixes both for `answer`.
fn de_flexible_string<'de, D>(d: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;
    Ok(match serde_json::Value::deserialize(d)? {
        serde_json::Value::String(s) => s,
        serde_json::Value::Null => String::new(),
        other => other.to_string(),
    })
}

impl LmeRow {
    fn into_eval_instance(self) -> EvalInstance {
        let question_type = map_question_type(&self.question_id, &self.question_type);
        EvalInstance {
            question_id: self.question_id,
            question: self.question,
            answer: self.answer,
            question_type,
            // The dataset-native label, left exactly as the file states it.
            // An abstention row's native label is its would-be dimension, so
            // the native breakdown still reproduces the release's own counts
            // while `question_type` reports the dimension actually tested.
            dataset_category: Some(self.question_type),
            // Every LongMemEval question carries its own haystack; the
            // runner ingests fresh sessions per question. No conversation
            // sharing.
            conversation_id: None,
            sessions: chronological_sessions(self.haystack_sessions, &self.haystack_dates),
        }
    }
}

/// Pair each haystack session with its `haystack_dates` entry, put the pairs
/// in chronological order, and assign positional ids so `session-0` is the
/// earliest session rather than whichever one the release happened to list
/// first.
///
/// Reordering only happens when the row hands us a chronology we can trust
/// end to end: `haystack_dates` the same length as `haystack_sessions`, and
/// every entry parsing. A row that fails either test is ingested in its
/// source order with no event times — better to lose the anchoring than to
/// invent an order from a partial list. In `longmemeval_s.json` all 500 rows
/// pass: the two arrays always agree in length and all 23,867 timestamps
/// parse.
///
/// The sort is stable, which matters for the 60 adjacent pairs in the file
/// that share a timestamp exactly.
fn chronological_sessions(sessions: Vec<Vec<LmeTurn>>, dates: &[String]) -> Vec<Session> {
    let stamps: Option<Vec<u64>> = if dates.len() == sessions.len() {
        dates.iter().map(|d| parse_longmemeval_date(d)).collect()
    } else {
        None
    };

    let mut paired: Vec<(Option<u64>, Vec<LmeTurn>)> = match stamps {
        Some(stamps) => stamps.into_iter().map(Some).zip(sessions).collect(),
        // All keys `None`, so the stable sort below is a no-op and source
        // order survives.
        None => sessions.into_iter().map(|turns| (None, turns)).collect(),
    };
    paired.sort_by_key(|(when, _)| *when);

    paired
        .into_iter()
        .enumerate()
        .map(|(index, (when, turns))| Session {
            session_id: format!("session-{index}"),
            turns: turns
                .into_iter()
                .map(|turn| TurnRecord {
                    role: turn.role,
                    content: turn.content,
                    // The session's date, as a structured event time, so the
                    // server anchors a relative reference in the utterance
                    // ("last Tuesday") to when the session happened rather
                    // than to when the benchmark ingested it.
                    occurred_at_unix_nanos: when,
                })
                .collect(),
        })
        .collect()
}

/// Parse a LongMemEval session timestamp into unix **nanoseconds**.
///
/// The release writes them as `"2023/05/20 (Sat) 02:21"`: a `YYYY/MM/DD`
/// date, a parenthesised weekday that is redundant with it, then a 24-hour
/// `HH:MM`. All 23,867 timestamps in `longmemeval_s.json` match that shape.
/// The weekday is optional here and the clock time is kept — unlike LoCoMo,
/// where the dataset's own dates are day-grained.
///
/// Returns `None` for anything that doesn't parse. Never panics.
///
/// # Examples
///
/// ```
/// # use brain_eval::bench::datasets::longmemeval::parse_longmemeval_date;
/// // 2023-05-20 00:00 UTC is 1_684_540_800 s; the clock adds 2h21m.
/// let nanos = parse_longmemeval_date("2023/05/20 (Sat) 02:21").unwrap();
/// assert_eq!(nanos, 1_684_549_260_000_000_000);
/// ```
#[must_use]
pub fn parse_longmemeval_date(s: &str) -> Option<u64> {
    let mut fields = s.split_whitespace();
    let date = fields.next()?;
    let mut clock = fields.next()?;
    if clock.starts_with('(') {
        clock = fields.next()?;
    }
    // Reject trailing garbage ("2023/05/20 (Sat) 02:21 extra").
    if fields.next().is_some() {
        return None;
    }

    let mut ymd = date.split('/');
    let year: i64 = ymd.next()?.parse().ok()?;
    let month: u32 = ymd.next()?.parse().ok()?;
    let day: u32 = ymd.next()?.parse().ok()?;
    if ymd.next().is_some() {
        return None;
    }

    let (hours, minutes) = clock.split_once(':')?;
    let hours: u64 = hours.parse().ok()?;
    let minutes: u64 = minutes.parse().ok()?;
    if hours > 23 || minutes > 59 {
        return None;
    }

    // Hand the date to LoCoMo's civil-date arithmetic in the prose form it
    // reads, then add back the clock time it deliberately drops. The only
    // date validation on that path is a range check — day in 1..=31, month
    // in 1..=12 (`month_name` above has already enforced the latter) — so an
    // in-range date that does not exist is converted rather than rejected:
    // `2023/02/30` comes back as 2 March. Moot for this release, where all
    // 23,867 timestamps are real dates, which is the only reason this is a
    // note and not a bug.
    let midnight = parse_locomo_datetime(&format!("{day} {} {year}", month_name(month)?))?;
    midnight.checked_add((hours * 3_600 + minutes * 60) * 1_000_000_000)
}

/// English month name for 1..=12; `None` otherwise.
fn month_name(month: u32) -> Option<&'static str> {
    const NAMES: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    NAMES
        .get(usize::try_from(month.checked_sub(1)?).ok()?)
        .copied()
}

/// How the release marks an abstention question: a `question_id` suffix, not a
/// `question_type`. See the module docs — `"abstention"` never appears as a
/// `question_type` in `longmemeval_s.json`.
const ABSTENTION_SUFFIX: &str = "_abs";

/// Map a row to its evaluation dimension.
///
/// `question_id` comes first because it is the only place the release records
/// abstention; the `question_type` of an abstention row is the dimension the
/// question *would* have had, and taking that at face value files 30 results
/// under four wrong headings.
fn map_question_type(question_id: &str, raw: &str) -> QuestionType {
    if question_id.ends_with(ABSTENTION_SUFFIX) {
        return QuestionType::Abstention;
    }
    match raw {
        "single-session-user" | "single-session-assistant" => QuestionType::SingleHop,
        "single-session-preference" => QuestionType::Preference,
        "multi-session" => QuestionType::MultiHop,
        "temporal-reasoning" => QuestionType::Temporal,
        "knowledge-update" => QuestionType::KnowledgeUpdate,
        // Kept for a derivative release that labels the class outright; the
        // `_s` file this loader reads never does.
        "abstention" => QuestionType::Abstention,
        _ => QuestionType::Other,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_row() -> &'static str {
        r#"{
            "question_id": "lme-001",
            "question_type": "multi-session",
            "question": "When did the user move to Berlin?",
            "answer": "March 2024",
            "answer_session_ids": ["s-1"],
            "haystack_session_ids": ["s-1"],
            "haystack_dates": ["2023/05/20 (Sat) 02:21"],
            "haystack_sessions": [
                [
                    {"role": "user", "content": "I'm planning a move."},
                    {"role": "assistant", "content": "Where to?"}
                ]
            ]
        }"#
    }

    fn instance_of(text: &str) -> EvalInstance {
        let row: LmeRow = serde_json::from_str(text).expect("parse");
        row.into_eval_instance()
    }

    #[test]
    fn parses_a_row_with_haystack() {
        let inst = instance_of(sample_row());
        assert_eq!(inst.question_id, "lme-001");
        assert_eq!(inst.question_type, QuestionType::MultiHop);
        assert_eq!(inst.sessions.len(), 1);
        assert_eq!(inst.sessions[0].turns.len(), 2);
    }

    /// The type mapping, pinned. It is the one LoCoMo got backwards, so it was
    /// checked against `longmemeval_s.json` rather than against the paper:
    /// distinct `answer_session_ids` average 2.61 for `multi-session` (100%
    /// cite more than one) and exactly 1.00 for all three `single-session-*`
    /// types (none cite more than one). The module docs carry the full table.
    #[test]
    fn maps_each_known_question_type() {
        assert_eq!(
            map_question_type("q", "single-session-user"),
            QuestionType::SingleHop
        );
        assert_eq!(
            map_question_type("q", "single-session-assistant"),
            QuestionType::SingleHop
        );
        assert_eq!(
            map_question_type("q", "single-session-preference"),
            QuestionType::Preference
        );
        assert_eq!(
            map_question_type("q", "multi-session"),
            QuestionType::MultiHop
        );
        assert_eq!(
            map_question_type("q", "temporal-reasoning"),
            QuestionType::Temporal
        );
        assert_eq!(
            map_question_type("q", "knowledge-update"),
            QuestionType::KnowledgeUpdate
        );
        assert_eq!(map_question_type("q", "unknown-tag"), QuestionType::Other);
    }

    /// The release marks abstention with a `question_id` suffix and leaves
    /// `question_type` set to the dimension the question would otherwise have
    /// had. `"abstention"` appears zero times as a `question_type` in
    /// `longmemeval_s.json`, so a loader that reads only that field types all
    /// 30 abstention questions as something else — reporting an empty
    /// `abstention` row while inflating four others. Nothing fails at run
    /// time; the numbers simply land under the wrong headings.
    #[test]
    fn abstention_is_marked_by_the_question_id_suffix() {
        // Every `question_type` that actually carries `_abs` rows in the file.
        for raw in [
            "multi-session",
            "single-session-user",
            "temporal-reasoning",
            "knowledge-update",
        ] {
            assert_eq!(
                map_question_type("0862e8bf_abs", raw),
                QuestionType::Abstention,
                "a `_abs` id is an abstention question whatever its {raw:?} label says",
            );
            assert_ne!(
                map_question_type("0862e8bf", raw),
                QuestionType::Abstention,
                "a plain id must keep its own dimension",
            );
        }
        // A release that does label the class outright is still honoured.
        assert_eq!(
            map_question_type("plain", "abstention"),
            QuestionType::Abstention
        );
    }

    /// An abstention row's shipped `answer` IS the refusal, so it stays the
    /// grading target verbatim. This is the opposite of LoCoMo's category 5,
    /// whose `adversarial_answer` is the distractor; the two datasets must not
    /// be treated alike.
    #[test]
    fn abstention_grades_on_the_shipped_refusal() {
        let inst = instance_of(
            r#"{
                "question_id": "0862e8bf_abs",
                "question_type": "single-session-user",
                "question": "What is my hamster's name?",
                "answer": "You did not mention this information. You mentioned your cat Luna but not your hamster.",
                "haystack_dates": ["2023/05/20 (Sat) 02:21"],
                "haystack_sessions": [[{"role": "user", "content": "Luna the cat is asleep."}]]
            }"#,
        );
        assert_eq!(inst.question_type, QuestionType::Abstention);
        assert!(
            inst.answer
                .starts_with("You did not mention this information."),
            "the shipped refusal must survive as the grading target, got {:?}",
            inst.answer,
        );
        // The native label is preserved so the dataset's own breakdown is
        // still reproducible from a report.
        assert_eq!(
            inst.dataset_category.as_deref(),
            Some("single-session-user")
        );
    }

    #[test]
    fn parses_jsonl_alternate() {
        // Re-serialize rather than stripping whitespace: these rows contain
        // spaces inside strings (dates, prose) that must survive.
        let first: serde_json::Value = serde_json::from_str(sample_row()).expect("parse");
        let mut second = first.clone();
        second["question_id"] = serde_json::json!("lme-002");
        let text = format!("{first}\n{second}\n");
        let rows: Vec<LmeRow> =
            crate::bench::datasets::parse_jsonl(&text, Path::new("test")).expect("parse");
        assert_eq!(rows.len(), 2);
    }

    /// Twelve sessions whose array order disagrees with `haystack_dates`, with
    /// the content labelled by its chronological position so a wrong order is
    /// readable in the failure. The labels cross the 9→10 boundary and the
    /// scramble includes a same-day, clock-time-only inversion (`s6`/`s7`),
    /// which is the only kind that occurs in `longmemeval_s.json` — all 3,167
    /// of its inverted pairs are inside one day.
    fn scrambled_row() -> &'static str {
        r#"{
            "question_id": "lme-scrambled",
            "question_type": "temporal-reasoning",
            "question": "q",
            "answer": "a",
            "haystack_dates": [
                "2023/05/23 (Tue) 09:00",
                "2023/05/20 (Sat) 02:21",
                "2023/05/28 (Sun) 08:00",
                "2023/05/22 (Mon) 11:21",
                "2023/05/26 (Fri) 04:41",
                "2023/05/21 (Sun) 03:24",
                "2023/05/24 (Wed) 13:03",
                "2023/05/24 (Wed) 09:03",
                "2023/05/29 (Mon) 01:39",
                "2023/05/27 (Sat) 05:50",
                "2023/05/22 (Mon) 04:25",
                "2023/05/25 (Thu) 03:27"
            ],
            "haystack_sessions": [
                [{"role": "user", "content": "s5"}],
                [{"role": "user", "content": "s1"}],
                [{"role": "user", "content": "s11"}],
                [{"role": "user", "content": "s4"}],
                [{"role": "user", "content": "s9"}],
                [{"role": "user", "content": "s2"}],
                [{"role": "user", "content": "s7"}],
                [{"role": "user", "content": "s6"}],
                [{"role": "user", "content": "s12"}],
                [{"role": "user", "content": "s10"}],
                [{"role": "user", "content": "s3"}],
                [{"role": "user", "content": "s8"}]
            ]
        }"#
    }

    /// Sessions are ingested in date order, not in the order the release
    /// listed them.
    ///
    /// This replaces a round-trip check that only ever saw single-session or
    /// already-sorted rows and so could not fail. Reverting
    /// `chronological_sessions` to `sessions.into_iter().enumerate()` makes
    /// this assertion fail with the scrambled sequence verbatim, which is how
    /// the fix was confirmed to be doing something.
    ///
    /// Ingest order is what is at stake: the server's space-timeline index is
    /// keyed on `created_at`, and the temporal-edge worker walks that index to
    /// pick each new memory's `FollowedBy` predecessor, so this sequence is
    /// the narrative chain the server builds.
    #[test]
    fn sessions_are_ordered_by_date_not_by_array_position() {
        let inst = instance_of(scrambled_row());
        let order: Vec<&str> = inst
            .sessions
            .iter()
            .map(|session| session.turns[0].content.as_str())
            .collect();
        assert_eq!(
            order,
            vec!["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12",],
            "sessions must be ingested in `haystack_dates` order",
        );
        // Positional ids are assigned after ordering, so `session-0` is the
        // earliest session and not whichever one was listed first.
        assert_eq!(inst.sessions[0].session_id, "session-0");
        assert_eq!(inst.sessions[11].session_id, "session-11");
    }

    /// Reordering must not touch the turns inside a session: the date places
    /// the session, the array places each turn within it.
    #[test]
    fn turn_order_within_a_session_is_preserved() {
        let inst = instance_of(
            r#"{
                "question_id": "lme-turns",
                "question_type": "multi-session",
                "question": "q",
                "answer": "a",
                "haystack_dates": [
                    "2023/05/25 (Thu) 03:27",
                    "2023/05/20 (Sat) 02:21"
                ],
                "haystack_sessions": [
                    [{"role": "user", "content": "later-first"},
                     {"role": "assistant", "content": "later-second"}],
                    [{"role": "user", "content": "earlier-first"},
                     {"role": "assistant", "content": "earlier-second"}]
                ]
            }"#,
        );
        let contents: Vec<&str> = inst
            .sessions
            .iter()
            .flat_map(|session| session.turns.iter().map(|turn| turn.content.as_str()))
            .collect();
        assert_eq!(
            contents,
            vec![
                "earlier-first",
                "earlier-second",
                "later-first",
                "later-second"
            ],
        );
    }

    /// Equal timestamps keep their release order — the sort is stable. Sixty
    /// adjacent pairs in `longmemeval_s.json` are exact ties, and a report
    /// should not move depending on how a sort breaks them.
    #[test]
    fn equal_timestamps_keep_release_order() {
        let inst = instance_of(
            r#"{
                "question_id": "lme-tie",
                "question_type": "multi-session",
                "question": "q",
                "answer": "a",
                "haystack_dates": [
                    "2023/05/20 (Sat) 02:21",
                    "2023/05/20 (Sat) 02:21",
                    "2023/05/20 (Sat) 02:21"
                ],
                "haystack_sessions": [
                    [{"role": "user", "content": "first"}],
                    [{"role": "user", "content": "second"}],
                    [{"role": "user", "content": "third"}]
                ]
            }"#,
        );
        let order: Vec<&str> = inst
            .sessions
            .iter()
            .map(|session| session.turns[0].content.as_str())
            .collect();
        assert_eq!(order, vec!["first", "second", "third"]);
    }

    /// Each turn carries its session's date as a structured event time, so the
    /// server anchors relative references to when the session happened.
    #[test]
    fn turns_carry_the_session_date_as_an_event_time() {
        let inst = instance_of(sample_row());
        for turn in &inst.sessions[0].turns {
            assert_eq!(
                turn.occurred_at_unix_nanos,
                Some(1_684_549_260_000_000_000),
                "every turn in a session shares that session's timestamp",
            );
        }
    }

    /// A row whose dates are missing, short, or unparseable is ingested in
    /// source order with no event times. Inventing an order from a partial
    /// list would be worse than losing the anchoring.
    #[test]
    fn a_row_without_usable_dates_keeps_source_order() {
        for dates in [
            r#"[]"#,
            r#"["2023/05/25 (Thu) 03:27"]"#,
            r#"["not a date", "2023/05/20 (Sat) 02:21"]"#,
        ] {
            let inst = instance_of(&format!(
                r#"{{
                    "question_id": "lme-undated",
                    "question_type": "multi-session",
                    "question": "q",
                    "answer": "a",
                    "haystack_dates": {dates},
                    "haystack_sessions": [
                        [{{"role": "user", "content": "listed-first"}}],
                        [{{"role": "user", "content": "listed-second"}}]
                    ]
                }}"#
            ));
            let order: Vec<&str> = inst
                .sessions
                .iter()
                .map(|session| session.turns[0].content.as_str())
                .collect();
            assert_eq!(
                order,
                vec!["listed-first", "listed-second"],
                "dates={dates}"
            );
            assert!(inst
                .sessions
                .iter()
                .flat_map(|session| &session.turns)
                .all(|turn| turn.occurred_at_unix_nanos.is_none()));
        }
    }

    #[test]
    fn parses_the_release_timestamp_shape() {
        // 2023-05-20 00:00 UTC = 1_684_540_800 s; + 2h21m = 8_460 s.
        assert_eq!(
            parse_longmemeval_date("2023/05/20 (Sat) 02:21"),
            Some(1_684_549_260_000_000_000)
        );
        // The weekday is redundant with the date, so it is optional.
        assert_eq!(
            parse_longmemeval_date("2023/05/20 02:21"),
            Some(1_684_549_260_000_000_000)
        );
        // Midnight is the bare date's instant.
        assert_eq!(
            parse_longmemeval_date("2023/05/20 (Sat) 00:00"),
            Some(1_684_540_800_000_000_000)
        );
    }

    #[test]
    fn malformed_timestamp_returns_none() {
        for bad in [
            "",
            "not a date",
            "2023/05/20",                   // no clock time
            "2023/05/20 (Sat)",             // weekday but no clock time
            "2023/05/20 (Sat) 02:21 extra", // trailing garbage
            "2023/05/20 (Sat) 24:00",       // hour out of range
            "2023/05/20 (Sat) 02:60",       // minute out of range
            "2023/13/20 (Sat) 02:21",       // month out of range
            "2023/05/32 (Sat) 02:21",       // day out of range
            "2023/05/20/01 (Sat) 02:21",    // too many date fields
            "2023-05-20 (Sat) 02:21",       // wrong date separator
            "2023/05/20 (Sat) 0221",        // no clock separator
        ] {
            assert_eq!(parse_longmemeval_date(bad), None, "{bad:?} must not parse");
        }
    }

    /// The day check is a RANGE check, not a calendar check, so an in-range
    /// date that never existed is converted instead of rejected. Pinned
    /// because the docs now say so and no dataset exercises it: every
    /// timestamp the release ships is a real date, so only a hand-written
    /// input reaches this path.
    #[test]
    fn an_in_range_but_impossible_date_rolls_forward() {
        assert_eq!(
            parse_longmemeval_date("2023/02/30 (Thu) 00:00"),
            parse_longmemeval_date("2023/03/02 (Thu) 00:00"),
            "February 30th is accepted and lands two days past the month's end",
        );
    }

    /// This module's own doc comment, flattened to one line with
    /// digit-grouping commas removed so `10,960` reads as a single number.
    fn module_doc_comment() -> String {
        let prose = include_str!("longmemeval.rs")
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
}
