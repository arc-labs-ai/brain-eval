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
//!       "session_1": [
//!         {"speaker": "Alice", "text": "Hi Bob.", "date_time": "..."},
//!         {"speaker": "Bob",   "text": "Hey."}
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

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;

use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::{EvalInstance, QuestionType, Session, TurnRecord};
use crate::bench::score::metrics::SignalMetric;

/// LoCoMo — drives the hybrid path under multi-hop / adversarial load.
pub struct LocomoBenchmark;

impl Benchmark for LocomoBenchmark {
    fn signal_metric(&self) -> SignalMetric {
        SignalMetric::ContextRecall
    }
    fn id(&self) -> &'static str {
        "locomo"
    }

    fn display_name(&self) -> &'static str {
        "LoCoMo (ACL 2024)"
    }

    fn url(&self) -> &'static str {
        "https://arxiv.org/abs/2402.17753"
    }

    fn load(&self, datasets_dir: &Path) -> Result<Vec<EvalInstance>, EvalError> {
        let path = datasets_dir.join("locomo").join("locomo10.json");
        let bytes = crate::bench::datasets::read_dataset_file(&path)?;
        let samples: Vec<LocomoSample> =
            serde_json::from_slice(&bytes).map_err(|e| EvalError::ParseError {
                path: path.display().to_string(),
                reason: e.to_string(),
            })?;

        let mut out = Vec::new();
        for sample in samples {
            sample.expand_into(&mut out);
        }
        Ok(out)
    }

    fn dataset_files(&self, datasets_dir: &Path) -> Vec<std::path::PathBuf> {
        vec![datasets_dir.join("locomo").join("locomo10.json")]
    }

    /// LoCoMo expects free-form answers; reliable scoring needs an LLM
    /// judge. The heuristic judge is a directional signal only.
    fn requires_synthesis(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// Wire shapes
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct LocomoSample {
    #[serde(default = "default_sample_id")]
    sample_id: String,
    /// The `conversation` object mixes `session_<N>` turn arrays with
    /// scalar metadata under the same map (`speaker_a`, `speaker_b`,
    /// `session_<N>_date_time`), so values are heterogeneous — keep them as
    /// raw JSON and pick out the session arrays in `expand_into`.
    #[serde(default)]
    conversation: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    qa: Vec<LocomoQa>,
}

#[derive(Debug, Deserialize)]
struct LocomoTurn {
    speaker: String,
    text: String,
    // Per-turn timestamp when present; otherwise the session-level
    // `session_<N>_date_time` is used. Stamped into the ingested text so
    // temporal questions have an absolute date to retrieve.
    #[serde(default)]
    date_time: Option<String>,
}

#[derive(Debug, Deserialize)]
struct LocomoQa {
    question: String,
    // LoCoMo answers are usually strings but are sometimes bare numbers
    // (a year, a count) or booleans; accept any scalar and stringify it.
    // Adversarial (category 5) questions omit `answer` entirely and carry
    // `adversarial_answer` instead — `default` covers the missing case.
    #[serde(default, deserialize_with = "scalar_to_string")]
    answer: String,
    #[serde(default, deserialize_with = "scalar_to_string")]
    adversarial_answer: String,
    #[serde(default)]
    category: Option<u8>,
}

/// Deserialize a JSON scalar (string / number / bool) into a `String`.
/// LoCoMo's `answer` field isn't consistently typed across questions.
fn scalar_to_string<'de, D>(de: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;
    Ok(match serde_json::Value::deserialize(de)? {
        serde_json::Value::String(s) => s,
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::Bool(b) => b.to_string(),
        serde_json::Value::Null => String::new(),
        other => other.to_string(),
    })
}

fn default_sample_id() -> String {
    "sample-0".to_owned()
}

/// The numeric suffix of a `session_<N>` turn-array key, which is both the
/// test for such a key and its chronological position.
///
/// `None` for the `session_<N>_date_time` scalar, the `speaker_*` metadata and
/// anything else whose suffix is not all digits.
fn session_index(label: &str) -> Option<u64> {
    let rest = label.strip_prefix("session_")?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse().ok()
}

impl LocomoSample {
    fn expand_into(self, out: &mut Vec<EvalInstance>) {
        let conv_id = self.sample_id.clone();

        // The conversation map interleaves `session_<N>` turn arrays with
        // scalar metadata: `speaker_a/b` and, crucially, the per-session
        // timestamp at `session_<N>_date_time`. Split the two so we can
        // stamp each turn with its session date — LoCoMo's temporal
        // questions ("When did X happen?") need an absolute date in the
        // ingested text, or the conversation only says "yesterday".
        let mut session_arrays: Vec<(u64, String, serde_json::Value)> = Vec::new();
        let mut session_dates: BTreeMap<String, String> = BTreeMap::new();
        for (label, value) in self.conversation {
            if let Some(session) = label.strip_suffix("_date_time") {
                if let serde_json::Value::String(date) = value {
                    session_dates.insert(session.to_owned(), date);
                }
            } else if let Some(index) = session_index(&label) {
                session_arrays.push((index, label, value));
            }
            // else: speaker_a / speaker_b and any other scalar metadata.
        }

        // Put the sessions in chronological order, which is the order of the
        // numeric suffix. `conversation` is a BTreeMap, so its own iteration
        // order is lexicographic over the labels: `session_10` sorts before
        // `session_2`, leaving every session but the first in the wrong slot
        // (18 of 19 in locomo10.json's smallest sample, 31 of 32 in its
        // largest). That the numeric order is the chronological one is checked
        // against the file: all 10 samples carry a `session_<N>_date_time` for
        // every session, and those dates are non-decreasing in numeric order
        // but not in lexicographic order.
        //
        // The per-turn `occurred_at_unix_nanos` set below does not cover for
        // this. On the server a memory row carries ingest time
        // (`created_at_unix_nanos`) and client event time
        // (`occurred_at_unix_nanos`) as two separate fields, both in unix
        // nanos; the space-timeline index is keyed on `created_at_unix_nanos`
        // alone — the `occurred_at` axis has no memory index at all — and the
        // temporal-edge worker range-scans that index to choose each new
        // memory's predecessor for its `FollowedBy` narrative edge. So ingest
        // order alone decides which memory is offered as a predecessor,
        // however accurate the event times are.
        //
        // Be precise about the size of that, because "every session in the
        // wrong slot" is not the same as "every link wrong". Lexicographic
        // order is a set of ascending runs (1, then 10..19, then 2..9), so
        // adjacency survives *inside* a run and breaks only where one restarts:
        // 2 of 18 links in the 19-session sample (`session_1 -> session_10` and
        // `session_19 -> session_2`), 6 of 31 in the 32-session one. Few, but
        // each one chains two turns that are weeks apart in the conversation.
        //
        // The larger distortion is not fixable here and is worth knowing when
        // reading a temporal score: a benchmark ingest delivers the whole
        // conversation in one burst, so every consecutive pair lands inside the
        // worker's window (`DEFAULT_WINDOW_SECONDS`, 30 minutes) and the window
        // never falls where a real session gap of days or weeks does — those
        // gaps are absent from the chain in any ingest order. Clearing the
        // window only makes a pair a candidate, though: the worker drops it
        // unless the two memories' cosine clears its topical gate
        // (`DEFAULT_TEMPORAL_EDGE_TOPICAL_THRESHOLD`, 0.4), so the result is
        // topical fragments, not one continuous narrative. Ingest order decides
        // which pairs are candidates; the cosine gate decides which candidates
        // become edges.
        //
        // The worker's third gate, same-session (`DEFAULT_CROSS_SESSION` is
        // false), neither bites nor protects these session boundaries:
        // `Session::session_id` is diagnostic only, and the harness encodes
        // every turn of every session through the SDK's default session 0, so
        // the whole conversation arrives as one server-side session.
        session_arrays.sort_by_key(|&(index, _, _)| index);

        // Build sessions once per sample; every QA in this sample
        // re-uses them via shared `conversation_id`.
        let sessions: Vec<Session> = session_arrays
            .into_iter()
            .filter_map(|(_, label, value)| {
                let turns: Vec<LocomoTurn> = serde_json::from_value(value).ok()?;
                let session_date = session_dates.get(&label).cloned();
                Some(Session {
                    turns: turns
                        .into_iter()
                        .map(|t| {
                            // Prefer a per-turn timestamp; fall back to the
                            // session's. Map every speaker to a `user` turn
                            // (both sides contribute facts) and prefix the
                            // speaker name to preserve attribution.
                            let when = t.date_time.as_deref().or(session_date.as_deref());
                            let content = match when {
                                Some(date) => format!("[{date}] {}: {}", t.speaker, t.text),
                                None => format!("{}: {}", t.speaker, t.text),
                            };
                            // Also pass the date as a structured event time so
                            // the server anchors relative dates in the utterance
                            // ("yesterday") to the message date, not ingest time.
                            let occurred_at_unix_nanos = when.and_then(parse_locomo_datetime);
                            TurnRecord {
                                role: "user".to_owned(),
                                content,
                                occurred_at_unix_nanos,
                            }
                        })
                        .collect(),
                    session_id: label,
                })
            })
            .collect();

        for (idx, qa) in self.qa.into_iter().enumerate() {
            let question_id = format!("{}-{idx:04}", self.sample_id);
            let question_type = map_category(qa.category);
            // Category 5 is a FALSE-PREMISE question: it asks about something
            // the conversation never says, usually by re-attributing one
            // speaker's fact to the other. `adversarial_answer` is NOT the
            // target — it is the distractor, the answer a system produces when
            // it falls for the premise. Only 2 of its 437 distinct values in
            // locomo10.json read like a refusal.
            //
            // Scoring against it inverts the test: abstaining correctly counts
            // as wrong and swallowing the false premise counts as right. It
            // also contradicts the judge, which is told for this type that
            // "the reference indicates the information is unavailable" — so
            // the model was handed a reference asserting the opposite and
            // resolved the conflict differently from case to case.
            //
            // The target is therefore an explicit refusal, which is the
            // behaviour LoCoMo is testing for.
            let answer = if question_type == QuestionType::Adversarial {
                ADVERSARIAL_REFUSAL.to_string()
            } else if qa.answer.is_empty() {
                qa.adversarial_answer
            } else {
                qa.answer
            };
            out.push(EvalInstance {
                question_id,
                question: qa.question,
                answer,
                question_type,
                dataset_category: qa.category.map(|category| category.to_string()),
                conversation_id: Some(conv_id.clone()),
                sessions: sessions.clone(),
            });
        }
    }
}

/// Parse a LoCoMo timestamp string into unix **nanoseconds** at midnight
/// UTC of the date it names.
///
/// LoCoMo dates look like `"1:56 pm on 8 May, 2023"` — a clock time, the
/// literal `" on "`, then a `"D Month, YYYY"` (or `"D Month YYYY"`) date.
/// Some rows drop the clock time and carry only the date. We anchor to the
/// **date** (midnight UTC); the clock time, when present, is ignored — the
/// date is what the server's temporal extractor needs to resolve relative
/// references in the utterance.
///
/// Returns `None` for anything that doesn't parse. Never panics.
///
/// # Examples
///
/// ```
/// # use brain_eval::bench::datasets::locomo::parse_locomo_datetime;
/// let nanos = parse_locomo_datetime("1:56 pm on 8 May, 2023").unwrap();
/// assert_eq!(nanos, 1_683_504_000_000_000_000);
/// ```
#[must_use]
pub fn parse_locomo_datetime(s: &str) -> Option<u64> {
    // Take the date part: everything after the last " on " if present,
    // otherwise the whole (trimmed) string.
    let date_part = match s.rfind(" on ") {
        Some(idx) => &s[idx + 4..],
        None => s,
    }
    .trim();

    // Expect "<day> <month>[,] <year>": split on whitespace, drop a trailing
    // comma on the month token.
    let mut it = date_part.split_whitespace();
    let day: u32 = it.next()?.parse().ok()?;
    let month_tok = it.next()?.trim_end_matches(',');
    let month = month_from_name(month_tok)?;
    let year: i64 = it.next()?.parse().ok()?;
    // Reject trailing garbage ("8 May 2023 extra").
    if it.next().is_some() {
        return None;
    }

    if !(1..=31).contains(&day) || !(1..=12).contains(&month) {
        return None;
    }

    let days = days_from_civil(year, month, day);
    let secs = days.checked_mul(86_400)?;
    let nanos = secs.checked_mul(1_000_000_000)?;
    u64::try_from(nanos).ok()
}

/// Month number (1..=12) from a full or 3-letter English month name,
/// case-insensitive. `None` for anything else.
fn month_from_name(name: &str) -> Option<u32> {
    let n = name.to_ascii_lowercase();
    let m = match n.as_str() {
        "january" | "jan" => 1,
        "february" | "feb" => 2,
        "march" | "mar" => 3,
        "april" | "apr" => 4,
        "may" => 5,
        "june" | "jun" => 6,
        "july" | "jul" => 7,
        "august" | "aug" => 8,
        "september" | "sep" | "sept" => 9,
        "october" | "oct" => 10,
        "november" | "nov" => 11,
        "december" | "dec" => 12,
        _ => return None,
    };
    Some(m)
}

/// Days since the unix epoch (1970-01-01) for a proleptic-Gregorian date,
/// via Howard Hinnant's `days_from_civil` algorithm. Valid for any date;
/// returns a negative count for dates before the epoch.
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let m = i64::from(month);
    let d = i64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + doe - 719_468
}

/// The ground truth for a LoCoMo category-5 question.
///
/// Phrased as a statement of unavailability because the judge's rule for this
/// type reads "the reference indicates the information is unavailable, mark
/// correct ONLY if the system declined or said it does not know".
const ADVERSARIAL_REFUSAL: &str =
    "No information available: the conversation does not support this question.";

fn map_category(cat: Option<u8>) -> QuestionType {
    match cat {
        Some(1) => QuestionType::MultiHop,
        Some(2) => QuestionType::Temporal,
        Some(3) => QuestionType::Other,
        Some(4) => QuestionType::SingleHop,
        Some(5) => QuestionType::Adversarial,
        _ => QuestionType::Other,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_text() -> &'static str {
        r#"[
            {
                "sample_id": "sample-0",
                "conversation": {
                    "speaker_a": "Alice",
                    "speaker_b": "Bob",
                    "session_1": [
                        {"speaker": "Alice", "text": "Hi Bob.", "date_time": "2024-01-01"},
                        {"speaker": "Bob", "text": "Hey."}
                    ],
                    "session_2_date_time": "2024-02-02",
                    "session_2": [
                        {"speaker": "Alice", "text": "Did you finish the report?"}
                    ]
                },
                "qa": [
                    {"question": "Who greeted whom?", "answer": "Alice greeted Bob.", "category": 1},
                    {"question": "What is on Mars?",  "answer": "I don't know.",      "category": 5}
                ]
            }
        ]"#
    }

    #[test]
    fn expands_sample_into_multiple_instances() {
        let samples: Vec<LocomoSample> = serde_json::from_str(sample_text()).expect("parse");
        let mut out = Vec::new();
        for s in samples {
            s.expand_into(&mut out);
        }
        assert_eq!(out.len(), 2);
        // Category 1 is LoCoMo's MULTI-hop set, not single-hop.
        assert_eq!(out[0].question_type, QuestionType::MultiHop);
        assert_eq!(out[1].question_type, QuestionType::Adversarial);
        // Both share the same conversation_id.
        assert_eq!(out[0].conversation_id, out[1].conversation_id);
        assert!(out[0].conversation_id.is_some());
    }

    /// The mapping that was wrong, pinned so it cannot drift back.
    ///
    /// 1 and 4 are the pair that reads backwards: the low id is the multi-hop
    /// set and the high id the single-hop one. Getting it wrong does not fail
    /// anything at run time — every per-dimension number simply reports under
    /// the wrong heading, which is how it survived a full 1,986-question run
    /// and was published.
    #[test]
    fn category_ids_follow_locomo_semantics() {
        assert_eq!(map_category(Some(1)), QuestionType::MultiHop);
        assert_eq!(map_category(Some(2)), QuestionType::Temporal);
        assert_eq!(map_category(Some(3)), QuestionType::Other);
        assert_eq!(map_category(Some(4)), QuestionType::SingleHop);
        assert_eq!(map_category(Some(5)), QuestionType::Adversarial);
        assert_eq!(map_category(None), QuestionType::Other);
        assert_eq!(map_category(Some(9)), QuestionType::Other);
    }

    /// A category-5 question is graded on refusing, not on reproducing the
    /// distractor `adversarial_answer` carries.
    ///
    /// Scoring against the distractor inverts the test: a system that falls
    /// for the false premise scores, and one that correctly declines does not.
    #[test]
    fn adversarial_target_is_a_refusal_not_the_distractor() {
        let text = r#"[
            {
                "sample_id": "s",
                "conversation": {"speaker_a": "A", "speaker_b": "B",
                    "session_1": [{"speaker": "A", "text": "hi", "date_time": "2024-01-01"}]},
                "qa": [
                    {"question": "What did B realize after her race?",
                     "adversarial_answer": "self-care is important", "category": 5}
                ]
            }
        ]"#;
        let samples: Vec<LocomoSample> = serde_json::from_str(text).expect("parse");
        let mut out = Vec::new();
        for s in samples {
            s.expand_into(&mut out);
        }
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].question_type, QuestionType::Adversarial);
        assert_eq!(out[0].answer, ADVERSARIAL_REFUSAL);
        assert!(
            !out[0].answer.contains("self-care"),
            "the distractor must not become the grading target"
        );
    }

    /// A non-adversarial question still grades on its own answer.
    #[test]
    fn non_adversarial_answers_are_untouched() {
        let text = r#"[
            {
                "sample_id": "s",
                "conversation": {"speaker_a": "A", "speaker_b": "B",
                    "session_1": [{"speaker": "A", "text": "hi", "date_time": "2024-01-01"}]},
                "qa": [{"question": "q", "answer": "bowls, cup", "category": 4}]
            }
        ]"#;
        let samples: Vec<LocomoSample> = serde_json::from_str(text).expect("parse");
        let mut out = Vec::new();
        for s in samples {
            s.expand_into(&mut out);
        }
        assert_eq!(out[0].question_type, QuestionType::SingleHop);
        assert_eq!(out[0].answer, "bowls, cup");
    }

    /// Twelve sessions, listed in scrambled source order, with a two-digit
    /// label among them. Used by the ordering tests; nine or fewer sessions
    /// cannot exercise them, because up to `session_9` the lexicographic and
    /// numeric orders coincide.
    fn twelve_session_text() -> &'static str {
        r#"[
            {
                "sample_id": "sample-0",
                "conversation": {
                    "speaker_a": "Alice",
                    "speaker_b": "Bob",
                    "session_7":  [{"speaker": "Alice", "text": "s7"}],
                    "session_12": [{"speaker": "Alice", "text": "s12"}],
                    "session_1":  [{"speaker": "Alice", "text": "s1"}],
                    "session_3":  [{"speaker": "Alice", "text": "s3"}],
                    "session_10": [{"speaker": "Alice", "text": "s10"}],
                    "session_2":  [
                        {"speaker": "Alice", "text": "first"},
                        {"speaker": "Bob",   "text": "second"},
                        {"speaker": "Alice", "text": "third"}
                    ],
                    "session_11_date_time": "1:56 pm on 8 May, 2023",
                    "session_11": [{"speaker": "Alice", "text": "s11"}],
                    "session_5":  [{"speaker": "Alice", "text": "s5"}],
                    "session_4":  [{"speaker": "Alice", "text": "s4"}],
                    "session_9":  [{"speaker": "Alice", "text": "s9"}],
                    "session_6":  [{"speaker": "Alice", "text": "s6"}],
                    "session_8":  [{"speaker": "Alice", "text": "s8"}]
                },
                "qa": [{"question": "q", "answer": "a", "category": 1}]
            }
        ]"#
    }

    fn session_labels(text: &str) -> Vec<String> {
        let samples: Vec<LocomoSample> = serde_json::from_str(text).expect("parse");
        let mut out = Vec::new();
        for s in samples {
            s.expand_into(&mut out);
        }
        out[0]
            .sessions
            .iter()
            .map(|s| s.session_id.clone())
            .collect()
    }

    /// Sessions are ingested in conversation order — the order of the numeric
    /// suffix — not in the lexicographic order of the label.
    ///
    /// This replaces a two-session test that asserted the lexicographic order
    /// and so could never fail: below `session_10` the two orders are the same.
    /// The fixture therefore carries twelve sessions, where a `BTreeMap`'s own
    /// order starts `session_1, session_10, session_11, session_12, session_2`.
    ///
    /// Order here is load-bearing because it is *ingest* order. On the server
    /// the space-timeline index is keyed on `created_at`, and the temporal-edge
    /// worker walks that index to pick each new memory's `FollowedBy`
    /// predecessor — so the sequence we push these sessions in is the narrative
    /// chain the server builds, whatever per-turn event times we also send.
    #[test]
    fn sessions_are_ordered_by_numeric_suffix() {
        let labels = session_labels(twelve_session_text());
        assert_eq!(
            labels,
            vec![
                "session_1",
                "session_2",
                "session_3",
                "session_4",
                "session_5",
                "session_6",
                "session_7",
                "session_8",
                "session_9",
                "session_10",
                "session_11",
                "session_12",
            ],
            "sessions must be in numeric order; \
             `session_11_date_time` must not become a thirteenth session"
        );
    }

    /// Ordering the sessions must not reorder the turns inside one: the numeric
    /// suffix sets the position of the session, and the array sets the position
    /// of each turn within it.
    #[test]
    fn turn_order_within_a_session_is_preserved() {
        let samples: Vec<LocomoSample> =
            serde_json::from_str(twelve_session_text()).expect("parse");
        let mut out = Vec::new();
        for s in samples {
            s.expand_into(&mut out);
        }
        let session_2 = out[0]
            .sessions
            .iter()
            .find(|s| s.session_id == "session_2")
            .expect("session_2");
        let texts: Vec<&str> = session_2.turns.iter().map(|t| t.content.as_str()).collect();
        assert_eq!(texts, vec!["Alice: first", "Bob: second", "Alice: third"]);
    }

    #[test]
    fn session_index_rejects_non_session_keys() {
        assert_eq!(session_index("session_1"), Some(1));
        assert_eq!(session_index("session_32"), Some(32));
        // The per-session timestamp scalar and the speaker metadata share the
        // map with the turn arrays and must not be read as sessions.
        assert_eq!(session_index("session_2_date_time"), None);
        assert_eq!(session_index("speaker_a"), None);
        assert_eq!(session_index("session_"), None);
        assert_eq!(session_index("session_2a"), None);
        assert_eq!(session_index("conversation"), None);
    }

    /// This module's own doc comment, flattened to one line with
    /// digit-grouping commas removed so `1,986` reads as a single number.
    fn module_doc_comment() -> String {
        let prose = include_str!("locomo.rs")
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
    fn turn_content_is_date_stamped_and_attributed() {
        let samples: Vec<LocomoSample> = serde_json::from_str(sample_text()).expect("parse");
        let mut out = Vec::new();
        for s in samples {
            s.expand_into(&mut out);
        }
        // session_1 turn carries a per-turn date.
        let first_turn = &out[0].sessions[0].turns[0];
        assert_eq!(first_turn.role, "user");
        assert_eq!(first_turn.content, "[2024-01-01] Alice: Hi Bob.");
        // session_2 turn has no per-turn date → falls back to the
        // session-level `session_2_date_time`.
        let s2_turn = &out[0].sessions[1].turns[0];
        assert!(s2_turn.content.starts_with("[2024-02-02] Alice:"));
        assert!(s2_turn.content.contains("Did you finish the report?"));
    }

    #[test]
    fn speaker_metadata_is_not_a_session() {
        // `speaker_a` / `speaker_b` scalars must not become sessions.
        let samples: Vec<LocomoSample> = serde_json::from_str(sample_text()).expect("parse");
        let mut out = Vec::new();
        for s in samples {
            s.expand_into(&mut out);
        }
        assert_eq!(out[0].sessions.len(), 2);
    }

    #[test]
    fn parses_datetime_with_clock_time() {
        // 2023-05-08 00:00:00 UTC = 1_683_504_000 s.
        let nanos = parse_locomo_datetime("1:56 pm on 8 May, 2023").expect("parse");
        assert_eq!(nanos, 1_683_504_000_000_000_000);
    }

    #[test]
    fn parses_bare_date_without_time() {
        // No clock time / no " on " prefix — the date alone must parse to the
        // same midnight-UTC instant as the timestamped form.
        let nanos = parse_locomo_datetime("8 May, 2023").expect("parse");
        assert_eq!(nanos, 1_683_504_000_000_000_000);
    }

    #[test]
    fn parses_date_without_comma() {
        let nanos = parse_locomo_datetime("8 May 2023").expect("parse");
        assert_eq!(nanos, 1_683_504_000_000_000_000);
    }

    #[test]
    fn malformed_datetime_returns_none() {
        assert_eq!(parse_locomo_datetime("not a date"), None);
        assert_eq!(parse_locomo_datetime(""), None);
        assert_eq!(parse_locomo_datetime("8 Smarch, 2023"), None);
        assert_eq!(parse_locomo_datetime("32 May, 2023"), None);
        assert_eq!(parse_locomo_datetime("8 May, 2023 extra"), None);
    }

    #[test]
    fn locomo_turn_carries_structured_event_time() {
        let samples: Vec<LocomoSample> = serde_json::from_str(sample_text()).expect("parse");
        let mut out = Vec::new();
        for s in samples {
            s.expand_into(&mut out);
        }
        // session_1 turn has a per-turn `date_time` of "2024-01-01"; that ISO
        // form isn't the "D Month, YYYY" LoCoMo shape, so it stays `None` —
        // the field only populates for parseable LoCoMo dates.
        let first_turn = &out[0].sessions[0].turns[0];
        assert_eq!(first_turn.occurred_at_unix_nanos, None);
    }

    #[test]
    fn locomo_turn_parses_prose_date() {
        // A turn whose date is in LoCoMo's prose form populates the field.
        let text = r#"[
            {
                "sample_id": "sample-1",
                "conversation": {
                    "session_1_date_time": "1:56 pm on 8 May, 2023",
                    "session_1": [
                        {"speaker": "Alice", "text": "Hi."}
                    ]
                },
                "qa": [ {"question": "hi?", "answer": "hi", "category": 1} ]
            }
        ]"#;
        let samples: Vec<LocomoSample> = serde_json::from_str(text).expect("parse");
        let mut out = Vec::new();
        for s in samples {
            s.expand_into(&mut out);
        }
        let turn = &out[0].sessions[0].turns[0];
        assert_eq!(turn.occurred_at_unix_nanos, Some(1_683_504_000_000_000_000));
    }

    #[test]
    fn unknown_category_maps_to_other() {
        assert_eq!(map_category(Some(99)), QuestionType::Other);
        assert_eq!(map_category(None), QuestionType::Other);
    }

    #[test]
    fn missing_dataset_returns_not_found() {
        let tmp = std::env::temp_dir().join("definitely-not-there-locomo");
        let err = LocomoBenchmark.load(&tmp).unwrap_err();
        assert!(matches!(err, EvalError::DatasetNotFound { .. }));
    }
}
