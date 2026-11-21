//! BEAM-100K — balanced long-memory conversations with ten probing abilities.
//!
//! The offline conversion produces one JSON object per conversation at
//! `BRAIN_EVAL_DATASETS_DIR/beam/beam-100K.jsonl`. Every question for a
//! conversation keeps that conversation's id so the runner ingests the
//! haystack once and asks all of its questions against it.
//!
//! ## Nothing here is verified against BEAM
//!
//! BEAM ships as parquet and `scripts/fetch-datasets.sh` cannot fetch it;
//! `scripts/convert-beam.py` must be pointed at a source by hand. No
//! `beam/beam-100K.jsonl` exists in the local dataset cache, so every claim
//! below is read off the converter script, not off data:
//!
//! - **The "20 conversations / 400 questions" figure is the fixture's, not
//!   BEAM's.** `inline_fixture` in this module's tests synthesizes 20
//!   conversations of 20 questions each, and the test then asserts 400. That
//!   is a statement about the fixture the test just built, so it cannot tell
//!   us BEAM's size. Treat the count in [`crate::bench::datasets`]'s table as
//!   unverified until someone runs the converter.
//! - **The `map_category` mapping is asserted, not checked.** Each of the
//!   ten labels is mapped on the strength of its name. LoCoMo's multi-hop /
//!   single-hop pairing read just as plausibly and was backwards, and the
//!   check that settled it (evidence counts per category) needs the file. Do
//!   that before publishing a per-dimension BEAM number.
//! - **`time_anchor` may not exist.** `convert-beam.py` copies each turn
//!   through verbatim apart from stripping the `index` marker, so a
//!   `time_anchor` field reaches us only if BEAM's own turns carry one.
//!   `BeamTurn` defaults it to `None`, so a release without it silently
//!   loses every event time rather than failing.
//! - **A null `ideal_response` becomes an empty grading target.** The
//!   converter writes `entry.get("ideal_response")`, i.e. `null` when absent,
//!   and `scalar_to_string` turns that into `""`. The judge reads an empty
//!   ground truth as an abstention question, so such a row would silently be
//!   graded as "correct only if the system refuses" whatever its category
//!   says. Whether BEAM actually has null responses is unknown; this is
//!   flagged rather than papered over, because guessing a grading target is
//!   how a benchmark stops meaning anything.

use std::path::Path;

use serde::Deserialize;

use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::{EvalInstance, QuestionType, Session, TurnRecord};
use crate::bench::datasets::locomo::parse_locomo_datetime;
use crate::bench::score::metrics::SignalMetric;

/// BEAM-100K, normalized to the file-backed JSONL shape.
pub struct BeamBenchmark;

impl Benchmark for BeamBenchmark {
    fn signal_metric(&self) -> SignalMetric {
        SignalMetric::ContextRecall
    }

    fn id(&self) -> &'static str {
        "beam"
    }

    fn display_name(&self) -> &'static str {
        "BEAM-100K"
    }

    fn url(&self) -> &'static str {
        "https://arxiv.org/"
    }

    fn load(&self, datasets_dir: &Path) -> Result<Vec<EvalInstance>, EvalError> {
        let path = datasets_dir.join("beam").join("beam-100K.jsonl");
        let bytes = crate::bench::datasets::read_dataset_file(&path)?;
        let text = std::str::from_utf8(&bytes).map_err(|e| EvalError::ParseError {
            path: path.display().to_string(),
            reason: format!("non-UTF-8: {e}"),
        })?;
        let rows: Vec<BeamRow> = crate::bench::datasets::parse_jsonl(text, &path)?;
        Ok(rows
            .into_iter()
            .flat_map(BeamRow::into_eval_instances)
            .collect())
    }

    fn dataset_files(&self, datasets_dir: &Path) -> Vec<std::path::PathBuf> {
        vec![datasets_dir.join("beam").join("beam-100K.jsonl")]
    }
}

#[derive(Debug, Deserialize)]
struct BeamRow {
    conversation_id: String,
    #[serde(default)]
    sessions: Vec<Vec<BeamTurn>>,
    #[serde(default)]
    questions: Vec<BeamQuestion>,
}

#[derive(Debug, Deserialize)]
struct BeamTurn {
    role: String,
    content: String,
    #[serde(default)]
    time_anchor: Option<String>,
}

#[derive(Debug, Deserialize)]
struct BeamQuestion {
    category: String,
    question: String,
    #[serde(default, deserialize_with = "scalar_to_string")]
    ideal_response: String,
}

fn scalar_to_string<'de, D>(de: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;
    Ok(match serde_json::Value::deserialize(de)? {
        serde_json::Value::String(value) => value,
        serde_json::Value::Null => String::new(),
        value => value.to_string(),
    })
}

impl BeamRow {
    fn into_eval_instances(self) -> Vec<EvalInstance> {
        let conversation_id = self.conversation_id.clone();
        let sessions = self
            .sessions
            .into_iter()
            .enumerate()
            .map(|(session_index, turns)| Session {
                session_id: format!("session-{}", session_index + 1),
                turns: turns
                    .into_iter()
                    .map(|turn| TurnRecord {
                        role: turn.role,
                        content: turn.content,
                        occurred_at_unix_nanos: turn
                            .time_anchor
                            .as_deref()
                            .and_then(parse_beam_time_anchor),
                    })
                    .collect(),
            })
            .collect::<Vec<_>>();

        self.questions
            .into_iter()
            .enumerate()
            .map(|(question_index, question)| EvalInstance {
                question_id: format!("{}-{question_index:03}", conversation_id),
                question: question.question,
                answer: question.ideal_response,
                question_type: map_category(&question.category),
                dataset_category: Some(question.category),
                conversation_id: Some(conversation_id.clone()),
                sessions: sessions.clone(),
            })
            .collect()
    }
}

fn map_category(category: &str) -> QuestionType {
    match category {
        "abstention" => QuestionType::Abstention,
        "contradiction_resolution" | "knowledge_update" => QuestionType::KnowledgeUpdate,
        "event_ordering" | "temporal_reasoning" => QuestionType::Temporal,
        "information_extraction" => QuestionType::SingleHop,
        "multi_session_reasoning" => QuestionType::MultiHop,
        "instruction_following" => QuestionType::ContextExecution,
        "preference_following" => QuestionType::Preference,
        "summarization" => QuestionType::Other,
        _ => QuestionType::Other,
    }
}

/// BEAM anchors use `Month-day-year`; LoCoMo supplies the date arithmetic and
/// deliberately returns `None` for malformed anchors.
fn parse_beam_time_anchor(anchor: &str) -> Option<u64> {
    let mut parts = anchor.split('-');
    let month = parts.next()?;
    let day = parts.next()?;
    let year = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    parse_locomo_datetime(&format!("{day} {month} {year}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::collections::HashSet;

    const CATEGORIES: [&str; 10] = [
        "abstention",
        "contradiction_resolution",
        "knowledge_update",
        "event_ordering",
        "temporal_reasoning",
        "information_extraction",
        "multi_session_reasoning",
        "instruction_following",
        "preference_following",
        "summarization",
    ];

    fn inline_fixture() -> String {
        (0..20)
            .map(|conversation| {
                let turn_count = if conversation == 0 { 298 } else { 286 };
                let sessions = (0..3)
                    .map(|session| {
                        let count = if session < 2 {
                            turn_count / 3
                        } else {
                            turn_count - 2 * (turn_count / 3)
                        };
                        (0..count)
                            .map(|turn| {
                                serde_json::json!({
                                    "role": "user",
                                    "content": "fixture",
                                    "time_anchor": if conversation == 0 && session == 0 && turn == 0 { "not-a-date" } else { "March-15-2024" },
                                    "index": format!("{},{}", session, turn)
                                })
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let questions = CATEGORIES
                    .iter()
                    .cycle()
                    .take(20)
                    .map(|category| serde_json::json!({
                        "category": category,
                        "question": "question",
                        "ideal_response": "answer",
                        "difficulty": "easy"
                    }))
                    .collect::<Vec<_>>();
                serde_json::to_string(&serde_json::json!({
                    "conversation_id": conversation.to_string(),
                    "title": "fixture",
                    "sessions": sessions,
                    "questions": questions
                }))
                .expect("serialize fixture")
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Exercises `into_eval_instances` over a BEAM-shaped fixture.
    ///
    /// The numbers below (400 instances, 20 conversations, 5,732 turns) are
    /// properties of `inline_fixture`, which this test generates itself — they
    /// say nothing about BEAM-100K, which is not present locally. This checks
    /// the expansion: that questions fan out per conversation, that each
    /// conversation's sessions are built once and shared, and that an
    /// unparseable `time_anchor` degrades to `None` instead of poisoning the
    /// row.
    #[test]
    fn inline_fixture_has_expected_beam_shape_and_shared_ids() {
        let rows: Vec<BeamRow> =
            crate::bench::datasets::parse_jsonl(&inline_fixture(), Path::new("beam-fixture.jsonl"))
                .expect("parse fixture");
        let instances = rows
            .into_iter()
            .flat_map(BeamRow::into_eval_instances)
            .collect::<Vec<_>>();
        assert_eq!(instances.len(), 400);
        let conversation_ids = instances
            .iter()
            .filter_map(|instance| instance.conversation_id.as_deref())
            .collect::<HashSet<_>>();
        assert_eq!(conversation_ids.len(), 20);
        // Each conversation's sessions contribute to the total once, despite repeated questions.
        assert_eq!(
            conversation_ids
                .iter()
                .map(|conversation_id| {
                    instances
                        .iter()
                        .find(|instance| {
                            instance.conversation_id.as_deref() == Some(*conversation_id)
                        })
                        .expect("conversation has an instance")
                        .sessions
                        .iter()
                        .map(|session| session.turns.len())
                        .sum::<usize>()
                })
                .sum::<usize>(),
            5_732
        );
        let first_id = instances[0].conversation_id.clone();
        assert_eq!(
            instances
                .iter()
                .filter(|i| i.conversation_id == first_id)
                .count(),
            20
        );
        assert_eq!(
            instances[0].sessions[0].turns[0].occurred_at_unix_nanos,
            None
        );
        assert_eq!(
            instances[0].sessions[0].turns[1].occurred_at_unix_nanos,
            Some(1_710_460_800_000_000_000)
        );
    }

    #[test]
    fn all_beam_categories_keep_their_raw_label_and_mapping() {
        let row: BeamRow = serde_json::from_str(&serde_json::json!({
            "conversation_id": "c",
            "sessions": [],
            "questions": CATEGORIES.iter().map(|category| serde_json::json!({"category": category, "question": "q", "ideal_response": null})).collect::<Vec<_>>()
        }).to_string()).expect("parse categories");
        let instances = row.into_eval_instances();
        let expected = [
            QuestionType::Abstention,
            QuestionType::KnowledgeUpdate,
            QuestionType::KnowledgeUpdate,
            QuestionType::Temporal,
            QuestionType::Temporal,
            QuestionType::SingleHop,
            QuestionType::MultiHop,
            QuestionType::ContextExecution,
            QuestionType::Preference,
            QuestionType::Other,
        ];
        let actual = instances
            .iter()
            .map(|i| i.question_type)
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
        let labels = instances
            .iter()
            .map(|i| i.dataset_category.as_deref().unwrap_or_default())
            .collect::<Vec<_>>();
        assert_eq!(labels, CATEGORIES);
        let mut counts = BTreeMap::new();
        for label in labels {
            *counts.entry(label).or_insert(0usize) += 1;
        }
        assert_eq!(counts.len(), 10);
    }

    #[test]
    fn unknown_category_is_retained_as_other() {
        let row: BeamRow = serde_json::from_str(r#"{"conversation_id":"c","questions":[{"category":"new_ability","question":"q","ideal_response":null}]}"#).expect("parse");
        let instance = row.into_eval_instances().pop().expect("instance");
        assert_eq!(instance.question_type, QuestionType::Other);
        assert_eq!(instance.dataset_category.as_deref(), Some("new_ability"));
    }
}
