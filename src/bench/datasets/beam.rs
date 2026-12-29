//! BEAM-100K — balanced long-memory conversations with ten probing abilities.
//!
//! The offline conversion produces one JSON object per conversation at
//! `$BRAIN_EVAL_DATA_DIR/beam/beam-100K.jsonl`. Every question for a
//! conversation keeps that conversation's id so the runner ingests the
//! haystack once and asks all of its questions against it.
//!
//! ## What is measured, and what the conversion loses
//!
//! BEAM ships as parquet and `scripts/fetch-datasets.sh` cannot fetch it;
//! `scripts/convert-beam.py` must be pointed at a source by hand. A converted
//! `beam/beam-100K.jsonl` does exist, and the shape below is counted off it:
//!
//! - **20 conversations and 320 graded questions, 16 per conversation.** The
//!   release carries 400 at exactly 40 per ability across ten abilities, so
//!   it is balanced as its name claims; `scripts/convert-beam.py` drops the
//!   80 `instruction_following` and `preference_following` questions, which
//!   ship a `rubric` and compliance indicators instead of a gold string this
//!   harness has no grader for. Eight abilities at 40 apiece reach the
//!   loader, and the drop is keyed on every gold field being empty, so a
//!   release that gives those two abilities a gold recovers them.
//! - **One `time_anchor` per session.** The release supplies the opening
//!   turn's date as `Month-DD-YYYY`. Turns without an anchor inherit the
//!   session date. A malformed explicit anchor leaves its turn undated.
//!   Valid dates are day-precision civil source times. The memory text
//!   contains only the utterance.
//! - **The `map_category` mapping is asserted by label name, and the evidence
//!   the check wants is now in the file.** LoCoMo's multi-hop / single-hop
//!   pairing read just as plausibly and was backwards; what settled it was
//!   counting evidence turns per category. The release carries
//!   `source_chat_ids` on 360 of its 400 questions, non-empty on 355, with
//!   `abstention` carrying `plan_reference` instead; a reference list on 240
//!   — `conversation_references` on 200 and `conversation_reference` on 40 —
//!   and `conversation_sessions` on 36 `summarization` questions. The
//!   conversion keeps all of them, so of the 320 graded questions 276 reach
//!   the loader with a non-empty `source_chat_ids` and 240 with a reference
//!   list, and the per-category evidence count is available to run. Until it
//!   is run, any per-dimension BEAM number rests on the label names being
//!   what they say.
//! - **`source_chat_ids` is the questions' evidence.** Each turn's chat `id`
//!   becomes its source record id `D<session>:<turn>`, and the chat ids a
//!   question cites become its evidence turns, so retrieval ranks and failure
//!   stages are measured against the cited turns. A question citing none
//!   (`abstention`, and the few with an empty list) records no evidence.
//! - **A question with no grading target fails the load.** The conversion
//!   once read `entry.get("ideal_response")` alone, which in the release only
//!   the 40 `abstention` entries use, so 360 of 400 questions loaded with an
//!   empty `ideal_response`. An empty ground truth is graded under the
//!   judge's abstention rule — correct only if the system refuses — whatever
//!   the ability label says, so those 360 scored as refusal tests and bounded
//!   BEAM accuracy at 40 of 400. The conversion now resolves the gold across
//!   `answer` (200 questions), `ideal_answer` (`contradiction_resolution`,
//!   40), `ideal_summary` (`summarization`, 40) and `ideal_response`
//!   (`abstention`, 40), and the file on disk carries no empty one.
//!   `emit_questions` refuses one anyway, as the guard that stops a later
//!   conversion grading a prose question as a refusal.
//! - **Reconverting changes the corpus fingerprint.** The file's content hash
//!   is now `2a5d709e…`, and its loaded count 320 where it was 400. Both feed
//!   [`crate::bench::space_manifest::CorpusFingerprint`] — the hash through
//!   `dataset_sha256`, which digests every loaded bundle's path, size and
//!   content hash, and the count as `instance_count` — so a BEAM space
//!   manifest persisted before the reconversion is refused by
//!   [`crate::bench::space_manifest::SpaceManifest::verify_for`], naming
//!   whichever of the two it reaches first, and the corpus has to be
//!   re-ingested. That is the fingerprint doing its job, not a fault to work
//!   around.

use std::{collections::HashMap, path::Path, sync::Arc};

use brain_db_sdk::wire::types::{CreatedAt, Source, SourceContext};
use serde::Deserialize;

use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::{EvalInstance, Session};
use crate::bench::datasets::locomo::parse_locomo_datetime;
use crate::bench::datasets::{EvidenceKind, TurnRef};
use crate::bench::score::metrics::SignalMetric;
use crate::client::turn::TurnRecord;
use crate::domain::QuestionType;
use crate::report::shape::DatasetBundle;

mod citations;

use citations::ChatTurns;

/// BEAM-100K, normalized to the file-backed JSONL shape.
pub struct BeamBenchmark;

impl Benchmark for BeamBenchmark {
    fn signal_metric(&self) -> SignalMetric {
        SignalMetric::ContextRecall
    }

    /// Questions cite the chat turns their answer rests on.
    fn evidence(&self) -> EvidenceKind {
        EvidenceKind::Turns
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
        let mut instances = Vec::new();
        self.visit_instances(datasets_dir, &mut |instance| instances.push(instance))?;
        Ok(instances)
    }

    fn visit_instances(
        &self,
        datasets_dir: &Path,
        emit: &mut dyn FnMut(EvalInstance),
    ) -> Result<Vec<DatasetBundle>, EvalError> {
        let path = datasets_dir.join("beam").join("beam-100K.jsonl");
        // Each conversation is ingested once; repeated primary keys cannot
        // supply a second history or restart that conversation's question IDs.
        let mut first_rows = HashMap::new();
        let mut position = 0;
        let bundle = crate::bench::datasets::visit_jsonl(&path, |row: BeamRow| {
            position += 1;
            if let Some(first) = first_rows.insert(row.conversation_id.clone(), position) {
                return Err(EvalError::ParseError {
                    path: path.display().to_string(),
                    reason: format!(
                        "duplicate conversation_id {:?} at rows {first} and {position}",
                        row.conversation_id
                    ),
                });
            }
            row.emit_questions(emit)
                .map_err(|reason| EvalError::ParseError {
                    path: path.display().to_string(),
                    reason,
                })
        })?;
        Ok(vec![bundle])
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
    /// The turn's chat id, unique within its conversation.
    #[serde(default)]
    id: Option<u64>,
    #[serde(default)]
    time_anchor: Option<String>,
}

#[derive(Debug, Deserialize)]
struct BeamQuestion {
    category: String,
    question: String,
    #[serde(default, deserialize_with = "scalar_to_string")]
    ideal_response: String,
    /// The chat ids the answer rests on.
    #[serde(default)]
    source_chat_ids: Option<serde_json::Value>,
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
    /// Expand one conversation into one [`EvalInstance`] per question, every
    /// instance sharing that conversation's sessions.
    ///
    /// Each turn uses its own non-blank `time_anchor` or the first non-blank
    /// session anchor. An anchor that does not parse leaves the turn undated.
    ///
    /// # Errors
    ///
    /// Fails when a question whose ability is not abstention carries an empty
    /// `ideal_response`, naming the question and its ability. Such a question
    /// has no grading target, and an empty ground truth is graded as a
    /// refusal test — so a run would report a verdict for it that says
    /// nothing about the ability the label names.
    fn emit_questions(self, emit: &mut dyn FnMut(EvalInstance)) -> Result<(), String> {
        let conversation_id = self.conversation_id;
        let mut chat_turns = ChatTurns::new();
        let mut sessions = Vec::with_capacity(self.sessions.len());
        for (session_number, turns) in (1u32..).zip(self.sessions) {
            let session_id = format!("session-{session_number}");
            let session_anchor = turns
                .iter()
                .filter_map(|turn| turn.time_anchor.as_deref())
                .find(|anchor| !anchor.trim().is_empty())
                .map(str::to_owned);
            let mut records = Vec::with_capacity(turns.len());
            for (turn_number, turn) in (1u32..).zip(turns) {
                let turn_ref = TurnRef::new(session_number, turn_number);
                let created_at = turn
                    .time_anchor
                    .as_deref()
                    .filter(|anchor| !anchor.trim().is_empty())
                    .or(session_anchor.as_deref())
                    .and_then(parse_beam_time_anchor);
                let source = turn.id.map(|_| Source {
                    id: Some(turn_ref.to_string().into()),
                    title: None,
                    part_of: None,
                });
                let source_context =
                    (created_at.is_some() || source.is_some()).then(|| SourceContext {
                        created_at,
                        source,
                        ..SourceContext::default()
                    });
                let record = TurnRecord {
                    session_id: u64::from(session_number),
                    role: turn.role,
                    content: turn.content,
                    source_context,
                };
                chat_turns.push(turn.id, &session_id, turn_ref, &record);
                records.push(record);
            }
            sessions.push(Session {
                session_id,
                turns: records,
            });
        }
        let sessions: Arc<[Session]> = sessions.into();

        for (question_index, question) in self.questions.into_iter().enumerate() {
            let question_id = format!("{conversation_id}-{question_index:03}");
            let question_type = map_category(&question.category);
            if question.ideal_response.trim().is_empty()
                && question_type != QuestionType::Abstention
            {
                return Err(format!(
                    "question `{question_id}` (ability `{}`) has an empty `ideal_response` \
                     and so no grading target; only BEAM's `abstention` entries carry that \
                     key, and the other nine abilities keep their gold under `answer`, \
                     `ideal_answer` or `ideal_summary`",
                    question.category,
                ));
            }
            emit(EvalInstance {
                asked_at: None,
                evidence: chat_turns.evidence(question.source_chat_ids.as_ref()),
                question_id,
                question: question.question,
                answer: question.ideal_response,
                question_type,
                dataset_category: Some(question.category),
                conversation_id: Some(conversation_id.clone()),
                sessions: Arc::clone(&sessions),
            });
        }
        Ok(())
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

/// BEAM anchors contain an English month token and decimal day and year.
fn parse_beam_time_anchor(anchor: &str) -> Option<CreatedAt> {
    let mut parts = anchor.split('-');
    let month = parts.next()?.trim();
    let day = parts.next()?.trim();
    let year = parts.next()?.trim();
    if parts.next().is_some()
        || month.is_empty()
        || !month.bytes().all(|byte| byte.is_ascii_alphabetic())
        || day.is_empty()
        || !day.bytes().all(|byte| byte.is_ascii_digit())
        || year.is_empty()
        || !year.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let day: u32 = day.parse().ok()?;
    let year: i64 = year.parse().ok()?;
    parse_locomo_datetime(&format!("{day} {month} {year}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_db_sdk::wire::types::{CivilDateTime, TimePoint, TimePrecision};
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

    /// Expand every row of a fixture, or report the first refusal.
    fn expand_all(text: &str) -> Result<Vec<EvalInstance>, String> {
        let rows: Vec<BeamRow> =
            crate::bench::datasets::parse_jsonl(text, Path::new("beam-fixture.jsonl"))
                .expect("parse fixture");
        let mut out = Vec::new();
        for row in rows {
            row.emit_questions(&mut |instance| out.push(instance))?;
        }
        Ok(out)
    }

    /// Exercises question expansion over a BEAM-shaped fixture.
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
        let instances = expand_all(&inline_fixture()).expect("every fixture question has a gold");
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
        assert!(instances[0].sessions[0].turns[0].source_context.is_none());
        assert_eq!(
            created_at(&instances[0].sessions[0].turns[1]),
            Some(MARCH_15_2024)
        );
    }

    const MARCH_15_2024: CreatedAt = civil_day(2024, 3, 15);
    const APRIL_5_2024: CreatedAt = civil_day(2024, 4, 5);
    const MAY_2_2024: CreatedAt = civil_day(2024, 5, 2);

    const fn civil_day(year: i32, month: u8, day: u8) -> CreatedAt {
        CreatedAt {
            value: TimePoint::Civil(CivilDateTime {
                year,
                month,
                day,
                hour: 0,
                minute: 0,
                second: 0,
                nanosecond: 0,
            }),
            precision: TimePrecision::Day,
            zone: None,
        }
    }

    fn created_at(turn: &TurnRecord) -> Option<CreatedAt> {
        turn.source_context
            .as_ref()
            .and_then(|source| source.created_at.clone())
    }

    /// Every turn of a session carries that session's date, and a turn's own
    /// anchor wins over it.
    #[test]
    fn a_sessions_anchor_dates_every_turn_of_that_session() {
        let text = serde_json::json!({
            "conversation_id": "c",
            "sessions": [
                [
                    {"role": "user", "content": "s1t0", "time_anchor": "March-15-2024"},
                    {"role": "assistant", "content": "s1t1", "time_anchor": null},
                    {"role": "user", "content": "s1t2"}
                ],
                [
                    {"role": "user", "content": "s2t0", "time_anchor": "April-05-2024"},
                    {"role": "user", "content": "s2t1", "time_anchor": null},
                    {"role": "user", "content": "s2t2", "time_anchor": "May-02-2024"}
                ]
            ],
            "questions": [
                {"category": "temporal_reasoning", "question": "q", "ideal_response": "gold"}
            ]
        })
        .to_string();
        let instances = expand_all(&text).expect("a dated BEAM conversation loads");
        let source_times =
            |session: &Session| session.turns.iter().map(created_at).collect::<Vec<_>>();
        assert_eq!(
            source_times(&instances[0].sessions[0]),
            vec![Some(MARCH_15_2024); 3],
            "a turn with no `time_anchor` of its own must take its session's, \
             not reach the server undated"
        );
        assert_eq!(
            source_times(&instances[0].sessions[1]),
            vec![Some(APRIL_5_2024), Some(APRIL_5_2024), Some(MAY_2_2024)],
            "a turn's own `time_anchor` must win over its session's"
        );
    }

    /// An anchor that does not parse leaves its turn undated rather than
    /// borrowing another turn's date, and a blank anchor counts as absent so
    /// it cannot shadow the session's real one.
    #[test]
    fn an_unparseable_session_anchor_leaves_its_turns_undated() {
        let text = serde_json::json!({
            "conversation_id": "c",
            "sessions": [
                [
                    {"role": "user", "content": "s1t0", "time_anchor": "not-a-date"},
                    {"role": "user", "content": "s1t1", "time_anchor": null}
                ],
                [
                    {"role": "user", "content": "s2t0", "time_anchor": "   "},
                    {"role": "user", "content": "s2t1", "time_anchor": "March-15-2024"},
                    {"role": "user", "content": "s2t2", "time_anchor": null}
                ]
            ],
            "questions": [
                {"category": "temporal_reasoning", "question": "q", "ideal_response": "gold"}
            ]
        })
        .to_string();
        let instances =
            expand_all(&text).expect("a malformed anchor degrades, it does not fail the load");
        assert!(
            instances[0].sessions[0]
                .turns
                .iter()
                .all(|turn| turn.source_context.is_none()),
            "a session whose only anchor does not parse must leave every turn \
             undated, not borrow a date from elsewhere"
        );
        assert_eq!(
            instances[0].sessions[1]
                .turns
                .iter()
                .map(created_at)
                .collect::<Vec<_>>(),
            vec![Some(MARCH_15_2024); 3],
            "a blank `time_anchor` counts as absent: it must not become the \
             session's anchor and leave the session undated"
        );
    }

    #[test]
    fn impossible_calendar_session_anchor_does_not_propagate() {
        for anchor in [
            "February-30-2024",
            "February-31-2024",
            "February-29-2023",
            "April-31-2024",
            "February-29-1900",
        ] {
            let text = serde_json::json!({
                "conversation_id": "invalid-calendar",
                "sessions": [[
                    {"role": "user", "content": "opening", "time_anchor": anchor},
                    {"role": "assistant", "content": "reply", "time_anchor": null}
                ]],
                "questions": [{"category": "temporal_reasoning", "question": "q", "ideal_response": "gold"}]
            }).to_string();
            let instances = expand_all(&text).expect("invalid calendar anchor remains loadable");
            assert!(
                instances[0].sessions[0]
                    .turns
                    .iter()
                    .all(|turn| turn.source_context.is_none()),
                "{anchor}"
            );
        }
    }

    #[test]
    fn valid_leap_day_session_anchor_propagates() {
        for (anchor, expected) in [
            ("February-29-2000", civil_day(2000, 2, 29)),
            ("February-29-2024", civil_day(2024, 2, 29)),
        ] {
            let text = serde_json::json!({
                "conversation_id": "leap-calendar",
                "sessions": [[
                    {"role": "user", "content": "opening", "time_anchor": anchor},
                    {"role": "assistant", "content": "invalid explicit date", "time_anchor": "April-31-2024"},
                    {"role": "user", "content": "inherited", "time_anchor": null}
                ]],
                "questions": [{"category": "temporal_reasoning", "question": "q", "ideal_response": "gold"}]
            }).to_string();
            let instances = expand_all(&text).expect("leap-day conversation loads");
            let source_times = instances[0].sessions[0]
                .turns
                .iter()
                .map(created_at)
                .collect::<Vec<_>>();
            assert_eq!(
                source_times,
                vec![Some(expected.clone()), None, Some(expected)],
                "{anchor}"
            );
        }
    }

    /// One question per ability, each with a gold answer except the
    /// abstention probe, whose verdict is the decline and which the judge
    /// grades without one.
    fn one_question_per_category() -> String {
        serde_json::json!({
            "conversation_id": "c",
            "sessions": [],
            "questions": CATEGORIES.iter().map(|category| serde_json::json!({
                "category": category,
                "question": "q",
                "ideal_response": if *category == "abstention" {
                    serde_json::Value::Null
                } else {
                    serde_json::Value::String("gold".to_owned())
                },
            })).collect::<Vec<_>>()
        })
        .to_string()
    }

    /// A question's cited chat ids become its evidence turns, each spelled
    /// as the source record id of the turn holding that chat id, so an
    /// acknowledged turn resolves to the evidence it holds; a question citing
    /// none records no evidence.
    #[test]
    fn cited_chat_ids_become_evidence_turns_named_by_their_source_record_ids() {
        let text = serde_json::json!({
            "conversation_id": "c",
            "sessions": [
                [{"role": "user", "content": "a", "id": 0},
                 {"role": "assistant", "content": "b", "id": 1}],
                [{"role": "user", "content": "c", "id": 2}]
            ],
            "questions": [
                {"category": "event_ordering", "question": "q", "ideal_response": "gold",
                 "source_chat_ids": [2, 0]},
                {"category": "abstention", "question": "q", "ideal_response": "none"}
            ]
        })
        .to_string();
        let instances = expand_all(&text).expect("both questions load");
        let source_id = |session: usize, turn: usize| {
            instances[0].sessions[session].turns[turn]
                .source_turn_id()
                .and_then(TurnRef::parse)
                .expect("an identified chat turn")
        };
        assert_eq!(
            instances[0].evidence,
            super::super::Evidence::Turns {
                refs: vec![source_id(1, 0), source_id(0, 0)],
                reach: super::super::Reach::Through(2),
            }
        );
        assert_eq!(instances[1].evidence, super::super::Evidence::Unknown);
    }

    #[test]
    fn all_beam_categories_keep_their_raw_label_and_mapping() {
        let instances = expand_all(&one_question_per_category())
            .expect("one question per ability, each with the gold its ability needs");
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
        let mut instances = expand_all(
            r#"{"conversation_id":"c","questions":[{"category":"new_ability","question":"q","ideal_response":"gold"}]}"#,
        )
        .expect("an unknown ability with a gold answer still loads");
        let instance = instances.pop().expect("instance");
        assert_eq!(instance.question_type, QuestionType::Other);
        assert_eq!(instance.dataset_category.as_deref(), Some("new_ability"));
    }

    /// A question with no grading target fails the load, naming the question
    /// and its ability.
    ///
    /// This is the shape `scripts/convert-beam.py` produces for 360 of
    /// BEAM-100K's 400 questions: it reads `ideal_response`, which in the
    /// release only the 40 `abstention` entries carry. An empty ground truth
    /// takes the judge's abstention branch — correct only if the system
    /// refuses — so every one of those 360 would have been graded as a
    /// refusal test under a label saying it was a temporal, multi-hop or
    /// summarization probe, and BEAM accuracy could not have exceeded
    /// 40/400 for reasons that have nothing to do with the system under test.
    #[test]
    fn a_question_without_a_gold_answer_fails_the_load() {
        for (category, gold) in [
            ("temporal_reasoning", serde_json::Value::Null),
            ("summarization", serde_json::Value::String(String::new())),
            (
                "multi_session_reasoning",
                serde_json::Value::String("   ".to_owned()),
            ),
        ] {
            let text = serde_json::json!({
                "conversation_id": "c",
                "questions": [{"category": category, "question": "q", "ideal_response": gold}],
            })
            .to_string();
            let reason = expand_all(&text).expect_err(
                "a question with no grading target must fail the load, not be graded \
                 as a refusal test",
            );
            assert!(
                reason.contains("c-000") && reason.contains(category),
                "the failure must name the question and its ability: {reason}"
            );
        }
    }

    /// Only the abstention ability is exempt: the gold is the refusal itself,
    /// and the judge grades the decline whether or not one is supplied.
    #[test]
    fn an_abstention_question_needs_no_gold_answer() {
        let text = r#"{"conversation_id":"c","questions":[{"category":"abstention","question":"q","ideal_response":null}]}"#;
        let instances = expand_all(text).expect("an abstention probe needs no grading target");
        assert_eq!(instances.len(), 1);
        assert_eq!(instances[0].question_type, QuestionType::Abstention);
        assert!(instances[0].answer.is_empty());
    }

    #[test]
    fn sixteen_questions_share_one_conversation_allocation() {
        let text = String::from("one owned conversation turn");
        let original_content = text.as_ptr();
        let row = BeamRow {
            conversation_id: "shared".into(),
            sessions: vec![vec![BeamTurn {
                role: "user".into(),
                content: text,
                id: None,
                time_anchor: None,
            }]],
            questions: (0..16)
                .map(|index| BeamQuestion {
                    category: "information_extraction".into(),
                    question: format!("Q{index}"),
                    ideal_response: format!("A{index}"),
                    source_chat_ids: None,
                })
                .collect(),
        };
        let mut instances = Vec::new();
        row.emit_questions(&mut |instance| instances.push(instance))
            .unwrap();
        assert_eq!(instances.len(), 16);
        assert_eq!(Arc::strong_count(&instances[0].sessions), 16);
        for (index, instance) in instances.iter().enumerate() {
            assert_eq!(instance.question_id, format!("shared-{index:03}"));
            assert_eq!(instance.question, format!("Q{index}"));
            assert_eq!(instance.answer, format!("A{index}"));
            assert!(Arc::ptr_eq(&instances[0].sessions, &instance.sessions));
            assert_eq!(
                instance.sessions[0].turns.as_ptr(),
                instances[0].sessions[0].turns.as_ptr()
            );
            assert_eq!(
                instance.sessions[0].turns[0].content.as_ptr(),
                original_content
            );
        }
        let survivor = instances.pop().unwrap();
        drop(instances);
        assert_eq!(Arc::strong_count(&survivor.sessions), 1);
        assert_eq!(
            survivor.sessions[0].turns[0].content,
            "one owned conversation turn"
        );
    }

    fn with_direct_dataset(text: &str, check: impl FnOnce(&Path)) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join(".work/scratchpad/080-brain-eval-pr-14-integration/beam-primary-key-rust-tests")
            .join(uuid::Uuid::now_v7().to_string());
        std::fs::create_dir_all(root.join("beam")).unwrap();
        struct RemoveDataset(std::path::PathBuf);
        impl Drop for RemoveDataset {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = RemoveDataset(root.clone());
        std::fs::write(root.join("beam/beam-100K.jsonl"), text).unwrap();
        check(&root);
    }

    fn identity_row(id: &str, history: &str, question: bool) -> serde_json::Value {
        serde_json::json!({
            "conversation_id": id,
            "sessions": [[{"role": "user", "content": history}]],
            "questions": if question {
                vec![serde_json::json!({"category":"information_extraction", "question":"private question", "ideal_response":"answer"})]
            } else { Vec::new() }
        })
    }

    #[test]
    fn direct_loader_refuses_duplicate_ids() {
        for same_history in [false, true] {
            for empty_first in [false, true] {
                let first = identity_row("7", "private Lima history", !empty_first);
                let second = identity_row(
                    "7",
                    if same_history {
                        "private Lima history"
                    } else {
                        "private Bern history"
                    },
                    true,
                );
                let text = format!("\n{first}\n\n{second}\n");
                with_direct_dataset(&text, |root| {
                    let error = BeamBenchmark.load(root).unwrap_err();
                    match error {
                        EvalError::ParseError { path, reason } => {
                            assert!(path.ends_with("beam/beam-100K.jsonl"));
                            assert_eq!(reason, "duplicate conversation_id \"7\" at rows 1 and 2");
                            assert!(!reason.contains("private"));
                        }
                        other => panic!("expected typed duplicate parse refusal, got {other}"),
                    }
                });
            }
        }
    }

    #[test]
    fn streaming_loader_reports_trailing_errors_after_emitting_the_prefix() {
        let first = identity_row("first", "Lima", true);
        let bad_gold = r#"{"conversation_id":"later","questions":[{"category":"information_extraction","question":"q"}]}"#;
        for (trailing, reason_token) in [("{", "line 4:"), (bad_gold, "later-000")] {
            let text = format!("# comment\n{first}\n\n{trailing}\n");
            with_direct_dataset(&text, |root| {
                let mut selected = None;
                let error = BeamBenchmark
                    .visit_instances(root, &mut |instance| {
                        if selected.is_none() {
                            selected = Some(instance);
                        }
                    })
                    .unwrap_err();
                let EvalError::ParseError { reason, .. } = error else {
                    panic!("expected a typed parse failure");
                };
                assert!(reason.contains(reason_token), "{reason}");
                let prefix = selected.expect("the first row was delivered");
                assert_eq!(prefix.question_id, "first-000");
                assert_eq!(prefix.sessions[0].turns[0].content, "Lima");
            });
        }
    }

    #[test]
    fn direct_loader_keeps_distinct_ids_and_unique_question_ids() {
        let text = [
            identity_row("7", "Lima", true),
            identity_row("8", "Bern", true),
            identity_row("07", "Oslo", true),
        ]
        .iter()
        .map(serde_json::Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
        with_direct_dataset(&text, |root| {
            let instances = BeamBenchmark.load(root).unwrap();
            assert_eq!(instances.len(), 3);
            assert_eq!(
                instances
                    .iter()
                    .map(|i| i.question_id.as_str())
                    .collect::<Vec<_>>(),
                ["7-000", "8-000", "07-000"]
            );
            assert_eq!(
                instances
                    .iter()
                    .map(|i| i.sessions[0].turns[0].content.as_str())
                    .collect::<Vec<_>>(),
                ["Lima", "Bern", "Oslo"]
            );
            assert_eq!(
                instances
                    .iter()
                    .map(|i| &i.question_id)
                    .collect::<HashSet<_>>()
                    .len(),
                instances.len()
            );
        });
    }

    fn anchor_row(anchor: &str) -> serde_json::Value {
        let mut row = identity_row("anchor", "unused", true);
        row["sessions"] = serde_json::json!([[{
            "role": "user", "content": "opening", "time_anchor": anchor
        }, {"role": "user", "content": "inherits the opening anchor"}]]);
        row
    }

    #[test]
    fn malformed_anchor_grammar_stays_undated() {
        for anchor in [
            "Feb-30-2023 on 9 June 2024",
            "February-30-2023 on 2 May 2024",
            "February-31-2024 on 2 May, 2024",
            "February on 2 May 2024-30-2023",
            "February-30 on 2 May 2024-2023",
            "10:00 am on May-8-2023",
            "May-+8-2023",
            "May-8-+2023",
            "May-8.0-2023",
            "May-٨-2023",
            "May,-8-2023",
            "May--2023",
            "May-8-",
            "May-8-2023-extra",
            "Feb-30-2023",
            "February-29-2023",
        ] {
            with_direct_dataset(&anchor_row(anchor).to_string(), |root| {
                let instances = BeamBenchmark.load(root).unwrap();
                let turns = &instances[0].sessions[0].turns;
                assert!(turns[0].source_context.is_none(), "{anchor}");
                assert!(turns[1].source_context.is_none(), "{anchor}");
            });
        }
    }

    #[test]
    fn supported_anchor_grammar_preserves_dates_and_inheritance() {
        for (anchor, expected) in [
            ("May-8-2023", civil_day(2023, 5, 8)),
            ("may-08-2023", civil_day(2023, 5, 8)),
            ("MAY-008-02023", civil_day(2023, 5, 8)),
            ("February-29-2024", civil_day(2024, 2, 29)),
            ("Feb-29-2024", civil_day(2024, 2, 29)),
            ("  fEb - 029 - 002024  ", civil_day(2024, 2, 29)),
            ("Sept-1-2024", civil_day(2024, 9, 1)),
        ] {
            with_direct_dataset(&anchor_row(anchor).to_string(), |root| {
                let instances = BeamBenchmark.load(root).unwrap();
                let turns = &instances[0].sessions[0].turns;
                assert_eq!(created_at(&turns[0]), Some(expected.clone()), "{anchor}");
                assert_eq!(created_at(&turns[1]), Some(expected), "{anchor}");
            });
        }
    }

    /// BEAM dates its sessions but not its questions, so no question carries
    /// an instant it is asked at.
    #[test]
    fn a_beam_question_asks_at_no_instant() {
        let text = serde_json::json!({
            "conversation_id": "c",
            "sessions": [[
                {"role": "user", "content": "s1t0", "time_anchor": "March-15-2024"}
            ]],
            "questions": [
                {"category": "temporal_reasoning", "question": "q", "ideal_response": "gold"}
            ]
        })
        .to_string();
        let instances = expand_all(&text).expect("a dated BEAM conversation loads");
        assert!(instances.iter().all(|instance| instance.asked_at.is_none()));
    }
}
