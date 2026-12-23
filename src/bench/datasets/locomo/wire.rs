//! The `locomo10.json` wire shapes, and the expansion of one sample into
//! one evaluation instance per QA pair.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::Deserialize;

use crate::bench::core::instance::{EvalInstance, Session};
use crate::bench::datasets::{parse_turn_refs, Evidence};
use crate::domain::QuestionType;

use super::category::{map_category, ADVERSARIAL_REFUSAL};
use super::sessions::build_sessions;

#[derive(Debug, Deserialize)]
pub struct LocomoSample {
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
pub struct LocomoTurn {
    #[serde(rename = "speaker")]
    pub creator: String,
    pub text: String,
    #[serde(rename = "dia_id")]
    pub id: Option<String>,
    pub title: Option<String>,
    #[serde(rename = "date_time")]
    pub created_at: Option<String>,
    #[serde(rename = "blip_caption")]
    pub attachment_text: Option<String>,
    pub locale: Option<String>,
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
    /// The `dia_id`s of the turns the answer is grounded in. Category 5
    /// cites the turns its false premise distorts.
    #[serde(default)]
    evidence: Vec<String>,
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

impl LocomoSample {
    /// Expand this sample into one [`EvalInstance`] per QA pair, all sharing
    /// the sample's conversation.
    ///
    /// A sample expands whole or not at all: nothing is pushed to `out` when
    /// its conversation cannot be read.
    ///
    /// # Errors
    ///
    /// Returns the reason the conversation could not be read, prefixed with
    /// the sample id.
    pub fn expand_into(self, out: &mut Vec<EvalInstance>) -> Result<(), String> {
        let conv_id = self.sample_id.clone();
        let conversation = build_sessions(self.conversation)
            .map_err(|reason| format!("sample `{conv_id}`: {reason}"))?;
        let sessions: Arc<[Session]> = conversation.sessions.into();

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
            let refs = parse_turn_refs(&qa.evidence);
            let reach = conversation.reach.of_turns(&refs);
            out.push(EvalInstance {
                question_id,
                question: qa.question,
                answer,
                question_type,
                dataset_category: qa.category.map(|category| category.to_string()),
                conversation_id: Some(conv_id.clone()),
                sessions: Arc::clone(&sessions),
                evidence: Evidence::Turns { refs, reach },
                asked_at: conversation.asked_at,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::dates::parse_locomo_datetime;
    use super::*;
    use crate::bench::core::AskedAt;

    #[test]
    fn questions_share_sessions_but_distinct_conversations_do_not() {
        let first: Vec<LocomoSample> = serde_json::from_str(sample_text()).expect("sample");
        let mut second: serde_json::Value =
            serde_json::from_str(sample_text()).expect("sample JSON");
        second[0]["sample_id"] = serde_json::json!("separate-conversation");
        let second: Vec<LocomoSample> = serde_json::from_value(second).expect("separate sample");
        let mut instances = Vec::new();
        for sample in first.into_iter().chain(second) {
            sample.expand_into(&mut instances).expect("expand sample");
        }
        assert_eq!(instances.len(), 4);
        assert!(Arc::ptr_eq(&instances[0].sessions, &instances[1].sessions));
        assert!(Arc::ptr_eq(&instances[2].sessions, &instances[3].sessions));
        assert!(!Arc::ptr_eq(&instances[0].sessions, &instances[2].sessions));
        assert_eq!(
            instances[0].sessions[0].turns[0].content.as_ptr(),
            instances[1].sessions[0].turns[0].content.as_ptr()
        );
        assert!(
            serde_json::to_value(&instances[0]).expect("serialize instance")["sessions"].is_array()
        );
    }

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
            s.expand_into(&mut out).expect("expand");
        }
        assert_eq!(out.len(), 2);
        // Category 1 is LoCoMo's MULTI-hop set, not single-hop.
        assert_eq!(out[0].question_type, QuestionType::MultiHop);
        assert_eq!(out[1].question_type, QuestionType::Adversarial);
        // Both share the same conversation_id.
        assert_eq!(out[0].conversation_id, out[1].conversation_id);
        assert!(out[0].conversation_id.is_some());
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
            s.expand_into(&mut out).expect("expand");
        }
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].question_type, QuestionType::Adversarial);
        assert_eq!(out[0].answer, ADVERSARIAL_REFUSAL);
        assert!(
            !out[0].answer.contains("self-care"),
            "the distractor must not become the grading target"
        );
    }

    /// Each question keeps the `dia_id`s it cites and how many encode-eligible
    /// turns, in ingest order, hold them all; a category-5 question cites the
    /// turns its false premise distorts and is placed like any other.
    #[test]
    fn questions_keep_their_evidence_and_its_reach() {
        use crate::bench::datasets::{Evidence, Reach, TurnRef};

        let text = r#"[
            {
                "sample_id": "s",
                "conversation": {"speaker_a": "A", "speaker_b": "B",
                    "session_2": [{"speaker": "B", "text": "late", "dia_id": "D2:1"}],
                    "session_1": [
                        {"speaker": "A", "text": "hi", "dia_id": "D1:1"},
                        {"speaker": "B", "text": " ", "dia_id": "D1:2"},
                        {"speaker": "A", "text": "bye", "dia_id": "D1:3"}
                    ]},
                "qa": [
                    {"question": "q1", "answer": "a", "category": 4, "evidence": ["D1:3"]},
                    {"question": "q2", "adversarial_answer": "x", "category": 5,
                     "evidence": ["D2:01; D1:1"]},
                    {"question": "q3", "answer": "a", "category": 3, "evidence": []},
                    {"question": "q4", "answer": "a", "category": 1, "evidence": ["D1:1", "D7:7"]}
                ]
            }
        ]"#;
        let samples: Vec<LocomoSample> = serde_json::from_str(text).expect("parse");
        let mut out = Vec::new();
        for s in samples {
            s.expand_into(&mut out).expect("expand");
        }
        let evidence: Vec<&Evidence> = out.iter().map(|instance| &instance.evidence).collect();
        assert_eq!(
            evidence[0],
            &Evidence::Turns {
                refs: vec![TurnRef::new(1, 3)],
                reach: Reach::Through(2)
            }
        );
        assert_eq!(
            evidence[1],
            &Evidence::Turns {
                refs: vec![TurnRef::new(2, 1), TurnRef::new(1, 1)],
                reach: Reach::Through(3)
            }
        );
        assert_eq!(evidence[2].reach(), Some(Reach::Uncited));
        assert_eq!(evidence[3].reach(), Some(Reach::Dangling));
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
            s.expand_into(&mut out).expect("expand");
        }
        assert_eq!(out[0].question_type, QuestionType::SingleHop);
        assert_eq!(out[0].answer, "bowls, cup");
    }

    #[test]
    fn speaker_metadata_is_not_a_session() {
        let samples: Vec<LocomoSample> = serde_json::from_str(sample_text()).expect("parse");
        let mut out = Vec::new();
        for sample in samples {
            sample.expand_into(&mut out).expect("expand");
        }
        assert_eq!(out[0].sessions.len(), 2);
    }

    #[test]
    fn turn_date_precedes_session_date_even_when_it_cannot_be_parsed() {
        let text = r#"{
            "sample_id": "date-precedence",
            "conversation": {
                "locale": "en-CA",
                "session_1_date_time": "1:56 pm on 8 May, 2023",
                "session_1": [
                    {"speaker": "Alice", "text": "own", "date_time": "2024-01-01", "locale": "fr-CA"},
                    {"speaker": "Bob", "text": "fallback"},
                    {"speaker": "Alice", "text": "invalid", "date_time": "not-a-date"}
                ]
            },
            "qa": [{"question": "q", "answer": "a", "category": 1}]
        }"#;
        let sample: LocomoSample = serde_json::from_str(text).expect("parse");
        let mut out = Vec::new();
        sample.expand_into(&mut out).expect("expand");
        let turns = &out[0].sessions[0].turns;
        assert_eq!(turns.len(), 3);
        assert!(turns.iter().all(|turn| turn.role == "user"));
        assert_eq!(turns[0].content, "own");
        assert_eq!(turns[1].content, "fallback");
        assert_eq!(turns[2].content, "invalid");
        let contexts: Vec<_> = turns
            .iter()
            .map(|turn| turn.source_context.as_ref().unwrap())
            .collect();
        assert_eq!(
            contexts[0].created_at,
            parse_locomo_datetime("1 January 2024")
        );
        assert_eq!(contexts[0].lang.as_deref(), Some("fr-CA"));
        assert_eq!(contexts[0].region.as_deref(), Some("CA"));
        assert_eq!(
            contexts[1].created_at,
            parse_locomo_datetime("1:56 pm on 8 May, 2023")
        );
        assert_eq!(contexts[1].lang.as_deref(), Some("en-CA"));
        assert_eq!(contexts[1].region.as_deref(), Some("CA"));
        assert!(contexts[2].created_at.is_none());
        assert!(contexts[2].audience.is_empty());
    }

    #[test]
    fn locomo_source_context() {
        use brain_db_sdk::wire::types::{
            CivilDateTime, CreatedAt, Known, MemoryKindWire, MemoryLifecycleWire,
            MemoryPipelineWire, MemoryResult, TimePoint, TimePrecision, UnknownReason,
        };

        use crate::bench::synthesize::prompt::memory_block;

        let utterance = "Wow Joanna, that must have been so exciting! It's incredible when you get those moments of joy. Anyway, I took my turtles to the beach in Tampa yesterday! They always bring me peace in the craziness of life.";
        let caption = "a photo of a turtle in a sink with a reflection of its head";
        let sample: LocomoSample = serde_json::from_value(serde_json::json!({
            "sample_id": "conv-42",
            "conversation": {
                "speaker_a": "Joanna",
                "speaker_b": "Nate",
                "session_29_date_time": "12:06 am on 11 November, 2022",
                "session_29": [{
                    "speaker": "Nate",
                    "text": utterance,
                    "dia_id": "D29:6",
                    "title": "Beach photo",
                    "blip_caption": caption
                }],
                "session_30": [{
                    "speaker": "Joanna",
                    "text": utterance,
                    "dia_id": "D30:1"
                }, {
                    "speaker": "Joanna",
                    "text": utterance
                }, {
                    "speaker": "Joanna",
                    "text": utterance
                }]
            },
            "qa": [{"question": "q", "answer": "a", "category": 2}]
        }))
        .expect("parse LoCoMo sample");
        let mut instances = Vec::new();
        sample
            .expand_into(&mut instances)
            .expect("expand LoCoMo sample");

        let dated = &instances[0].sessions[0].turns[0];
        let undated = &instances[0].sessions[1].turns[0];
        assert_eq!(dated.content, utterance);
        assert_eq!(undated.content, utterance);
        assert_eq!(dated.session_id, 29);
        assert_eq!(dated.source_turn_id(), Some("D29:6"));
        assert_eq!(undated.source_turn_id(), Some("D30:1"));
        assert_eq!(
            instances[0].sessions[1].turns[1].source_turn_id(),
            Some("session_30:2")
        );
        assert_eq!(
            instances[0].sessions[1].turns[2].source_turn_id(),
            Some("session_30:3")
        );

        let context = dated.source_context.as_ref().expect("dated source context");
        assert_eq!(context.creator.as_deref(), Some("Nate"));
        assert_eq!(
            context.source_kind,
            Some(brain_db_sdk::wire::types::SourceKindWire::ConversationTurn)
        );
        assert_eq!(
            context.creator_kind,
            Some(brain_db_sdk::wire::types::AgentKindWire::Person)
        );
        assert_eq!(context.participants, ["Joanna", "Nate"]);
        let [primary] = context.audience.as_slice() else {
            panic!("expected one primary audience member");
        };
        assert!(primary.primary);
        assert_eq!(primary.agent, "Joanna");
        assert_eq!(context.lang, None);
        assert_eq!(context.region, None);
        let source = context.source.as_ref().expect("source");
        assert_eq!(source.title.as_deref(), Some("Beach photo"));
        assert_eq!(source.part_of.as_deref(), Some("session_29"));
        let [attachment] = context.attachments.as_slice() else {
            panic!("expected one attachment");
        };
        assert_eq!(attachment.text.as_ref() as &str, caption);
        assert_eq!(
            attachment.media_type.as_ref() as &str,
            "application/octet-stream"
        );
        assert_eq!(
            context.created_at,
            Some(CreatedAt {
                value: TimePoint::Civil(CivilDateTime {
                    year: 2022,
                    month: 11,
                    day: 11,
                    hour: 0,
                    minute: 6,
                    second: 0,
                    nanosecond: 0,
                }),
                precision: TimePrecision::Minute,
                zone: None,
            })
        );

        let undated_context = undated
            .source_context
            .as_ref()
            .expect("undated source context");
        assert!(undated_context.created_at.is_none());
        assert!(undated_context.attachments.is_empty());
        assert!(undated_context.audience[0].primary);
        assert_eq!(undated_context.audience[0].agent, "Nate");

        let hit = MemoryResult {
            attachments: Vec::new(),
            speaker: Some("Nate".to_owned()),
            memory_id: 1,
            text: dated.content.clone(),
            claims: Default::default(),
            matched_question: None,
            exchange: Vec::new(),
            similarity_score: 0.0,
            confidence: 0.0,
            salience_now: 0.0,
            kind: MemoryKindWire::Episodic,
            space_id: [0; 16],
            session_id: dated.session_id,
            ingested_at: 0,
            session_ordinal: None,
            lifecycle: MemoryLifecycleWire::Current,
            counts: Known::Unknown {
                reason: UnknownReason::Unavailable,
            },
            pipeline: MemoryPipelineWire::Settled,
            edges: None,
            contributing_retrievers: Vec::new(),
            fused_score: 0.0,
            rerank_score: None,
            salience_initial: 0.0,
            lsn: 0,
            flags: 0,
            consolidated_at_unix_nanos: None,
            created_at: context.created_at.clone(),
            promoted_assertion: None,
            edges_out_count: 0,
            edges_in_count: 0,
            graph: None,
        };
        let undated_hit = MemoryResult {
            attachments: Vec::new(),
            speaker: Some("Joanna".to_owned()),
            memory_id: 2,
            text: undated.content.clone(),
            session_id: undated.session_id,
            created_at: undated_context.created_at.clone(),
            ..hit.clone()
        };
        let rendered = memory_block(&[hit, undated_hit], 2);
        assert_eq!(
            rendered,
            format!("1. Nate\n   [created_at=2022-11-11T00:06] [matched] Nate: {utterance}\n2. Joanna\n   [matched] Joanna: {utterance}\n")
        );
    }

    /// Every question of a conversation is asked once its last session ends,
    /// whatever turns its evidence cites.
    #[test]
    fn a_conversations_questions_are_asked_at_its_last_session() {
        let text = r#"[{
            "sample_id": "s",
            "conversation": {"speaker_a": "A", "speaker_b": "B",
                "session_2_date_time": "9:15 am on 2 February, 2024",
                "session_2": [{"dia_id": "D2:1", "speaker": "B", "text": "later"}],
                "session_1_date_time": "1:56 pm on 8 May, 2023",
                "session_1": [{"dia_id": "D1:1", "speaker": "A", "text": "earlier"}]},
            "qa": [
                {"question": "What came first?", "answer": "earlier", "evidence": ["D1:1"], "category": 1},
                {"question": "What came last?", "answer": "later", "evidence": ["D2:1"], "category": 1}
            ]
        }]"#;
        let samples: Vec<LocomoSample> = serde_json::from_str(text).expect("parse");
        let mut out = Vec::new();
        for sample in samples {
            sample.expand_into(&mut out).expect("expand");
        }
        let last_session = Some(AskedAt::from_unix_nanos(1_706_865_300_000_000_000));
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|instance| instance.asked_at == last_session));
    }

    #[test]
    fn a_conversation_without_a_readable_session_time_asks_at_no_instant() {
        let samples: Vec<LocomoSample> = serde_json::from_str(sample_text()).expect("parse");
        let mut out = Vec::new();
        for sample in samples {
            sample.expand_into(&mut out).expect("expand");
        }
        assert!(out.iter().all(|instance| instance.asked_at.is_none()));
    }
}
