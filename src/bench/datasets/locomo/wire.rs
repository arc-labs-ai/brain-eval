//! The `locomo10.json` wire shapes, and the expansion of one sample into
//! one evaluation instance per QA pair.

use std::collections::BTreeMap;
use std::sync::Arc;

use brain_db_sdk::wire::types::{SourceAttachment, SourceContext, SourceDocument, SourceTime};
use serde::Deserialize;

use crate::bench::core::instance::{EvalInstance, QuestionType, Session};
use crate::client::turn::TurnRecord;

use super::category::{map_category, ADVERSARIAL_REFUSAL};
use super::dates::parse_locomo_datetime;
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
    speaker: String,
    text: String,
    dia_id: Option<String>,
    date_time: Option<LocomoTimestamp>,
    blip_caption: Option<String>,
    locale: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(from = "String")]
struct LocomoTimestamp(Option<SourceTime>);

impl From<String> for LocomoTimestamp {
    fn from(value: String) -> Self {
        Self(parse_locomo_datetime(&value))
    }
}

impl LocomoTurn {
    pub fn speaker(&self) -> &str {
        &self.speaker
    }

    pub fn into_record(
        self,
        session_id: u64,
        session_date: Option<SourceTime>,
        listener: Option<&str>,
        session_locale: Option<&str>,
    ) -> TurnRecord {
        // An omitted turn clock inherits the session clock.
        let said_at = match self.date_time {
            Some(LocomoTimestamp(said_at)) => said_at,
            None => session_date,
        };
        let document = self.dia_id.map(|id| SourceDocument {
            id: Some(id),
            title: None,
        });
        let attachments = self
            .blip_caption
            .map(|caption| SourceAttachment {
                kind: "image".to_owned(),
                caption: Some(caption),
            })
            .into_iter()
            .collect();
        TurnRecord {
            session_id,
            role: "user".to_owned(),
            content: self.text,
            source_context: Some(SourceContext {
                said_at,
                locale: self.locale.or_else(|| session_locale.map(str::to_owned)),
                speaker: Some(self.speaker),
                listener: listener.map(str::to_owned),
                document,
                attachments,
            }),
        }
    }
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
        let sessions: Arc<[Session]> = build_sessions(self.conversation)
            .map_err(|reason| format!("sample `{conv_id}`: {reason}"))?
            .into();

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
                sessions: Arc::clone(&sessions),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(contexts[0].said_at, parse_locomo_datetime("1 January 2024"));
        assert_eq!(contexts[0].locale.as_deref(), Some("fr-CA"));
        assert_eq!(
            contexts[1].said_at,
            parse_locomo_datetime("1:56 pm on 8 May, 2023")
        );
        assert_eq!(contexts[1].locale.as_deref(), Some("en-CA"));
        assert!(contexts[2].said_at.is_none());
        assert!(contexts[2].listener.is_none());
    }

    #[test]
    fn locomo_source_context() {
        use brain_db_sdk::wire::types::{
            CivilDateTime, MemoryKindWire, MemoryResult, TimePrecision,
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
                    "blip_caption": caption
                }],
                "session_30": [{
                    "speaker": "Joanna",
                    "text": utterance,
                    "dia_id": "D30:1"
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

        let context = dated.source_context.as_ref().expect("dated source context");
        assert_eq!(context.speaker.as_deref(), Some("Nate"));
        assert_eq!(context.listener.as_deref(), Some("Joanna"));
        assert_eq!(context.locale, None);
        assert_eq!(
            context.attachments,
            vec![SourceAttachment {
                kind: "image".to_owned(),
                caption: Some(caption.to_owned()),
            }]
        );
        assert_eq!(
            context.said_at,
            Some(SourceTime::Civil {
                dt: CivilDateTime {
                    year: 2022,
                    month: 11,
                    day: 11,
                    hour: 0,
                    minute: 6,
                    second: 0,
                    nanosecond: 0,
                },
                precision: TimePrecision::Minute,
            })
        );

        let undated_context = undated
            .source_context
            .as_ref()
            .expect("undated source context");
        assert!(undated_context.said_at.is_none());
        assert!(undated_context.attachments.is_empty());
        assert_eq!(undated_context.listener.as_deref(), Some("Nate"));

        let hit = MemoryResult {
            speaker: context.speaker.clone(),
            memory_id: 1,
            text: dated.content.clone(),
            matched_statements: Vec::new(),
            exchange: Vec::new(),
            similarity_score: 0.0,
            confidence: 0.0,
            salience: 0.0,
            kind: MemoryKindWire::Episodic,
            space_id: [0; 16],
            session_id: dated.session_id,
            created_at_unix_nanos: 0,
            last_accessed_at_unix_nanos: 0,
            edges: None,
            contributing_retrievers: Vec::new(),
            fused_score: 0.0,
            rerank_score: None,
            salience_initial: 0.0,
            access_count: 0,
            lsn: 0,
            flags: 0,
            consolidated_at_unix_nanos: None,
            said_at: context.said_at,
            event_time: None,
            edges_out_count: 0,
            edges_in_count: 0,
            graph: None,
        };
        let undated_hit = MemoryResult {
            speaker: undated_context.speaker.clone(),
            memory_id: 2,
            text: undated.content.clone(),
            session_id: undated.session_id,
            said_at: undated_context.said_at,
            ..hit.clone()
        };
        let rendered = memory_block(&[hit, undated_hit], 2);
        assert_eq!(
            rendered,
            format!("1. Nate\n   [2022-11-11T00:06] [matched] Nate: {utterance}\n2. Joanna\n   [matched] Joanna: {utterance}\n")
        );
    }
}
