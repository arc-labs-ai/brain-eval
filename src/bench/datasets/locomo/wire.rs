//! The `locomo10.json` wire shapes, and the expansion of one sample into
//! one evaluation instance per QA pair.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::Deserialize;

use crate::bench::core::instance::{EvalInstance, QuestionType, Session};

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
    speaker: String,
    text: String,
    // Per-turn timestamp when present; otherwise the session-level
    // `session_<N>_date_time` is used. Stamped into the ingested text so
    // temporal questions have an absolute date to retrieve.
    #[serde(default)]
    date_time: Option<String>,
    #[serde(default)]
    blip_caption: Option<String>,
}

impl LocomoTurn {
    /// Consume the speaker, text, optional timestamp and optional image caption.
    pub fn into_parts(self) -> (String, String, Option<String>, Option<String>) {
        (self.speaker, self.text, self.date_time, self.blip_caption)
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
    fn turn_content_is_date_stamped_and_attributed() {
        let samples: Vec<LocomoSample> = serde_json::from_str(sample_text()).expect("parse");
        let mut out = Vec::new();
        for s in samples {
            s.expand_into(&mut out).expect("expand");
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
            s.expand_into(&mut out).expect("expand");
        }
        assert_eq!(out[0].sessions.len(), 2);
    }

    #[test]
    fn locomo_turn_carries_structured_event_time() {
        let samples: Vec<LocomoSample> = serde_json::from_str(sample_text()).expect("parse");
        let mut out = Vec::new();
        for s in samples {
            s.expand_into(&mut out).expect("expand");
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
            s.expand_into(&mut out).expect("expand");
        }
        let turn = &out[0].sessions[0].turns[0];
        assert_eq!(turn.occurred_at_unix_nanos, Some(1_683_504_000_000_000_000));
    }
    #[test]
    fn turn_date_precedes_session_date_even_when_it_cannot_be_parsed() {
        let text = r#"{
            "sample_id": "date-precedence",
            "conversation": {
                "session_1_date_time": "1:56 pm on 8 May, 2023",
                "session_1": [
                    {"speaker": "Alice", "text": "own", "date_time": "1:56 pm on 9 May, 2023"},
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
        assert_eq!(turns[0].content, "[1:56 pm on 9 May, 2023] Alice: own");
        assert_eq!(turns[1].content, "[1:56 pm on 8 May, 2023] Bob: fallback");
        assert_eq!(turns[2].content, "[not-a-date] Alice: invalid");
        assert_eq!(
            turns[0].occurred_at_unix_nanos,
            Some(1_683_590_400_000_000_000)
        );
        assert_eq!(
            turns[1].occurred_at_unix_nanos,
            Some(1_683_504_000_000_000_000)
        );
        assert_eq!(turns[2].occurred_at_unix_nanos, None);
    }
}
