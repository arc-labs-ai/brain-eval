//! Common dataset shapes — every benchmark loader normalizes to these.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::bench::core::asked_at::AskedAt;
use crate::bench::datasets::Evidence;
use crate::client::turn::TurnRecord;
use crate::domain::QuestionType;

/// A single (question, ground-truth answer, conversation history) triple.
/// One `EvalInstance` = one row in the benchmark report.
/// Source creation metadata belongs to the turns. Evaluator request timings
/// and Brain acknowledgment clocks belong to the replay's write observations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalInstance {
    /// Benchmark-scoped question identifier (must be unique within
    /// the dataset's run).
    pub question_id: String,
    /// The question text — what the agent will be asked to answer.
    pub question: String,
    /// Ground-truth answer supplied to the judge independently of replay.
    pub answer: String,
    /// The evaluation dimension this question targets (used for the
    /// per-dimension accuracy breakdown).
    pub question_type: QuestionType,
    /// Dataset-native category label when the source provides one.
    #[serde(default)]
    pub dataset_category: Option<String>,
    /// Optional conversation key — instances sharing the same
    /// `conversation_id` are ingested once and queried per-question.
    /// `None` means each question gets its own isolated session.
    pub conversation_id: Option<String>,
    /// The conversation turns that must be ingested before the
    /// question can be asked. Empty when the dataset only provides
    /// the question text.
    pub sessions: Arc<[Session]>,
    /// Where the dataset records the answer to lie in `sessions`.
    pub evidence: Evidence,
    /// When the question is asked, where the dataset defines it; omitted
    /// otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asked_at: Option<AskedAt>,
}

/// A "session" is a contiguous conversation — a sequence of turns
/// that will be ENCODE'd into the substrate before any RECALL.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    /// Human-readable session id (used only for diagnostics).
    pub session_id: String,
    /// Turns in replay order with their source creation metadata, when supplied.
    pub turns: Vec<TurnRecord>,
}

#[cfg(test)]
mod serialized_shape_tests {
    use serde_json::Value;

    use super::{EvalInstance, Session};
    use crate::bench::core::asked_at::AskedAt;
    use crate::bench::datasets::{Evidence, Reach, TurnRef};
    use crate::client::turn::TurnRecord;
    use crate::domain::QuestionType;

    const INSTANCE_JSON: &str = r#"{
        "question_id": "q1",
        "question": "where do i live?",
        "answer": "berlin",
        "question_type": "knowledge_update",
        "dataset_category": null,
        "conversation_id": "c1",
        "sessions": [{
            "session_id": "session-1",
            "turns": [{
                "session_id": 1,
                "role": "user",
                "content": "i moved to berlin",
                "source_context": {
                    "created_at": {
                        "value": {"Civil": {
                            "year": 2022, "month": 11, "day": 11, "hour": 0,
                            "minute": 6, "second": 0, "nanosecond": 0
                        }},
                        "precision": "Minute",
                        "zone": "floating"
                    },
                    "creator": "Nate",
                    "submitter": "archive-import",
                    "audience": [{"agent": "Joanna", "primary": true}],
                    "source": {"id": "D1:1", "title": "Note", "part_of": "session-1"},
                    "attachments": [{"text": "A photograph", "media_type": "image/png"}],
                    "lang": "en",
                    "region": "DE",
                    "segments": [{
                        "span": {"start": 0, "end": 17},
                        "created_at": {
                            "value": {"Civil": {
                                "year": 2022, "month": 11, "day": 10, "hour": 0,
                                "minute": 0, "second": 0, "nanosecond": 0
                            }},
                            "precision": "Day",
                            "zone": "floating"
                        },
                        "creator": "Morgan"
                    }]
                }
            }]
        }],
        "evidence": {"turns": {"refs": [{"session": 1, "turn": 1}], "reach": {"through": 1}}},
        "asked_at": 1668125160000000000
    }"#;

    /// Run artifacts carry source metadata alongside the utterance.
    #[test]
    fn eval_instance_json_is_field_for_field_stable() {
        let expected: Value = serde_json::from_str(INSTANCE_JSON).unwrap();
        let instance = EvalInstance {
            question_id: "q1".to_owned(),
            question: "where do i live?".to_owned(),
            answer: "berlin".to_owned(),
            question_type: QuestionType::KnowledgeUpdate,
            dataset_category: None,
            conversation_id: Some("c1".to_owned()),
            sessions: vec![Session {
                session_id: "session-1".to_owned(),
                turns: vec![TurnRecord {
                    session_id: 1,
                    role: "user".to_owned(),
                    content: "i moved to berlin".to_owned(),
                    source_context: Some(
                        serde_json::from_value(
                            expected["sessions"][0]["turns"][0]["source_context"].clone(),
                        )
                        .unwrap(),
                    ),
                }],
            }]
            .into(),
            evidence: Evidence::Turns {
                refs: vec![TurnRef::new(1, 1)],
                reach: Reach::Through(1),
            },
            asked_at: Some(AskedAt::from_unix_nanos(1_668_125_160_000_000_000)),
        };
        let json = serde_json::to_value(&instance).expect("instance serializes");
        assert_eq!(json, expected);
    }

    #[test]
    fn eval_instance_json_round_trips() {
        let instance: EvalInstance =
            serde_json::from_str(INSTANCE_JSON).expect("instance deserializes");
        assert_eq!(instance.question_type, QuestionType::KnowledgeUpdate);
        assert_eq!(instance.answer, "berlin");
        let turn = &instance.sessions[0].turns[0];
        assert_eq!(turn.role, "user");
        assert_eq!(turn.content, "i moved to berlin");
        assert_eq!(turn.source_turn_id(), Some("D1:1"));
        assert!(turn.source_context.as_ref().unwrap().created_at.is_some());
    }

    #[test]
    fn cloning_an_instance_shares_session_and_turn_allocations() {
        let original: EvalInstance = serde_json::from_str(r#"{"question_id":"q","question":"Q","answer":"A","question_type":"single_hop","dataset_category":null,"conversation_id":"c","sessions":[{"session_id":"s","turns":[{"role":"user","content":"retained history"}]}],"evidence":"unknown"}"#).unwrap();
        let cloned = original.clone();
        assert!(std::sync::Arc::ptr_eq(&original.sessions, &cloned.sessions));
        assert_eq!(
            original.sessions[0].turns.as_ptr(),
            cloned.sessions[0].turns.as_ptr()
        );
        assert_eq!(
            original.sessions[0].turns[0].content.as_ptr(),
            cloned.sessions[0].turns[0].content.as_ptr()
        );
        drop(original);
        assert_eq!(cloned.sessions[0].turns[0].content, "retained history");
    }

    #[test]
    fn empty_shared_sessions_remain_a_json_array() {
        let json = r#"{"question_id":"q","question":"Q","answer":"A","question_type":"single_hop","dataset_category":null,"conversation_id":null,"sessions":[],"evidence":"unknown"}"#;
        let instance: EvalInstance = serde_json::from_str(json).unwrap();
        assert!(instance.sessions.is_empty());
        assert_eq!(serde_json::to_string(&instance).unwrap(), json);
    }
}
