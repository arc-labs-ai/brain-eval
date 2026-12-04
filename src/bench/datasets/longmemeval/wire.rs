//! The `longmemeval_s.json` wire shapes, and the mapping of one row to
//! an evaluation instance.

use serde::Deserialize;

use crate::bench::core::instance::EvalInstance;

use super::sessions::chronological_sessions;
use super::types::map_question_type;

#[derive(Debug, Deserialize)]
pub struct LmeRow {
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
pub struct LmeTurn {
    role: String,
    #[serde(default)]
    content: String,
}

impl LmeTurn {
    /// Consume the raw turn's role and content.
    pub fn into_parts(self) -> (String, String) {
        (self.role, self.content)
    }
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
    pub fn into_eval_instance(self) -> EvalInstance {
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
            sessions: chronological_sessions(self.haystack_sessions, &self.haystack_dates).into(),
        }
    }
}

#[cfg(test)]
pub fn instance_of(text: &str) -> EvalInstance {
    let row: LmeRow = serde_json::from_str(text).expect("parse");
    row.into_eval_instance()
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::bench::core::instance::QuestionType;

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

    #[test]
    fn parses_a_row_with_haystack() {
        let inst = instance_of(sample_row());
        assert_eq!(inst.question_id, "lme-001");
        assert_eq!(inst.question_type, QuestionType::MultiHop);
        assert_eq!(inst.sessions.len(), 1);
        assert_eq!(inst.sessions[0].turns.len(), 2);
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
    #[test]
    fn turn_content_defaults_to_empty_but_role_remains_required() {
        let row = r#"{
            "question_id": "turn-defaults", "question": "q", "answer": "a",
            "haystack_sessions": [[{"role": "assistant"}, {"role": "user", "content": "fact"}]]
        }"#;
        let instance = instance_of(row);
        let turns = &instance.sessions[0].turns;
        assert_eq!(turns.len(), 2);
        assert_eq!(
            (turns[0].role.as_str(), turns[0].content.as_str()),
            ("assistant", "")
        );
        assert_eq!(
            (turns[1].role.as_str(), turns[1].content.as_str()),
            ("user", "fact")
        );
        assert!(turns
            .iter()
            .all(|turn| turn.occurred_at_unix_nanos.is_none()));
        let missing_role = r#"{
            "question_id": "turn-defaults", "question": "q", "answer": "a",
            "haystack_sessions": [[{"content": "fact"}]]
        }"#;
        assert!(serde_json::from_str::<LmeRow>(missing_role).is_err());
    }
}
