//! BEAM's evidence: each turn carries a conversation-wide chat `id`, and a
//! question's `source_chat_ids` names the chat turns its answer rests on —
//! a flat list, or lists keyed by role (`first_statement`,
//! `second_statement`, …). Every chat id cited anywhere in that value is a
//! cited turn.

use std::collections::HashMap;

use serde_json::Value;

use crate::bench::datasets::{Evidence, Reach, TurnReach, TurnRef};
use crate::client::turn::TurnRecord;

/// One conversation's turns keyed by chat id, in ingest order.
#[derive(Default)]
pub struct ChatTurns {
    turns: HashMap<u64, TurnRef>,
    reach: TurnReach,
}

impl ChatTurns {
    /// No turn yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record the next turn in ingest order. A turn without a chat id cannot
    /// be cited.
    pub fn push(
        &mut self,
        chat_id: Option<u64>,
        session: &str,
        turn: TurnRef,
        record: &TurnRecord,
    ) {
        if let Some(chat_id) = chat_id {
            self.turns.insert(chat_id, turn);
        }
        self.reach.push(session, turn, record);
    }

    /// The evidence a question's `source_chat_ids` records. A question that
    /// cites no chat id records none; a cited chat id the conversation does
    /// not hold leaves the evidence dangling, with the turns it does hold.
    #[must_use]
    pub fn evidence(&self, cited: Option<&Value>) -> Evidence {
        let mut ids = Vec::new();
        if let Some(cited) = cited {
            chat_ids(cited, &mut ids);
        }
        if ids.is_empty() {
            return Evidence::Unknown;
        }
        let mut refs = Vec::with_capacity(ids.len());
        let mut dangling = false;
        for id in ids {
            match self.turns.get(&id) {
                Some(turn) if !refs.contains(turn) => refs.push(*turn),
                Some(_) => {}
                None => dangling = true,
            }
        }
        let reach = if dangling {
            Reach::Dangling
        } else {
            self.reach.of_turns(&refs)
        };
        Evidence::Turns { refs, reach }
    }
}

/// Every chat id in `value`, in the order they appear.
fn chat_ids(value: &Value, out: &mut Vec<u64>) {
    match value {
        Value::Number(number) => out.extend(number.as_u64()),
        Value::Array(items) => items.iter().for_each(|item| chat_ids(item, out)),
        Value::Object(fields) => fields.values().for_each(|field| chat_ids(field, out)),
        Value::Null | Value::Bool(_) | Value::String(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn user(text: &str) -> TurnRecord {
        TurnRecord {
            session_id: 1,
            role: "user".into(),
            content: text.into(),
            source_context: None,
        }
    }

    fn conversation() -> ChatTurns {
        let mut turns = ChatTurns::new();
        turns.push(Some(0), "session-1", TurnRef::new(1, 1), &user("a"));
        turns.push(Some(1), "session-1", TurnRef::new(1, 2), &user("b"));
        turns.push(Some(2), "session-2", TurnRef::new(2, 1), &user("c"));
        turns.push(None, "session-2", TurnRef::new(2, 2), &user("d"));
        turns
    }

    #[test]
    fn cited_chat_ids_resolve_to_their_turns_in_citation_order() {
        assert_eq!(
            conversation().evidence(Some(&json!([2, 0, 2]))),
            Evidence::Turns {
                refs: vec![TurnRef::new(2, 1), TurnRef::new(1, 1)],
                reach: Reach::Through(3),
            }
        );
    }

    #[test]
    fn chat_ids_keyed_by_role_are_all_cited() {
        let evidence = conversation().evidence(Some(
            &json!({"first_statement": [1], "second_statement": [0]}),
        ));
        assert_eq!(
            evidence.turn_refs(),
            [TurnRef::new(1, 2), TurnRef::new(1, 1)]
        );
    }

    #[test]
    fn a_question_citing_no_chat_id_records_no_evidence() {
        let turns = conversation();
        assert_eq!(turns.evidence(None), Evidence::Unknown);
        assert_eq!(turns.evidence(Some(&json!([]))), Evidence::Unknown);
    }

    #[test]
    fn a_chat_id_the_conversation_does_not_hold_leaves_the_evidence_dangling() {
        assert_eq!(
            conversation().evidence(Some(&json!([1, 99]))),
            Evidence::Turns {
                refs: vec![TurnRef::new(1, 2)],
                reach: Reach::Dangling,
            }
        );
    }
}
