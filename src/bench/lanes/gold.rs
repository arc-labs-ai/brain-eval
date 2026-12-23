//! LoCoMo ground truth for the lanes instrument: the benchmark loader's
//! instances regrouped by conversation, with every turn keyed by its `dia_id`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::bench::core::instance::EvalInstance;
use brain_db_sdk::wire::types::RecallTimeWindowWire;

use crate::bench::core::AskedAt;
use crate::bench::datasets::locomo;
use crate::bench::datasets::TurnRef;

/// One LoCoMo conversation with the identifiers retrieval ground truth needs:
/// every turn keyed by its `dia_id`, rendered as the text it is ingested as,
/// and every question with the turns its answer is grounded in.
#[derive(Debug, Clone)]
pub struct LanesConversation {
    /// The conversation's `sample_id`, e.g. `conv-26`.
    pub sample_id: String,
    /// The exact ingested utterance for each turn with a `dia_id`.
    pub turns: BTreeMap<TurnRef, String>,
    /// Every question in the conversation, in file order.
    pub questions: Vec<GoldQuestion>,
}

/// One LoCoMo question and the turns its answer is grounded in.
#[derive(Debug, Clone)]
pub struct GoldQuestion {
    /// `<sample_id>-<4-digit index>`, the benchmark loader's id.
    pub question_id: String,
    /// The question text, used verbatim as the retrieval cue.
    pub question: String,
    /// LoCoMo's numeric category, when the file carries one.
    pub category: Option<u8>,
    /// The turns the answer is grounded in, in file order.
    pub evidence: Vec<TurnRef>,
    /// When the question is asked: the conversation's last session time.
    pub asked_at: Option<AskedAt>,
}

impl GoldQuestion {
    /// The window this question's recall carries: the instant it is asked,
    /// when the conversation defines one and `question_time` is on, as the
    /// measured arm of a run sends it.
    #[must_use]
    pub fn time_window(&self, question_time: bool) -> Option<RecallTimeWindowWire> {
        self.asked_at
            .filter(|_| question_time)
            .map(AskedAt::time_window)
    }
}

/// A question's gold memory ids, resolved against one ingested space.
#[derive(Debug, Clone)]
pub struct GoldSet {
    /// The question these ids answer.
    pub question_id: String,
    /// Every memory id that holds one of the question's evidence turns.
    /// Deduplication at write time can map two turns onto one memory, so
    /// this is a set and can be smaller than the evidence list.
    pub memory_ids: BTreeSet<u128>,
    /// Evidence references that named no turn in the conversation.
    pub unresolved_refs: Vec<TurnRef>,
    /// Evidence turns whose text matched no memory in the space.
    pub unmatched_turns: Vec<TurnRef>,
}

/// Load every conversation in the LoCoMo file at `path` that asks a
/// question, in file order, through the benchmark loader.
///
/// # Errors
/// Returns the reason the file could not be read or parsed.
pub fn load_conversations(path: &Path) -> Result<Vec<LanesConversation>, String> {
    let instances = locomo::load_file(path).map_err(|error| error.to_string())?;
    let mut conversations: Vec<LanesConversation> = Vec::new();
    for instance in instances {
        let sample_id = instance.conversation_id.clone().unwrap_or_default();
        if conversations
            .last()
            .is_none_or(|last| last.sample_id != sample_id)
        {
            conversations.push(LanesConversation {
                turns: dia_turns(&instance),
                sample_id,
                questions: Vec::new(),
            });
        }
        if let Some(conversation) = conversations.last_mut() {
            conversation.questions.push(GoldQuestion {
                category: instance
                    .dataset_category
                    .as_deref()
                    .and_then(|category| category.parse().ok()),
                evidence: instance.evidence.turn_refs().to_vec(),
                asked_at: instance.asked_at,
                question_id: instance.question_id,
                question: instance.question,
            });
        }
    }
    Ok(conversations)
}

/// The conversation's turns that carry a `dia_id`, keyed by it.
fn dia_turns(instance: &EvalInstance) -> BTreeMap<TurnRef, String> {
    instance
        .sessions
        .iter()
        .flat_map(|session| &session.turns)
        .filter_map(|turn| {
            let dia_id = TurnRef::parse(turn.source_turn_id()?)?;
            Some((dia_id, turn.content.clone()))
        })
        .collect()
}

/// Resolve every question's evidence to the memory ids that hold those turns.
///
/// `memories_by_text` maps a stored memory's exact text to the ids that carry
/// it. A question whose evidence resolves to no memory id is still returned,
/// so a caller can report how much of the conversation it could not label
/// rather than silently scoring a smaller set.
#[must_use]
pub fn resolve_gold(
    conversation: &LanesConversation,
    memories_by_text: &BTreeMap<String, Vec<u128>>,
) -> Vec<GoldSet> {
    conversation
        .questions
        .iter()
        .map(|question| {
            let mut memory_ids = BTreeSet::new();
            let mut unresolved_refs = Vec::new();
            let mut unmatched_turns = Vec::new();
            for evidence in &question.evidence {
                let Some(text) = conversation.turns.get(evidence) else {
                    unresolved_refs.push(*evidence);
                    continue;
                };
                let Some(ids) = memories_by_text.get(text) else {
                    unmatched_turns.push(*evidence);
                    continue;
                };
                memory_ids.extend(ids.iter().copied());
            }
            GoldSet {
                question_id: question.question_id.clone(),
                memory_ids,
                unresolved_refs,
                unmatched_turns,
            }
        })
        .collect()
}

/// Which loaded conversation an ingested space holds, chosen by how many of
/// its turns appear verbatim among the space's memory texts, with that count.
/// `None` when no conversation matched a single turn.
#[must_use]
pub fn identify_conversation<'a>(
    conversations: &'a [LanesConversation],
    memories_by_text: &BTreeMap<String, Vec<u128>>,
) -> Option<(&'a LanesConversation, usize)> {
    conversations
        .iter()
        .map(|conversation| {
            let count = conversation
                .turns
                .values()
                .filter(|text| memories_by_text.contains_key(*text))
                .count();
            (conversation, count)
        })
        .filter(|(_, count)| *count > 0)
        .max_by_key(|(_, count)| *count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    const FIXTURE: &str = r#"[
      {"sample_id":"conv-26","conversation":{
        "session_1":[{"dia_id":"D1:1","speaker":"Alice","text":"hello"},{"dia_id":"D1:2","speaker":"Bob","text":"report"}],
        "session_2_date_time":"1:56 pm on 8 May, 2023","session_2":[{"dia_id":"D2:1","speaker":"Alice","text":"meeting","blip_caption":"conference table"}]},
        "qa":[{"question":"q1","category":1,"evidence":["D1:2"]},{"question":"q2","evidence":["D1:1 D2:1"]}]
      }
    ]"#;

    const FIXTURE_WITH_UNREFERENCED_TURN: &str = r#"[
      {"sample_id":"conv-26","conversation":{
        "session_1":[{"dia_id":"D1:1","speaker":"Alice","text":"hello"},{"dia_id":"D1:2","speaker":"Bob","text":"report"},{"speaker":"Alice","text":"ignored"}],
        "session_2_date_time":"day two","session_2":[{"dia_id":"D2:1","speaker":"Alice","text":"meeting"}]},
        "qa":[{"question":"q1","evidence":["D1:2"]},{"question":"q2","evidence":["D1:1 D2:1"]}]
      }
    ]"#;

    /// Every fixture gets its own file. The test runner runs these in
    /// parallel, so a shared path lets one case truncate the bytes another is
    /// still reading.
    fn load(text: &str) -> Vec<LanesConversation> {
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let unique = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "brain-eval-lanes-fixture-{}-{unique}.json",
            std::process::id()
        ));
        fs::write(&path, text).expect("write fixture");
        let result = load_conversations(&path).expect("load fixture");
        fs::remove_file(path).expect("remove fixture");
        result
    }

    #[test]
    fn turns_are_keyed_by_their_dia_id() {
        assert_eq!(load(FIXTURE)[0].turns.len(), 3);
    }

    #[test]
    fn a_turn_without_a_dia_id_is_not_loadable() {
        assert_eq!(load(FIXTURE_WITH_UNREFERENCED_TURN)[0].turns.len(), 3);
    }

    #[test]
    fn gold_matches_the_utterance_without_source_metadata() {
        let text = &load(FIXTURE)[0].turns[&TurnRef::new(2, 1)];
        assert_eq!(text, "meeting");
    }

    #[test]
    fn question_ids_are_the_sample_id_and_a_four_digit_index() {
        let questions = &load(FIXTURE)[0].questions;
        assert!(questions[0].question_id.ends_with("-0000"));
        assert!(questions[1].question_id.ends_with("-0001"));
    }

    #[test]
    fn evidence_is_parsed_into_turn_references() {
        assert_eq!(load(FIXTURE)[0].questions[1].evidence.len(), 2);
    }

    #[test]
    fn gold_resolves_evidence_turns_to_memory_ids() {
        let conversation = &load(FIXTURE)[0];
        let mut memories = BTreeMap::new();
        memories.insert(conversation.turns[&TurnRef::new(1, 1)].clone(), vec![11]);
        memories.insert(conversation.turns[&TurnRef::new(2, 1)].clone(), vec![21]);
        assert_eq!(
            resolve_gold(conversation, &memories)[1].memory_ids,
            BTreeSet::from([11, 21])
        );
    }

    #[test]
    fn two_turns_deduplicated_into_one_memory_yield_one_gold_id() {
        let conversation = &load(FIXTURE)[0];
        let mut memories = BTreeMap::new();
        memories.insert(conversation.turns[&TurnRef::new(1, 1)].clone(), vec![7]);
        memories.insert(conversation.turns[&TurnRef::new(2, 1)].clone(), vec![7]);
        assert_eq!(resolve_gold(conversation, &memories)[1].memory_ids.len(), 1);
    }

    #[test]
    fn a_turn_absent_from_the_space_is_reported_unmatched() {
        let conversation = &load(FIXTURE)[0];
        let mut memories = BTreeMap::new();
        memories.insert(conversation.turns[&TurnRef::new(1, 1)].clone(), vec![11]);
        let gold = &resolve_gold(conversation, &memories)[1];
        assert!(gold.unmatched_turns.contains(&TurnRef::new(2, 1)));
        assert!(!gold.memory_ids.contains(&21));
    }

    #[test]
    fn an_evidence_reference_to_no_such_turn_is_reported_unresolved() {
        let mut conversations = load(FIXTURE);
        conversations[0].questions[0].evidence = vec![TurnRef::new(9, 9)];
        assert_eq!(
            resolve_gold(&conversations[0], &BTreeMap::new())[0].unresolved_refs,
            vec![TurnRef::new(9, 9)]
        );
    }

    #[test]
    fn identify_conversation_picks_the_conversation_whose_turns_are_stored() {
        let mut conversations = load(FIXTURE);
        conversations.push(conversations[0].clone());
        let memories = conversations[0]
            .turns
            .values()
            .map(|text| (text.clone(), vec![1]))
            .collect();
        let (chosen, count) = identify_conversation(&conversations, &memories).expect("match");
        assert_eq!(chosen.sample_id, conversations[0].sample_id);
        assert_eq!(count, conversations[0].turns.len());
    }

    /// A lanes recall sees the window the measured arm sends: the
    /// conversation's last session time, and none with question time off.
    #[test]
    fn a_lanes_question_carries_the_measured_arms_window() {
        let conversations = load(FIXTURE);
        let question = &conversations[0].questions[0];
        let asked_at = AskedAt::from_unix_nanos(1_683_554_160_000_000_000);
        assert_eq!(question.asked_at, Some(asked_at));
        assert_eq!(question.time_window(true), Some(asked_at.time_window()));
        assert_eq!(question.time_window(false), None);
    }

    #[test]
    fn a_lanes_question_without_a_session_time_carries_no_window() {
        let conversations = load(FIXTURE_WITH_UNREFERENCED_TURN);
        assert!(conversations[0]
            .questions
            .iter()
            .all(|question| question.time_window(true).is_none()));
    }
}
