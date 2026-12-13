//! LoCoMo evidence loading and memory-text resolution.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::Deserialize;

use super::evidence::{parse_evidence_refs, DiaId};
use crate::bench::datasets::locomo::turn_content;

/// One LoCoMo conversation with the identifiers retrieval ground truth needs:
/// every turn keyed by its `dia_id`, rendered as the text it is ingested as,
/// and every question with the turns its answer is grounded in.
#[derive(Debug, Clone)]
pub struct LanesConversation {
    /// The conversation's `sample_id`, e.g. `conv-26`.
    pub sample_id: String,
    /// Turn text by reference, rendered through
    /// [`crate::bench::datasets::locomo::turn_content`].
    pub turns: BTreeMap<DiaId, String>,
    /// Every question in the conversation, in file order.
    pub questions: Vec<GoldQuestion>,
}

/// One LoCoMo question and the turns its answer is grounded in.
#[derive(Debug, Clone)]
pub struct GoldQuestion {
    /// `<sample_id>-<4-digit index>`, matching the benchmark loader's ids.
    pub question_id: String,
    /// The question text, used verbatim as the retrieval cue.
    pub question: String,
    /// LoCoMo's numeric category, when the file carries one.
    pub category: Option<u8>,
    /// The turns the answer is grounded in, in file order.
    pub evidence: Vec<DiaId>,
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
    pub unresolved_refs: Vec<DiaId>,
    /// Evidence turns whose text matched no memory in the space.
    pub unmatched_turns: Vec<DiaId>,
}

#[derive(Debug, Deserialize)]
struct RawSample {
    #[serde(default = "default_sample_id")]
    sample_id: String,
    #[serde(default)]
    conversation: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    qa: Vec<RawQuestion>,
}

#[derive(Debug, Deserialize)]
struct RawTurn {
    speaker: String,
    text: String,
    #[serde(default)]
    dia_id: Option<String>,
    #[serde(default)]
    date_time: Option<String>,
    #[serde(default)]
    blip_caption: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawQuestion {
    question: String,
    #[serde(default)]
    category: Option<u8>,
    #[serde(default)]
    evidence: Vec<String>,
}

fn default_sample_id() -> String {
    "sample-0".to_owned()
}

fn session_number(label: &str) -> Option<u32> {
    let suffix = label.strip_prefix("session_")?;
    if suffix.is_empty() || !suffix.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    suffix.parse().ok()
}

/// Load every conversation in `locomo10.json`, carrying turn references and
/// per-question evidence.
///
/// # Errors
/// Returns the reason the file could not be read or parsed.
pub fn load_conversations(path: &Path) -> Result<Vec<LanesConversation>, String> {
    let bytes = std::fs::read(path)
        .map_err(|error| format!("could not read `{}`: {error}", path.display()))?;
    let samples: Vec<RawSample> = serde_json::from_slice(&bytes)
        .map_err(|error| format!("could not parse `{}`: {error}", path.display()))?;
    samples
        .into_iter()
        .map(|sample| {
            let sample_id = sample.sample_id;
            let mut dates = BTreeMap::new();
            let mut sessions = Vec::new();
            for (label, value) in sample.conversation {
                if let Some(session) = label.strip_suffix("_date_time").and_then(session_number) {
                    let date = value.as_str().ok_or_else(|| {
                        format!("sample `{sample_id}` session {session} date is not a string")
                    })?;
                    dates.insert(session, date.to_owned());
                } else if let Some(session) = session_number(&label) {
                    sessions.push((session, label, value));
                }
            }
            sessions.sort_by_key(|(session, _, _)| *session);
            let mut turns = BTreeMap::new();
            for (session, label, value) in sessions {
                let raw_turns: Vec<RawTurn> = serde_json::from_value(value).map_err(|error| {
                    format!("sample `{sample_id}` session `{label}` is not a turn array: {error}")
                })?;
                for turn in raw_turns {
                    let Some(dia_id) = turn.dia_id else { continue };
                    let Some(dia_id) = parse_evidence_refs(&[dia_id]).into_iter().next() else {
                        continue;
                    };
                    let when = turn
                        .date_time
                        .as_deref()
                        .or(dates.get(&session).map(String::as_str));
                    turns.insert(
                        dia_id,
                        turn_content(
                            when,
                            &turn.speaker,
                            &turn.text,
                            turn.blip_caption.as_deref(),
                        ),
                    );
                }
            }
            let questions = sample
                .qa
                .into_iter()
                .enumerate()
                .map(|(index, question)| GoldQuestion {
                    question_id: format!("{sample_id}-{index:04}"),
                    question: question.question,
                    category: question.category,
                    evidence: parse_evidence_refs(&question.evidence),
                })
                .collect();
            Ok(LanesConversation {
                sample_id,
                turns,
                questions,
            })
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
        "session_2_date_time":"day two","session_2":[{"dia_id":"D2:1","speaker":"Alice","text":"meeting"}]},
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
    fn turn_text_carries_the_session_date_when_the_turn_has_none() {
        let text = &load(FIXTURE)[0].turns[&DiaId {
            session: 2,
            turn: 1,
        }];
        assert!(text.starts_with('['));
        assert!(text.contains("day two"));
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
        memories.insert(
            conversation.turns[&DiaId {
                session: 1,
                turn: 1,
            }]
                .clone(),
            vec![11],
        );
        memories.insert(
            conversation.turns[&DiaId {
                session: 2,
                turn: 1,
            }]
                .clone(),
            vec![21],
        );
        assert_eq!(
            resolve_gold(conversation, &memories)[1].memory_ids,
            BTreeSet::from([11, 21])
        );
    }

    #[test]
    fn two_turns_deduplicated_into_one_memory_yield_one_gold_id() {
        let conversation = &load(FIXTURE)[0];
        let mut memories = BTreeMap::new();
        memories.insert(
            conversation.turns[&DiaId {
                session: 1,
                turn: 1,
            }]
                .clone(),
            vec![7],
        );
        memories.insert(
            conversation.turns[&DiaId {
                session: 2,
                turn: 1,
            }]
                .clone(),
            vec![7],
        );
        assert_eq!(resolve_gold(conversation, &memories)[1].memory_ids.len(), 1);
    }

    #[test]
    fn a_turn_absent_from_the_space_is_reported_unmatched() {
        let conversation = &load(FIXTURE)[0];
        let mut memories = BTreeMap::new();
        memories.insert(
            conversation.turns[&DiaId {
                session: 1,
                turn: 1,
            }]
                .clone(),
            vec![11],
        );
        let gold = &resolve_gold(conversation, &memories)[1];
        assert!(gold.unmatched_turns.contains(&DiaId {
            session: 2,
            turn: 1
        }));
        assert!(!gold.memory_ids.contains(&21));
    }

    #[test]
    fn an_evidence_reference_to_no_such_turn_is_reported_unresolved() {
        let mut conversations = load(FIXTURE);
        conversations[0].questions[0].evidence = vec![DiaId {
            session: 9,
            turn: 9,
        }];
        assert_eq!(
            resolve_gold(&conversations[0], &BTreeMap::new())[0].unresolved_refs,
            vec![DiaId {
                session: 9,
                turn: 9
            }]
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
}
