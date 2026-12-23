//! Partition a LoCoMo conversation into sessions in numeric order.

use std::collections::BTreeMap;

use brain_db_sdk::wire::types::{
    AgentKindWire, Attachment, Audience, CreatedAt, Source, SourceContext, SourceKindWire,
};

use crate::bench::core::instance::Session;
use crate::bench::core::AskedAt;
use crate::bench::datasets::{TurnReach, TurnRef};
use crate::client::turn::TurnRecord;

use super::dates::{parse_locomo_datetime, session_instant};
use super::wire::LocomoTurn;

/// The numeric suffix of a `session_<N>` turn-array key, which is both the
/// test for such a key and its chronological position.
///
/// `None` for the `session_<N>_date_time` scalar, the `speaker_*` metadata and
/// anything else whose suffix is not all digits.
fn session_index(label: &str) -> Option<u64> {
    let rest = label.strip_prefix("session_")?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse().ok()
}

/// One sample's conversation: its sessions in ingest order and the reach of
/// every turn, keyed by the turn's `dia_id`.
pub struct Conversation {
    /// The sessions in numeric order, turns in file order.
    pub sessions: Vec<Session>,
    /// The reach of each turn, for placing a question's evidence.
    pub reach: TurnReach,
    /// When the conversation's questions are asked: the latest session's
    /// date and time. `None` when no session date reads as an instant.
    pub asked_at: Option<AskedAt>,
}

/// Every declared session is loaded in numeric order, preserving turn order.
///
/// A turn is referenced by its `dia_id`; a turn without a readable one is
/// referenced by its session number and its position in the session.
///
/// # Errors
/// Returns an error when session metadata or turn arrays have an invalid shape.
pub fn build_sessions(
    conversation: BTreeMap<String, serde_json::Value>,
) -> Result<Conversation, String> {
    let speaker_a = conversation
        .get("speaker_a")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);
    let speaker_b = conversation
        .get("speaker_b")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);
    let locale: Option<String> = conversation
        .get("locale")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|error| format!("conversation locale is not a string: {error}"))?
        .flatten();
    let participants = speaker_a
        .as_deref()
        .zip(speaker_b.as_deref())
        .filter(|(a, b)| a != b && !a.trim().is_empty() && !b.trim().is_empty());

    let mut session_arrays = Vec::new();
    let mut session_dates = BTreeMap::new();
    let mut asked_at = None;
    for (label, value) in conversation {
        if let Some(session) = label
            .strip_suffix("_date_time")
            .filter(|session| session_index(session).is_some())
        {
            let date = value
                .as_str()
                .ok_or_else(|| format!("`{label}` is not a date string for session `{session}`"))?;
            session_dates.insert(session.to_owned(), parse_locomo_datetime(date));
            asked_at = asked_at.max(session_instant(date));
        } else if let Some(index) = session_index(&label) {
            session_arrays.push((index, label, value));
        }
    }
    session_arrays.sort_by_key(|&(index, _, _)| index);

    let mut sessions = Vec::with_capacity(session_arrays.len());
    let mut reach = TurnReach::new();
    for (session_id, label, value) in session_arrays {
        let session_number = u32::try_from(session_id)
            .ok()
            .filter(|number| *number > 0)
            .ok_or_else(|| format!("session `{label}` must have a positive session number"))?;
        let turns: Vec<LocomoTurn> = serde_json::from_value(value)
            .map_err(|e| format!("session `{label}` is not an array of turns: {e}"))?;
        let session_date = session_dates.remove(&label).flatten();
        let mut records = Vec::with_capacity(turns.len());
        for (index, turn) in turns.into_iter().enumerate() {
            let position = u32::try_from(index + 1)
                .map_err(|_| format!("session `{label}` holds too many turns"))?;
            let turn_ref = turn
                .id
                .as_deref()
                .and_then(TurnRef::parse)
                .unwrap_or(TurnRef::new(session_number, position));
            let record = normalize_turn(
                turn,
                &label,
                session_id,
                index + 1,
                session_date.as_ref(),
                participants,
                locale.as_deref(),
            );
            reach.push(&label, turn_ref, &record);
            records.push(record);
        }
        sessions.push(Session {
            turns: records,
            session_id: label,
        });
    }
    Ok(Conversation {
        sessions,
        reach,
        asked_at,
    })
}

fn normalize_turn(
    turn: LocomoTurn,
    session_label: &str,
    session_id: u64,
    position: usize,
    session_date: Option<&CreatedAt>,
    participants: Option<(&str, &str)>,
    session_locale: Option<&str>,
) -> TurnRecord {
    // Only a turn without a supplied clock inherits the session clock.
    let created_at = match turn.created_at {
        Some(date) => parse_locomo_datetime(&date),
        None => session_date.cloned(),
    };
    let primary = match participants {
        Some((a, b)) if turn.creator == a => Some(b),
        Some((a, b)) if turn.creator == b => Some(a),
        _ => None,
    };
    let audience = primary
        .map(|agent| Audience {
            agent: agent.to_owned(),
            primary: true,
        })
        .into_iter()
        .collect();
    // A turn without an explicit ID is identified by its position in the session.
    let id = turn
        .id
        .filter(|id| !id.trim().is_empty())
        .unwrap_or_else(|| format!("{session_label}:{position}"));
    let attachments = turn
        .attachment_text
        .map(|text| Attachment {
            text,
            media_type: "application/octet-stream".into(),
        })
        .into_iter()
        .collect();
    let locale = turn.locale.as_deref().or(session_locale);
    // Every turn is one person speaking to the session's other participant.
    let participants = participants
        .map(|(a, b)| vec![a.to_owned(), b.to_owned()])
        .unwrap_or_default();
    TurnRecord {
        session_id,
        role: "user".to_owned(),
        content: turn.text,
        source_context: Some(SourceContext {
            created_at,
            creator: Some(turn.creator),
            audience,
            source: Some(Source {
                id: Some(id.into()),
                title: turn.title.map(Into::into),
                part_of: Some(session_label.into()),
            }),
            attachments,
            lang: locale.map(Into::into),
            region: locale.and_then(locale_region).map(Into::into),
            source_kind: Some(SourceKindWire::ConversationTurn),
            creator_kind: Some(AgentKindWire::Person),
            participants,
            ..SourceContext::default()
        }),
    }
}

fn locale_region(locale: &str) -> Option<&str> {
    let mut subtags = locale.split('-').peekable();
    let language = subtags.next()?;
    if !(2..=8).contains(&language.len()) || !language.bytes().all(|b| b.is_ascii_alphabetic()) {
        return None;
    }
    if language.len() <= 3 {
        for _ in 0..3 {
            if subtags
                .next_if(|tag| tag.len() == 3 && tag.bytes().all(|b| b.is_ascii_alphabetic()))
                .is_none()
            {
                break;
            }
        }
    }
    subtags.next_if(|tag| tag.len() == 4 && tag.bytes().all(|b| b.is_ascii_alphabetic()));
    subtags.next().filter(|tag| {
        (tag.len() == 2 && tag.bytes().all(|b| b.is_ascii_alphabetic()))
            || (tag.len() == 3 && tag.bytes().all(|b| b.is_ascii_digit()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::datasets::locomo::wire::LocomoSample;

    /// Twelve sessions, listed in scrambled source order, with a two-digit
    /// label among them. Used by the ordering tests; nine or fewer sessions
    /// cannot exercise them, because up to `session_9` the lexicographic and
    /// numeric orders coincide.
    fn twelve_session_text() -> &'static str {
        r#"[
            {
                "sample_id": "sample-0",
                "conversation": {
                    "speaker_a": "Alice",
                    "speaker_b": "Bob",
                    "session_7":  [{"speaker": "Alice", "text": "s7"}],
                    "session_12": [{"speaker": "Alice", "text": "s12"}],
                    "session_1":  [{"speaker": "Alice", "text": "s1"}],
                    "session_3":  [{"speaker": "Alice", "text": "s3"}],
                    "session_10": [{"speaker": "Alice", "text": "s10"}],
                    "session_2":  [
                        {"speaker": "Alice", "text": "first"},
                        {"speaker": "Bob",   "text": "second"},
                        {"speaker": "Alice", "text": "third"}
                    ],
                    "session_11_date_time": "1:56 pm on 8 May, 2023",
                    "session_11": [{"speaker": "Alice", "text": "s11"}],
                    "session_5":  [{"speaker": "Alice", "text": "s5"}],
                    "session_4":  [{"speaker": "Alice", "text": "s4"}],
                    "session_9":  [{"speaker": "Alice", "text": "s9"}],
                    "session_6":  [{"speaker": "Alice", "text": "s6"}],
                    "session_8":  [{"speaker": "Alice", "text": "s8"}]
                },
                "qa": [{"question": "q", "answer": "a", "category": 1}]
            }
        ]"#
    }

    fn one_sample(text: &str) -> LocomoSample {
        let mut samples: Vec<LocomoSample> = serde_json::from_str(text).expect("parse");
        assert_eq!(samples.len(), 1, "fixture must carry exactly one sample");
        samples.pop().expect("one sample")
    }

    fn session_labels(text: &str) -> Vec<String> {
        let samples: Vec<LocomoSample> = serde_json::from_str(text).expect("parse");
        let mut out = Vec::new();
        for s in samples {
            s.expand_into(&mut out).expect("expand");
        }
        out[0]
            .sessions
            .iter()
            .map(|s| s.session_id.clone())
            .collect()
    }

    /// Sessions are ingested in conversation order — the order of the numeric
    /// suffix — not in the lexicographic order of the label.
    ///
    /// This replaces a two-session test that asserted the lexicographic order
    /// and so could never fail: below `session_10` the two orders are the same.
    /// The fixture therefore carries twelve sessions, where a `BTreeMap`'s own
    /// order starts `session_1, session_10, session_11, session_12, session_2`.
    ///
    /// Order here is load-bearing because it is *ingest* order. On the server
    /// the space-timeline index is keyed on `created_at`, and the temporal-edge
    /// worker walks that index to pick each new memory's `FollowedBy`
    /// predecessor — so the sequence we push these sessions in is the narrative
    /// chain the server builds, whatever per-turn event times we also send.
    #[test]
    fn sessions_are_ordered_by_numeric_suffix() {
        let labels = session_labels(twelve_session_text());
        assert_eq!(
            labels,
            vec![
                "session_1",
                "session_2",
                "session_3",
                "session_4",
                "session_5",
                "session_6",
                "session_7",
                "session_8",
                "session_9",
                "session_10",
                "session_11",
                "session_12",
            ],
            "sessions must be in numeric order; \
             `session_11_date_time` must not become a thirteenth session"
        );
    }

    /// Ordering the sessions must not reorder the turns inside one: the numeric
    /// suffix sets the position of the session, and the array sets the position
    /// of each turn within it.
    #[test]
    fn turn_order_within_a_session_is_preserved() {
        let samples: Vec<LocomoSample> =
            serde_json::from_str(twelve_session_text()).expect("parse");
        let mut out = Vec::new();
        for s in samples {
            s.expand_into(&mut out).expect("expand");
        }
        let session_2 = out[0]
            .sessions
            .iter()
            .find(|s| s.session_id == "session_2")
            .expect("session_2");
        let texts: Vec<&str> = session_2.turns.iter().map(|t| t.content.as_str()).collect();
        assert_eq!(texts, vec!["first", "second", "third"]);
    }

    #[test]
    fn turns_carry_their_numeric_session_suffix() {
        let mut instances = Vec::new();
        one_sample(twelve_session_text())
            .expand_into(&mut instances)
            .expect("expand fixture");
        let session_ids: Vec<_> = instances[0]
            .sessions
            .iter()
            .flat_map(|session| session.turns.iter().map(|turn| turn.session_id))
            .collect();
        assert_eq!(session_ids, [1, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    }

    /// A `session_<N>` whose value is not an array of turns fails the load
    /// instead of being skipped.
    ///
    /// Skipping it is the one way the ingested corpus could end up shorter
    /// than the file with nothing in the run saying so: the turns disappear
    /// from every QA in the sample, accuracy drops, and the drop is
    /// indistinguishable from a model result. The failure must name the
    /// session so the operator can find it in the file.
    #[test]
    fn a_session_that_is_not_an_array_of_turns_fails_the_load() {
        let text = r#"[
            {
                "sample_id": "sample-0",
                "conversation": {
                    "speaker_a": "Alice",
                    "speaker_b": "Bob",
                    "session_1": [{"speaker": "Alice", "text": "s1"}],
                    "session_2": {"speaker": "Alice", "text": "not an array"}
                },
                "qa": [{"question": "q", "answer": "a", "category": 1}]
            }
        ]"#;
        let sample = one_sample(text);
        let mut out = Vec::new();
        let reason = sample.expand_into(&mut out).expect_err(
            "a `session_<N>` that is not an array of turns must fail the load, \
             not vanish from the corpus",
        );
        assert!(
            reason.contains("session_2"),
            "the failure must name the session that could not be read: {reason}"
        );
        assert!(
            out.is_empty(),
            "a sample that failed to load must contribute no instances; \
             got {} from a corpus that is short by one session",
            out.len()
        );
    }

    /// A turn missing `text` is the same refusal: the array parses, its
    /// elements do not.
    #[test]
    fn a_turn_missing_a_required_field_fails_the_load() {
        let text = r#"[
            {
                "sample_id": "sample-0",
                "conversation": {
                    "session_1": [{"speaker": "Alice"}]
                },
                "qa": [{"question": "q", "answer": "a", "category": 1}]
            }
        ]"#;
        let sample = one_sample(text);
        let mut out = Vec::new();
        let reason = sample
            .expand_into(&mut out)
            .expect_err("a turn without `text` must fail the load");
        assert!(
            reason.contains("session_1"),
            "the failure must name the session: {reason}"
        );
    }

    /// A present session timestamp must be a string.
    #[test]
    fn a_session_date_that_is_not_a_string_fails_the_load() {
        for malformed in ["1683561360", "null", "[\"8 May, 2023\"]"] {
            let text = format!(
                r#"[
                {{
                    "sample_id": "sample-0",
                    "conversation": {{
                        "session_1": [{{"speaker": "Alice", "text": "s1"}}],
                        "session_1_date_time": {malformed}
                    }},
                    "qa": [{{"question": "q", "answer": "a", "category": 1}}]
                }}
            ]"#
            );
            let sample = one_sample(&text);
            let mut out = Vec::new();
            let reason = sample.expand_into(&mut out).expect_err(
                "a `session_<N>_date_time` that is not a date string must fail the load, \
                 not leave the session undated",
            );
            assert!(
                reason.contains("session_1"),
                "the failure must name the session that lost its date: {reason}"
            );
            assert!(
                out.is_empty(),
                "a sample that failed to load must contribute no instances; got {}",
                out.len()
            );
        }
    }

    /// The refusal covers the dates that reach a turn, and only those. A
    /// session with no `_date_time` key is ingested undated rather than
    /// refused, and a `*_date_time` key that is not a session's supplies no
    /// session's date, so its type is not this loader's business.
    #[test]
    fn only_a_sessions_own_date_can_fail_the_load() {
        let text = r#"[
            {
                "sample_id": "sample-0",
                "conversation": {
                    "session_1": [{"speaker": "Alice", "text": "s1"}],
                    "session_2": [{"speaker": "Bob", "text": "s2"}],
                    "session_2_date_time": "1:56 pm on 8 May, 2023",
                    "observation_date_time": 1683561360
                },
                "qa": [{"question": "q", "answer": "a", "category": 1}]
            }
        ]"#;
        let sample = one_sample(text);
        let mut out = Vec::new();
        sample
            .expand_into(&mut out)
            .expect("an undated session and a non-session `*_date_time` are both legal");
        let sessions = &out[0].sessions;
        assert_eq!(sessions.len(), 2);
        assert_eq!(sessions[0].turns[0].content, "s1");
        assert!(sessions[0].turns[0]
            .source_context
            .as_ref()
            .unwrap()
            .created_at
            .is_none());
        assert_eq!(sessions[1].turns[0].content, "s2");
        assert!(sessions[1].turns[0]
            .source_context
            .as_ref()
            .unwrap()
            .created_at
            .is_some());
    }

    #[test]
    fn session_index_rejects_non_session_keys() {
        assert_eq!(session_index("session_1"), Some(1));
        assert_eq!(session_index("session_32"), Some(32));
        // The per-session timestamp scalar and the speaker metadata share the
        // map with the turn arrays and must not be read as sessions.
        assert_eq!(session_index("session_2_date_time"), None);
        assert_eq!(session_index("speaker_a"), None);
        assert_eq!(session_index("session_"), None);
        assert_eq!(session_index("session_2a"), None);
        assert_eq!(session_index("conversation"), None);
    }
}
