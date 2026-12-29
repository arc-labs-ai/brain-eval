//! Haystack session ordering: `haystack_dates` decides ingest order, and
//! positional session ids are assigned after the sort.

use brain_db_sdk::wire::types::{AgentKindWire, Source, SourceContext, SourceKindWire};

use crate::bench::core::instance::Session;
use crate::bench::datasets::TurnRef;
use crate::client::turn::TurnRecord;

use super::wire::{LmeTurn, SessionTimestamp};

/// Pair each haystack session with its `haystack_dates` entry, put the pairs
/// in chronological order, and assign positional ids so `session-0` is the
/// earliest session.
///
/// A complete set of valid dates orders sessions by civil day. Sessions on
/// the same day are ordered by clock when every session that day has a clock.
/// Ties, partial chronologies, and undated rows retain their source order.
///
/// Each turn's source record id is its dataset turn reference `D<s>:<t>`,
/// numbered from one by its position in the file's haystack — the numbering
/// the question's `has_answer` evidence turns use — so an acknowledged turn
/// resolves to the evidence it holds whatever order it was ingested in.
pub fn chronological_sessions(
    question_id: &str,
    sessions: Vec<Vec<LmeTurn>>,
    dates: &[String],
    source_ids: &[String],
) -> Vec<Session> {
    let session_count = sessions.len();
    let dates = if dates.len() == session_count {
        dates
    } else {
        &[]
    };
    let mut paired: Vec<_> = (1u32..)
        .zip(sessions)
        .enumerate()
        .map(|(index, (number, turns))| {
            let when = dates
                .get(index)
                .and_then(|date| SessionTimestamp::parse(date));
            (when, index, (number, turns))
        })
        .collect();
    if paired.iter().all(|(when, _, _)| when.is_some()) {
        paired.sort_by_key(|(when, _, _)| when.map(SessionTimestamp::date));
        for day in paired.chunk_by_mut(|(left, _, _), (right, _, _)| {
            left.map(SessionTimestamp::date) == right.map(SessionTimestamp::date)
        }) {
            if day
                .iter()
                .all(|(when, _, _)| when.and_then(SessionTimestamp::clock).is_some())
            {
                day.sort_by_key(|(when, _, _)| when.and_then(SessionTimestamp::clock));
            }
        }
    }

    paired
        .into_iter()
        .enumerate()
        .map(|(index, (when, source_index, (source_number, turns)))| {
            let created_at = when.map(SessionTimestamp::created_at);
            let session_source = format!("{question_id}/session-{source_index}");
            let parent = if source_ids.len() == session_count {
                &source_ids[source_index]
            } else {
                &session_source
            };
            let participants = session_participants(&turns);
            Session {
                session_id: format!("session-{index}"),
                turns: (1u32..)
                    .zip(turns)
                    .map(|(turn_number, turn)| {
                        let (role, content, audience) = turn.into_parts();
                        TurnRecord {
                            source_context: Some(SourceContext {
                                created_at: created_at.clone(),
                                creator: Some(role.clone()),
                                creator_kind: Some(creator_kind(&role)),
                                source_kind: Some(SourceKindWire::ConversationTurn),
                                participants: participants.clone(),
                                audience,
                                source: Some(Source {
                                    id: Some(
                                        TurnRef::new(source_number, turn_number).to_string().into(),
                                    ),
                                    title: None,
                                    part_of: Some(parent.as_str().into()),
                                }),
                                ..SourceContext::default()
                            }),
                            session_id: index as u64 + 1,
                            role,
                            content,
                        }
                    })
                    .collect(),
            }
        })
        .collect()
}

/// Everyone who speaks in the session, in order of first turn.
fn session_participants(turns: &[LmeTurn]) -> Vec<String> {
    let mut participants: Vec<String> = Vec::new();
    for turn in turns {
        if !participants.iter().any(|known| known == turn.role()) {
            participants.push(turn.role().to_owned());
        }
    }
    participants
}

/// The chat's `assistant` role is an AI agent; every other speaker is a person.
fn creator_kind(role: &str) -> AgentKindWire {
    if role == "assistant" {
        AgentKindWire::Agent
    } else {
        AgentKindWire::Person
    }
}

#[cfg(test)]
mod tests {
    use crate::bench::datasets::longmemeval::wire::instance_of;

    /// Twelve sessions whose array order disagrees with `haystack_dates`, with
    /// the content labelled by its chronological position so a wrong order is
    /// readable in the failure. The labels cross the 9→10 boundary and the
    /// scramble includes a same-day, clock-time-only inversion (`s6`/`s7`),
    /// which is the only kind that occurs in `longmemeval_s.json` — all 3,167
    /// of its inverted pairs are inside one day.
    fn scrambled_row() -> &'static str {
        r#"{
            "question_id": "lme-scrambled",
            "question_type": "temporal-reasoning",
            "question": "q",
            "answer": "a",
            "haystack_dates": [
                "2023/05/23 (Tue) 09:00",
                "2023/05/20 (Sat) 02:21",
                "2023/05/28 (Sun) 08:00",
                "2023/05/22 (Mon) 11:21",
                "2023/05/26 (Fri) 04:41",
                "2023/05/21 (Sun) 03:24",
                "2023/05/24 (Wed) 13:03",
                "2023/05/24 (Wed) 09:03",
                "2023/05/29 (Mon) 01:39",
                "2023/05/27 (Sat) 05:50",
                "2023/05/22 (Mon) 04:25",
                "2023/05/25 (Thu) 03:27"
            ],
            "haystack_sessions": [
                [{"role": "user", "content": "s5"}],
                [{"role": "user", "content": "s1"}],
                [{"role": "user", "content": "s11"}],
                [{"role": "user", "content": "s4"}],
                [{"role": "user", "content": "s9"}],
                [{"role": "user", "content": "s2"}],
                [{"role": "user", "content": "s7"}],
                [{"role": "user", "content": "s6"}],
                [{"role": "user", "content": "s12"}],
                [{"role": "user", "content": "s10"}],
                [{"role": "user", "content": "s3"}],
                [{"role": "user", "content": "s8"}]
            ]
        }"#
    }

    /// Sessions are ingested in date order, not in the order the release
    /// listed them.
    ///
    /// This replaces a round-trip check that only ever saw single-session or
    /// already-sorted rows and so could not fail. Reverting
    /// `chronological_sessions` to `sessions.into_iter().enumerate()` makes
    /// this assertion fail with the scrambled sequence verbatim, which is how
    /// the fix was confirmed to be doing something.
    ///
    /// Ingest order is what is at stake: the server's space-timeline index is
    /// keyed on `created_at`, and the temporal-edge worker walks that index to
    /// pick each new memory's `FollowedBy` predecessor, so this sequence is
    /// the narrative chain the server builds.
    #[test]
    fn sessions_are_ordered_by_date_not_by_array_position() {
        let inst = instance_of(scrambled_row());
        let order: Vec<&str> = inst
            .sessions
            .iter()
            .map(|session| session.turns[0].content.as_str())
            .collect();
        assert_eq!(
            order,
            vec!["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12",],
            "sessions must be ingested in `haystack_dates` order",
        );
        // Positional ids are assigned after ordering, so `session-0` is the
        // earliest session and not whichever one was listed first.
        assert_eq!(inst.sessions[0].session_id, "session-0");
        assert_eq!(inst.sessions[11].session_id, "session-11");
    }

    /// Reordering must not touch the turns inside a session: the date places
    /// the session, the array places each turn within it.
    #[test]
    fn turn_order_within_a_session_is_preserved() {
        let inst = instance_of(
            r#"{
                "question_id": "lme-turns",
                "question_type": "multi-session",
                "question": "q",
                "answer": "a",
                "haystack_dates": [
                    "2023/05/25 (Thu) 03:27",
                    "2023/05/20 (Sat) 02:21"
                ],
                "haystack_sessions": [
                    [{"role": "user", "content": "later-first"},
                     {"role": "assistant", "content": "later-second"}],
                    [{"role": "user", "content": "earlier-first"},
                     {"role": "assistant", "content": "earlier-second"}]
                ]
            }"#,
        );
        let contents: Vec<&str> = inst
            .sessions
            .iter()
            .flat_map(|session| session.turns.iter().map(|turn| turn.content.as_str()))
            .collect();
        assert_eq!(
            contents,
            vec![
                "earlier-first",
                "earlier-second",
                "later-first",
                "later-second"
            ],
        );
    }

    #[test]
    fn repeated_session_ids_keep_distinct_turn_sources_in_ingest_order() {
        let inst = instance_of(
            r#"{
                "question_id": "lme-sources", "question": "q", "answer": "a",
                "haystack_dates": ["2023/05/25", "2023/05/20"],
                "haystack_session_ids": ["s-1", "s-1"],
                "haystack_sessions": [
                    [{"role": "user", "content": "same", "recipient": "Agent A"}],
                    [{"role": "user", "content": "same"}]
                ]
            }"#,
        );
        let first = inst.sessions[0].turns[0].source_context.as_ref().unwrap();
        let second = inst.sessions[1].turns[0].source_context.as_ref().unwrap();
        for (context, id) in [(first, "D2:1"), (second, "D1:1")] {
            let source = context.source.as_ref().unwrap();
            assert_eq!(source.id.as_deref(), Some(id));
            assert_eq!(source.part_of.as_deref(), Some("s-1"));
        }
        assert!(first.audience.is_empty());
        assert_eq!(second.audience.len(), 1);
        assert_eq!(second.audience[0].agent, "Agent A");
        assert!(second.audience[0].primary);
    }

    /// Same-day sessions keep their release order when clocks tie or are incomplete.
    #[test]
    fn same_day_ties_and_partial_clocks_keep_release_order() {
        for dates in [
            r#"["2023/05/20 (Sat) 02:21", "2023/05/20 (Sat) 02:21", "2023/05/20 (Sat) 02:21"]"#,
            r#"["2023/05/20 (Sat) 02:21", "2023/05/20", "2023/05/20 (Sat) 01:21"]"#,
        ] {
            let inst = instance_of(&format!(
                r#"{{
                    "question_id": "lme-tie",
                    "question_type": "multi-session",
                    "question": "q",
                    "answer": "a",
                    "haystack_dates": {dates},
                    "haystack_sessions": [
                        [{{"role": "user", "content": "first"}}],
                        [{{"role": "user", "content": "second"}}],
                        [{{"role": "user", "content": "third"}}]
                    ]
                }}"#,
            ));
            let order: Vec<&str> = inst
                .sessions
                .iter()
                .map(|session| session.turns[0].content.as_str())
                .collect();
            assert_eq!(order, ["first", "second", "third"], "dates={dates}");
        }
    }

    /// Partial chronologies keep source order and preserve aligned, valid dates.
    #[test]
    fn a_row_without_usable_dates_keeps_source_order() {
        for (dates, has_second_date) in [
            (r#"[]"#, false),
            (r#"["2023/05/25 (Thu) 03:27"]"#, false),
            (r#"["not a date", "2023/05/20 (Sat) 02:21"]"#, true),
            (
                r#"["2023/05/25 (Thu) 24:00", "2023/05/20 (Sat) 02:21"]"#,
                true,
            ),
        ] {
            let inst = instance_of(&format!(
                r#"{{
                    "question_id": "lme-undated",
                    "question_type": "multi-session",
                    "question": "q",
                    "answer": "a",
                    "haystack_dates": {dates},
                    "haystack_sessions": [
                        [{{"role": "user", "content": "listed-first"}}],
                        [{{"role": "user", "content": "listed-second"}}]
                    ]
                }}"#
            ));
            let order: Vec<&str> = inst
                .sessions
                .iter()
                .map(|session| session.turns[0].content.as_str())
                .collect();
            assert_eq!(
                order,
                vec!["listed-first", "listed-second"],
                "dates={dates}"
            );
            let has_created_at: Vec<_> = inst
                .sessions
                .iter()
                .flat_map(|session| &session.turns)
                .map(|turn| turn.source_context.as_ref().unwrap().created_at.is_some())
                .collect();
            assert_eq!(has_created_at, [false, has_second_date], "dates={dates}");
        }
    }
}
