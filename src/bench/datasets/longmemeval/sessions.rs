//! Haystack session ordering: `haystack_dates` decides ingest order, and
//! positional session ids are assigned after the sort.

use crate::bench::core::instance::Session;
use crate::client::turn::TurnRecord;

use super::dates::parse_longmemeval_date;
use super::wire::LmeTurn;

/// Pair each haystack session with its `haystack_dates` entry, put the pairs
/// in chronological order, and assign positional ids so `session-0` is the
/// earliest session rather than whichever one the release happened to list
/// first.
///
/// Reordering only happens when the row hands us a chronology we can trust
/// end to end: `haystack_dates` the same length as `haystack_sessions`, and
/// every entry parsing. A row that fails either test is ingested in its
/// source order with no event times — better to lose the anchoring than to
/// invent an order from a partial list. In `longmemeval_s.json` all 500 rows
/// pass: the two arrays always agree in length and all 23,867 timestamps
/// parse.
///
/// The sort is stable, which matters for the 60 adjacent pairs in the file
/// that share a timestamp exactly.
pub fn chronological_sessions(sessions: Vec<Vec<LmeTurn>>, dates: &[String]) -> Vec<Session> {
    let stamps: Option<Vec<u64>> = if dates.len() == sessions.len() {
        dates.iter().map(|d| parse_longmemeval_date(d)).collect()
    } else {
        None
    };

    let mut paired: Vec<(Option<u64>, Vec<LmeTurn>)> = match stamps {
        Some(stamps) => stamps.into_iter().map(Some).zip(sessions).collect(),
        // All keys `None`, so the stable sort below is a no-op and source
        // order survives.
        None => sessions.into_iter().map(|turns| (None, turns)).collect(),
    };
    paired.sort_by_key(|(when, _)| *when);

    paired
        .into_iter()
        .enumerate()
        .map(|(index, (when, turns))| Session {
            session_id: format!("session-{index}"),
            turns: turns
                .into_iter()
                .map(|turn| {
                    let (role, content) = turn.into_parts();
                    TurnRecord {
                        speaker: Some(role.clone()),
                        session_id: index as u64 + 1,
                        role,
                        content,
                        // The session's date, as a structured event time, so the
                        // server anchors a relative reference in the utterance
                        // ("last Tuesday") to when the session happened rather
                        // than to when the benchmark ingested it.
                        occurred_at_unix_nanos: when,
                    }
                })
                .collect(),
        })
        .collect()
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

    /// Equal timestamps keep their release order — the sort is stable. Sixty
    /// adjacent pairs in `longmemeval_s.json` are exact ties, and a report
    /// should not move depending on how a sort breaks them.
    #[test]
    fn equal_timestamps_keep_release_order() {
        let inst = instance_of(
            r#"{
                "question_id": "lme-tie",
                "question_type": "multi-session",
                "question": "q",
                "answer": "a",
                "haystack_dates": [
                    "2023/05/20 (Sat) 02:21",
                    "2023/05/20 (Sat) 02:21",
                    "2023/05/20 (Sat) 02:21"
                ],
                "haystack_sessions": [
                    [{"role": "user", "content": "first"}],
                    [{"role": "user", "content": "second"}],
                    [{"role": "user", "content": "third"}]
                ]
            }"#,
        );
        let order: Vec<&str> = inst
            .sessions
            .iter()
            .map(|session| session.turns[0].content.as_str())
            .collect();
        assert_eq!(order, vec!["first", "second", "third"]);
    }

    /// A row whose dates are missing, short, or unparseable is ingested in
    /// source order with no event times. Inventing an order from a partial
    /// list would be worse than losing the anchoring.
    #[test]
    fn a_row_without_usable_dates_keeps_source_order() {
        for dates in [
            r#"[]"#,
            r#"["2023/05/25 (Thu) 03:27"]"#,
            r#"["not a date", "2023/05/20 (Sat) 02:21"]"#,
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
            assert!(inst
                .sessions
                .iter()
                .flat_map(|session| &session.turns)
                .all(|turn| turn.occurred_at_unix_nanos.is_none()));
        }
    }
}
