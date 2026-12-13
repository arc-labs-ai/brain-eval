//! Partition of a LoCoMo `conversation` object into sessions, their
//! chronological order, and the flattening of each session's turns.

use std::collections::BTreeMap;

use crate::bench::core::instance::Session;
use crate::client::turn::TurnRecord;

use super::dates::parse_locomo_datetime;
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

/// The text one LoCoMo turn is ingested as: the speaker's utterance,
/// attributed, prefixed with its date and followed by its image caption
/// when present. Retrieval ground truth is keyed on this string, so a stored
/// memory's text and the turn it came from must render identically here.
#[must_use]
pub fn turn_content(
    when: Option<&str>,
    speaker: &str,
    text: &str,
    caption: Option<&str>,
) -> String {
    let mut content = match when {
        Some(date) => format!("[{date}] {speaker}: {text}"),
        None => format!("{speaker}: {text}"),
    };
    if let Some(caption) = caption {
        content.push_str(" [shares an image: ");
        content.push_str(caption);
        content.push(']');
    }
    content
}

/// Partition a `conversation` object into its sessions, in chronological
/// order, with every turn flattened, attributed and date-stamped.
///
/// Every `session_<N>` the conversation carries is returned, or none is.
///
/// # Errors
///
/// Fails when a session number is zero, a `session_<N>` value is not an
/// array of turns, or a `session_<N>_date_time` is present but is not a
/// string. The error names the session.
pub fn build_sessions(
    conversation: BTreeMap<String, serde_json::Value>,
) -> Result<Vec<Session>, String> {
    // The conversation map interleaves `session_<N>` turn arrays with
    // scalar metadata: `speaker_a/b` and, crucially, the per-session
    // timestamp at `session_<N>_date_time`. Split the two so we can
    // stamp each turn with its session date — LoCoMo's temporal
    // questions ("When did X happen?") need an absolute date in the
    // ingested text, or the conversation only says "yesterday".
    let mut session_arrays: Vec<(u64, String, serde_json::Value)> = Vec::new();
    let mut session_dates: BTreeMap<String, String> = BTreeMap::new();
    for (label, value) in conversation {
        if let Some(session) = label
            .strip_suffix("_date_time")
            .filter(|session| session_index(session).is_some())
        {
            // The key being present is the file stating that session has a
            // date; a value that is not a string fails the load. An absent
            // key is legal and falls back to the per-turn timestamp.
            match value {
                serde_json::Value::String(date) => {
                    session_dates.insert(session.to_owned(), date);
                }
                other => {
                    return Err(format!(
                        "`{label}` is not a date string: {other}; \
                         session `{session}` would lose every turn's event time"
                    ))
                }
            }
        } else if let Some(index) = session_index(&label) {
            session_arrays.push((index, label, value));
        }
        // else: speaker_a / speaker_b and any other scalar metadata.
    }

    // Put the sessions in chronological order, which is the order of the
    // numeric suffix. `conversation` is a BTreeMap, so its own iteration
    // order is lexicographic over the labels: `session_10` sorts before
    // `session_2`, leaving every session but the first in the wrong slot
    // (18 of 19 in locomo10.json's smallest sample, 31 of 32 in its
    // largest). That the numeric order is the chronological one is checked
    // against the file: all 10 samples carry a `session_<N>_date_time` for
    // every session, and those dates are non-decreasing in numeric order
    // but not in lexicographic order.
    //
    // The per-turn `occurred_at_unix_nanos` set below does not cover for
    // this. On the server a memory row carries ingest time
    // (`created_at_unix_nanos`) and client event time
    // (`occurred_at_unix_nanos`) as two separate fields, both in unix
    // nanos; the space-timeline index is keyed on `created_at_unix_nanos`
    // alone — the `occurred_at` axis has no memory index at all — and the
    // temporal-edge worker range-scans that index to choose each new
    // memory's predecessor for its `FollowedBy` narrative edge. So ingest
    // order alone decides which memory is offered as a predecessor,
    // however accurate the event times are.
    //
    // Be precise about the size of that, because "every session in the
    // wrong slot" is not the same as "every link wrong". Lexicographic
    // order is a set of ascending runs (1, then 10..19, then 2..9), so
    // adjacency survives *inside* a run and breaks only where one restarts:
    // 2 of 18 links in the 19-session sample (`session_1 -> session_10` and
    // `session_19 -> session_2`), 6 of 31 in the 32-session one. Few, but
    // each one chains two turns that are weeks apart in the conversation.
    //
    // The larger distortion is not fixable here and is worth knowing when
    // reading a temporal score: a benchmark ingest delivers the whole
    // conversation in one burst, so every consecutive pair lands inside the
    // worker's window (`DEFAULT_WINDOW_SECONDS`, 30 minutes) and the window
    // never falls where a real session gap of days or weeks does — those
    // gaps are absent from the chain in any ingest order. Clearing the
    // window only makes a pair a candidate, though: the worker drops it
    // unless the two memories' cosine clears its topical gate
    // (`DEFAULT_TEMPORAL_EDGE_TOPICAL_THRESHOLD`, 0.4), so the result is
    // topical fragments, not one continuous narrative. Ingest order decides
    // which pairs are candidates; the cosine gate decides which candidates
    // become edges.
    session_arrays.sort_by_key(|&(index, _, _)| index);

    // Build sessions once per sample; every QA in this sample
    // re-uses them via shared `conversation_id`.
    let mut sessions = Vec::with_capacity(session_arrays.len());
    for (session_id, label, value) in session_arrays {
        if session_id == 0 {
            return Err(format!(
                "session `{label}` must have a positive session number"
            ));
        }
        // A session that does not deserialize fails the load. This is the
        // only point where the ingested corpus could fall short of the file,
        // and silently: a session left out takes its turns out of every QA in
        // the sample, and the shorter conversation scores lower with nothing
        // in the run to distinguish that from a model result.
        let turns: Vec<LocomoTurn> = serde_json::from_value(value)
            .map_err(|e| format!("session `{label}` is not an array of turns: {e}"))?;
        let session_date = session_dates.get(&label).cloned();
        sessions.push(Session {
            turns: turns
                .into_iter()
                .map(|t| {
                    // Prefer a per-turn timestamp; fall back to the
                    // session's. Map every speaker to a `user` turn
                    // (both sides contribute facts) and prefix the
                    // speaker name to preserve attribution.
                    let (speaker, text, date_time, caption) = t.into_parts();
                    let when = date_time.as_deref().or(session_date.as_deref());
                    let content = turn_content(when, &speaker, &text, caption.as_deref());
                    // Also pass the date as a structured event time so
                    // the server anchors relative dates in the utterance
                    // ("yesterday") to the message date, not ingest time.
                    let occurred_at_unix_nanos = when.and_then(parse_locomo_datetime);
                    TurnRecord {
                        speaker: Some(speaker),
                        session_id,
                        role: "user".to_owned(),
                        content,
                        occurred_at_unix_nanos,
                    }
                })
                .collect(),
            session_id: label,
        });
    }
    Ok(sessions)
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
        assert_eq!(texts, vec!["Alice: first", "Bob: second", "Alice: third"]);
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

    /// A `session_<N>_date_time` that is not a string fails the load, the
    /// same refusal as a `session_<N>` that is not an array of turns.
    ///
    /// Skipping it was the one way a session could lose its date in silence.
    /// The date is not decoration: it becomes the `[date]` prefix on every
    /// turn of that session and the turn's `occurred_at_unix_nanos`, so the
    /// session's turns stop carrying an event time and every temporal
    /// question over them is answered from an undated conversation — a drop
    /// indistinguishable from a model result. `locomo10.json` is pinned by
    /// content hash, so a value of any other type means the bytes were
    /// substituted and the file is not the LoCoMo this crate reports against.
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
        assert_eq!(sessions[0].turns[0].content, "Alice: s1");
        assert_eq!(
            sessions[1].turns[0].content,
            "[1:56 pm on 8 May, 2023] Bob: s2"
        );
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
