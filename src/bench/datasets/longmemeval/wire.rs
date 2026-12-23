//! The `longmemeval_s.json` wire shapes, and the mapping of one row to
//! an evaluation instance.

use brain_db_sdk::wire::types::{Audience, CivilDateTime, CreatedAt, TimePoint, TimePrecision};
use serde::Deserialize;

use crate::bench::core::instance::{EvalInstance, Session};
use crate::bench::core::AskedAt;
use crate::bench::datasets::{Evidence, TurnReach, TurnRef};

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
    /// When the question is asked, in the haystack dates' format.
    #[serde(default)]
    question_date: Option<String>,
    // One timestamp per haystack session, parallel to `haystack_sessions`.
    // This is the conversation's chronology, and the release does NOT use it
    // to order the sessions array — see the module docs.
    #[serde(default)]
    haystack_dates: Vec<String>,
    #[serde(default)]
    haystack_session_ids: Vec<String>,
    #[serde(default)]
    haystack_sessions: Vec<Vec<LmeTurn>>,
    /// The haystack sessions the answer is grounded in; every row cites at
    /// least one, abstention rows included.
    #[serde(default)]
    answer_session_ids: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub struct LmeTurn {
    role: String,
    #[serde(default)]
    content: String,
    recipient: Option<String>,
    /// The release's evidence marker. Written only inside annotated sessions.
    #[serde(default)]
    has_answer: bool,
}

impl LmeTurn {
    /// The speaker's role: `user` or `assistant`.
    pub fn role(&self) -> &str {
        &self.role
    }

    /// Whether the release marks this turn as holding the answer.
    pub fn has_answer(&self) -> bool {
        self.has_answer
    }

    pub fn into_parts(self) -> (String, String, Vec<Audience>) {
        let audience = self
            .recipient
            .into_iter()
            .map(|agent| Audience {
                agent,
                primary: true,
            })
            .collect();
        (self.role, self.content, audience)
    }
}

#[derive(Clone, Copy)]
pub struct SessionTimestamp {
    year: i32,
    month: u8,
    day: u8,
    clock: Option<(u8, u8)>,
}

impl SessionTimestamp {
    pub fn parse(input: &str) -> Option<Self> {
        let mut fields = input.split_whitespace();
        let mut date = fields.next()?.split('/');
        let year = date.next()?.parse().ok()?;
        let mut month = date.next()?.parse().ok()?;
        let mut day = date.next()?.parse().ok()?;
        if date.next().is_some() || !(1..=31).contains(&day) {
            return None;
        }

        // An in-range day past the end of its month rolls into the next month.
        let month_days = days_in_month(year, month)?;
        if day > month_days {
            day -= month_days;
            month += 1;
        }

        let mut clock_field = fields.next();
        if clock_field.is_some_and(|field| field.starts_with('(') && field.ends_with(')')) {
            clock_field = fields.next();
        }
        if fields.next().is_some() {
            return None;
        }
        let clock = match clock_field {
            Some(field) => {
                let (hour, minute) = field.split_once(':')?;
                let hour = hour.parse().ok()?;
                let minute = minute.parse().ok()?;
                if hour > 23 || minute > 59 {
                    return None;
                }
                Some((hour, minute))
            }
            None => None,
        };

        Some(Self {
            year,
            month,
            day,
            clock,
        })
    }

    pub fn date(self) -> (i32, u8, u8) {
        (self.year, self.month, self.day)
    }

    pub fn clock(self) -> Option<(u8, u8)> {
        self.clock
    }

    /// The instant this civil timestamp names, read as UTC; a date alone is
    /// its midnight.
    pub fn asked_at(self) -> Option<AskedAt> {
        let (hour, minute) = self.clock.unwrap_or((0, 0));
        let time = jiff::civil::DateTime::new(
            i16::try_from(self.year).ok()?,
            i8::try_from(self.month).ok()?,
            i8::try_from(self.day).ok()?,
            i8::try_from(hour).ok()?,
            i8::try_from(minute).ok()?,
            0,
            0,
        )
        .ok()?;
        AskedAt::from_civil(time)
    }

    pub fn created_at(self) -> CreatedAt {
        let (hour, minute, precision) = match self.clock {
            Some((hour, minute)) => (hour, minute, TimePrecision::Minute),
            None => (0, 0, TimePrecision::Day),
        };
        CreatedAt {
            value: TimePoint::Civil(CivilDateTime {
                year: self.year,
                month: self.month,
                day: self.day,
                hour,
                minute,
                second: 0,
                nanosecond: 0,
            }),
            precision,
            zone: None,
        }
    }
}

/// Parse a session date with an optional parenthesized weekday and `HH:MM`.
/// A clock is civil at minute precision. A date alone has day precision.
#[must_use]
pub fn parse_longmemeval_date(input: &str) -> Option<CreatedAt> {
    SessionTimestamp::parse(input).map(SessionTimestamp::created_at)
}

fn days_in_month(year: i32, month: u8) -> Option<u8> {
    match month {
        2 if year % 400 == 0 || (year % 4 == 0 && year % 100 != 0) => Some(29),
        2 => Some(28),
        4 | 6 | 9 | 11 => Some(30),
        1 | 3 | 5 | 7 | 8 | 10 | 12 => Some(31),
        _ => None,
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
        let asked_at = self
            .question_date
            .as_deref()
            .and_then(SessionTimestamp::parse)
            .and_then(SessionTimestamp::asked_at);
        let marked = marked_turns(&self.haystack_sessions);
        let sessions = chronological_sessions(
            &self.question_id,
            self.haystack_sessions,
            &self.haystack_dates,
            &self.haystack_session_ids,
        );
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
            evidence: Evidence::Sessions {
                reach: session_reach(&sessions).of_sessions(&self.answer_session_ids),
                ids: self.answer_session_ids,
                marked,
            },
            sessions: sessions.into(),
            asked_at,
        }
    }
}

/// The `has_answer` turns, numbered from one by their position in the file's
/// haystack: session `D<s>` is the s-th haystack session, before ingest
/// reorders the sessions by date.
fn marked_turns(sessions: &[Vec<LmeTurn>]) -> Vec<TurnRef> {
    let mut marked = Vec::new();
    for (session, turns) in (1u32..).zip(sessions) {
        for (turn, record) in (1u32..).zip(turns) {
            if record.has_answer() {
                marked.push(TurnRef::new(session, turn));
            }
        }
    }
    marked
}

/// The reach of every haystack session in ingest order, keyed by the
/// session's haystack id. A cited session is answerable once every one of
/// its turns is ingested: the release marks no turn in some cited sessions,
/// so the marked turns cannot place the answer on their own.
fn session_reach(sessions: &[Session]) -> TurnReach {
    let mut reach = TurnReach::new();
    for (session, ingested) in (1u32..).zip(sessions) {
        for (turn, record) in (1u32..).zip(&ingested.turns) {
            let haystack_id = record
                .source_context
                .as_ref()
                .and_then(|context| context.source.as_ref())
                .and_then(|source| source.part_of.as_deref())
                .unwrap_or_default();
            reach.push(haystack_id, TurnRef::new(session, turn), record);
        }
    }
    reach
}

/// The question one LongMemEval row spells.
#[cfg(test)]
pub fn instance_of(text: &str) -> EvalInstance {
    let row: LmeRow = serde_json::from_str(text).expect("parse");
    row.into_eval_instance()
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::domain::QuestionType;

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

    /// The cited sessions are placed by haystack id in ingest order (sessions
    /// sorted by date), through the last turn of each; the marked turns keep
    /// their file position.
    #[test]
    fn evidence_cites_sessions_through_their_last_ingested_turn() {
        use crate::bench::datasets::{Evidence, Reach, TurnRef};

        let row = |answer_ids: &str| {
            format!(
                r#"{{
                "question_id": "q", "question": "q", "answer": "a",
                "answer_session_ids": {answer_ids},
                "haystack_session_ids": ["late", "early"],
                "haystack_dates": ["2023/05/21", "2023/05/20"],
                "haystack_sessions": [
                    [{{"role": "user", "content": "x", "has_answer": true}}],
                    [{{"role": "user", "content": "y"}},
                     {{"role": "assistant", "content": "z", "has_answer": true}},
                     {{"role": "user", "content": "w", "has_answer": false}}]
                ]
            }}"#
            )
        };
        let early = instance_of(&row(r#"["early"]"#));
        assert_eq!(
            early.evidence,
            Evidence::Sessions {
                ids: vec!["early".to_owned()],
                marked: vec![TurnRef::new(1, 1), TurnRef::new(2, 2)],
                reach: Reach::Through(2),
            }
        );
        let both = instance_of(&row(r#"["late", "early"]"#));
        assert_eq!(both.evidence.reach(), Some(Reach::Through(3)));
        let missing = instance_of(&row(r#"["absent"]"#));
        assert_eq!(missing.evidence.reach(), Some(Reach::Dangling));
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

    /// All turns share their session's civil creation time at the recorded precision.
    #[test]
    fn turns_carry_the_session_date_as_created_at() {
        for (date, hour, minute, precision) in [
            ("2023/05/20 (Sat) 02:21", 2, 21, TimePrecision::Minute),
            ("2023/05/20 (Sat) 00:00", 0, 0, TimePrecision::Minute),
            ("2023/05/20 02:21", 2, 21, TimePrecision::Minute),
            ("2023/05/20", 0, 0, TimePrecision::Day),
            ("2023/05/20 (Sat)", 0, 0, TimePrecision::Day),
        ] {
            let input = sample_row().replace("2023/05/20 (Sat) 02:21", date);
            let inst = instance_of(&input);
            let expected = Some(CreatedAt {
                value: TimePoint::Civil(CivilDateTime {
                    year: 2023,
                    month: 5,
                    day: 20,
                    hour,
                    minute,
                    second: 0,
                    nanosecond: 0,
                }),
                precision,
                zone: None,
            });
            assert_eq!(parse_longmemeval_date(date), expected);
            for turn in &inst.sessions[0].turns {
                let context = turn.source_context.as_ref().expect("turn context");
                assert_eq!(context.created_at, expected);
                assert_eq!(context.creator.as_deref(), Some(turn.role.as_str()));
                assert_eq!(turn.session_id, 1);
            }
        }
    }

    #[test]
    fn an_in_range_day_rolls_into_the_next_month() {
        let expected = parse_longmemeval_date("2023/03/02 (Thu) 12:34").expect("valid date");
        assert_eq!(
            parse_longmemeval_date("2023/02/30 (Thu) 12:34"),
            Some(expected),
        );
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
        assert!(turns.iter().all(|turn| turn
            .source_context
            .as_ref()
            .unwrap()
            .created_at
            .is_none()));
        let missing_role = r#"{
            "question_id": "turn-defaults", "question": "q", "answer": "a",
            "haystack_sessions": [[{"content": "fact"}]]
        }"#;
        assert!(serde_json::from_str::<LmeRow>(missing_role).is_err());
    }

    #[test]
    fn a_question_is_asked_at_its_question_date() {
        let mut row: serde_json::Value = serde_json::from_str(sample_row()).expect("row");
        row["question_date"] = serde_json::json!("2023/05/30 (Tue) 23:40");
        let inst = instance_of(&row.to_string());
        assert_eq!(
            inst.asked_at,
            Some(AskedAt::from_unix_nanos(1_685_490_000_000_000_000))
        );
    }

    #[test]
    fn a_row_without_a_question_date_asks_at_no_instant() {
        assert_eq!(instance_of(sample_row()).asked_at, None);
    }
}
