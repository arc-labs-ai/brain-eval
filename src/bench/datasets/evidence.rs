//! What grounds a question's answer, as the dataset records it, and how far
//! into its conversation's ingest order that grounding reaches.
//!
//! A turn cap ingests the first N encode-eligible turns of a conversation in
//! ingest order. A question is answerable under the cap when every turn its
//! evidence names is among them, which [`Reach`] states as one count.

use std::collections::HashMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::client::turn::TurnRecord;

/// A conversation turn as the dataset numbers it: `D<session>:<turn>`, both
/// counted from one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TurnRef {
    session: u32,
    turn: u32,
}

impl TurnRef {
    /// The turn at `turn` within session `session`.
    #[must_use]
    pub const fn new(session: u32, turn: u32) -> Self {
        Self { session, turn }
    }

    /// The session number.
    #[must_use]
    pub const fn session(self) -> u32 {
        self.session
    }

    /// The turn's position within its session.
    #[must_use]
    pub const fn turn(self) -> u32 {
        self.turn
    }

    /// The one reference `text` spells, if it spells exactly one.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match parse_turn_refs(&[text.to_owned()]).as_slice() {
            [single] => Some(*single),
            _ => None,
        }
    }
}

impl fmt::Display for TurnRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "D{}:{}", self.session, self.turn)
    }
}

/// Parse the turn references out of one question's `evidence` array.
///
/// The released LoCoMo file does not spell every reference the documented
/// way: a single array element can carry several references joined by a
/// semicolon, a comma or a space; a session number can be written `D:11:26`;
/// and a turn number can be zero-padded (`D30:05`). Each of those is one
/// reference to one turn. An element that names no turn contributes nothing.
///
/// References are returned in the order they appear, deduplicated.
#[must_use]
pub fn parse_turn_refs(evidence: &[String]) -> Vec<TurnRef> {
    let mut parsed = Vec::new();
    for element in evidence {
        for piece in element.split(|character: char| {
            character == ';' || character == ',' || character.is_ascii_whitespace()
        }) {
            let Some(rest) = piece.strip_prefix('D') else {
                continue;
            };
            let rest = rest.strip_prefix(':').unwrap_or(rest);
            let Some((session, turn)) = rest.split_once(':') else {
                continue;
            };
            let (Ok(session), Ok(turn)) = (session.parse::<u32>(), turn.parse::<u32>()) else {
                continue;
            };
            let id = TurnRef { session, turn };
            if !parsed.contains(&id) {
                parsed.push(id);
            }
        }
    }
    parsed
}

/// How far into its conversation's ingest order a question's evidence lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reach {
    /// Ingesting this many encode-eligible turns, in ingest order, ingests
    /// every turn the evidence names that is ingested at all.
    Through(usize),
    /// The question names no evidence.
    Uncited,
    /// The evidence names a turn or session the conversation does not hold.
    Dangling,
}

/// What the dataset records about where a question's answer lies.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Evidence {
    /// The dataset records no evidence.
    Unknown,
    /// The turns the answer is grounded in, in citation order.
    Turns {
        /// The cited turns.
        refs: Vec<TurnRef>,
        /// How far the cited turns reach.
        reach: Reach,
    },
    /// The sessions the answer is grounded in, with the turns inside them the
    /// dataset marks as holding the answer.
    Sessions {
        /// The cited sessions, as the dataset names them.
        ids: Vec<String>,
        /// The marked turns; the dataset does not mark a turn in every cited
        /// session.
        marked: Vec<TurnRef>,
        /// How far the whole of every cited session reaches.
        reach: Reach,
    },
}

impl Evidence {
    /// How far the evidence reaches; `None` when the dataset records none.
    #[must_use]
    pub const fn reach(&self) -> Option<Reach> {
        match self {
            Self::Unknown => None,
            Self::Turns { reach, .. } | Self::Sessions { reach, .. } => Some(*reach),
        }
    }

    /// The turns the evidence names: cited turns, or the marked turns of the
    /// cited sessions.
    #[must_use]
    pub fn turn_refs(&self) -> &[TurnRef] {
        match self {
            Self::Unknown => &[],
            Self::Turns { refs, .. } => refs,
            Self::Sessions { marked, .. } => marked,
        }
    }
}

/// The kind of evidence a benchmark's questions carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvidenceKind {
    /// No question carries evidence; answerability cannot be judged.
    Unknown,
    /// Questions cite turns.
    Turns,
    /// Questions cite sessions.
    Sessions,
}

/// One conversation's turns in ingest order, with the number of
/// encode-eligible turns ingested up to and including each one.
#[derive(Debug, Default)]
pub struct TurnReach {
    turns: HashMap<TurnRef, usize>,
    sessions: HashMap<String, usize>,
    eligible: usize,
}

impl TurnReach {
    /// An empty conversation.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record the next turn in ingest order, as `turn` of session `session`.
    pub fn push(&mut self, session: &str, turn: TurnRef, record: &TurnRecord) {
        if record.is_encode_eligible() {
            self.eligible += 1;
        }
        self.turns.insert(turn, self.eligible);
        self.sessions.insert(session.to_owned(), self.eligible);
    }

    /// How far the cited turns reach.
    #[must_use]
    pub fn of_turns(&self, refs: &[TurnRef]) -> Reach {
        Self::furthest(refs.iter().map(|turn| self.turns.get(turn).copied()))
    }

    /// How far the whole of every cited session reaches.
    #[must_use]
    pub fn of_sessions(&self, ids: &[String]) -> Reach {
        Self::furthest(ids.iter().map(|id| self.sessions.get(id).copied()))
    }

    fn furthest(reaches: impl Iterator<Item = Option<usize>>) -> Reach {
        let mut furthest = None;
        for reach in reaches {
            let Some(reach) = reach else {
                return Reach::Dangling;
            };
            furthest = furthest.max(Some(reach));
        }
        furthest.map_or(Reach::Uncited, Reach::Through)
    }
}

#[cfg(test)]
mod tests;
