//! Which questions of a benchmark a run scores.

use std::fmt;
use std::num::NonZeroUsize;
use std::str::FromStr;

use super::count::canonical_count;
use super::QuestionType;

/// Why a selection was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SelectionError {
    /// A conversation id is empty or contains whitespace.
    #[error("requires a conversation id without whitespace")]
    Conversation,
    /// The question id list is empty, holds an empty id or repeats one.
    #[error("requires distinct, nonempty question ids")]
    Ids,
    /// The type list is empty or names an unknown question type.
    #[error("requires question types such as single_hop, multi_hop or temporal")]
    Types,
    /// A limit is neither `all` nor a positive count.
    #[error(
        "requires all or a positive number of questions, written without sign or leading zero"
    )]
    Limit,
}

impl SelectionError {
    /// The setting the refusal is reported against.
    #[must_use]
    pub const fn setting(&self) -> &'static str {
        match self {
            Self::Conversation => "select.conversation",
            Self::Ids => "select.ids",
            Self::Types => "select.types",
            Self::Limit => "select.limit",
        }
    }
}

/// A benchmark conversation id, as the dataset spells it: nonempty and
/// without whitespace.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ConversationId(String);

impl ConversationId {
    /// The id.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl FromStr for ConversationId {
    type Err = SelectionError;

    fn from_str(id: &str) -> Result<Self, Self::Err> {
        if id.is_empty() || id.chars().any(char::is_whitespace) {
            return Err(SelectionError::Conversation);
        }
        Ok(Self(id.to_owned()))
    }
}

impl fmt::Display for ConversationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Distinct question ids, in the order given; a selection with ids scores
/// only those and refuses an id the dataset lacks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdSet(Vec<String>);

impl IdSet {
    /// A nonempty list of distinct, nonempty ids.
    ///
    /// # Errors
    /// Refuses an empty list, an empty id and a repeated id.
    pub fn new(ids: Vec<String>) -> Result<Self, SelectionError> {
        let repeated = ids
            .iter()
            .enumerate()
            .any(|(at, id)| ids[..at].contains(id));
        if ids.is_empty() || repeated || ids.iter().any(String::is_empty) {
            return Err(SelectionError::Ids);
        }
        Ok(Self(ids))
    }

    /// The ids in the order given.
    #[must_use]
    pub fn ids(&self) -> &[String] {
        &self.0
    }
}

/// Distinct question types; a selection with types scores only those.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeSet(Vec<QuestionType>);

impl TypeSet {
    /// A nonempty set of types, deduplicated in the order given.
    ///
    /// # Errors
    /// Refuses an empty set.
    pub fn new(types: impl IntoIterator<Item = QuestionType>) -> Result<Self, SelectionError> {
        let mut distinct = Vec::new();
        for kind in types {
            if !distinct.contains(&kind) {
                distinct.push(kind);
            }
        }
        if distinct.is_empty() {
            return Err(SelectionError::Types);
        }
        Ok(Self(distinct))
    }

    /// Whether a question of this type is selected.
    #[must_use]
    pub fn contains(&self, kind: QuestionType) -> bool {
        self.0.contains(&kind)
    }

    /// The types in the order given.
    #[must_use]
    pub fn types(&self) -> &[QuestionType] {
        &self.0
    }
}

impl FromStr for TypeSet {
    type Err = SelectionError;

    /// Accepts comma-separated type tags such as `single_hop,temporal`.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let types = text
            .split(',')
            .map(|tag| {
                serde::Deserialize::deserialize(serde::de::value::StrDeserializer::<
                    serde::de::value::Error,
                >::new(tag.trim()))
                .map_err(|_| SelectionError::Types)
            })
            .collect::<Result<Vec<QuestionType>, _>>()?;
        Self::new(types)
    }
}

/// How many matching questions are scored after the offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Limit {
    /// At most this many.
    N(NonZeroUsize),
    /// Every matching question.
    All,
}

impl FromStr for Limit {
    type Err = SelectionError;

    /// Accepts `all` or a positive count in canonical decimal (no sign, no
    /// leading zero).
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        if text == "all" {
            return Ok(Self::All);
        }
        canonical_count(text)
            .map(Self::N)
            .ok_or(SelectionError::Limit)
    }
}

impl fmt::Display for Limit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::N(count) => write!(f, "{count}"),
            Self::All => f.write_str("all"),
        }
    }
}

/// The slice of matching questions, in dataset order, that is scored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    offset: usize,
    limit: Limit,
}

impl Window {
    /// Skip `offset` matching questions, then take up to `limit`.
    #[must_use]
    pub const fn new(offset: usize, limit: Limit) -> Self {
        Self { offset, limit }
    }

    /// Matching questions skipped before the first scored one.
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// How many are scored after the offset.
    #[must_use]
    pub const fn limit(&self) -> Limit {
        self.limit
    }
}

/// Which selected questions are scored relative to the ingested turns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Answerability {
    /// Every selected question.
    #[default]
    Any,
    /// Only questions whose evidence lies in the turns this run ingests. A
    /// question that cites no evidence, or a turn its conversation lacks, is
    /// answerable only when the whole conversation is ingested.
    FromIngested,
}

/// The questions a run scores: filters first, then answerability against the
/// ingested turns, then the window over what is left, so a limit counts
/// questions that can be scored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection {
    conversation: Option<ConversationId>,
    ids: Option<IdSet>,
    types: Option<TypeSet>,
    window: Window,
    answerable: Answerability,
}

impl Selection {
    /// A selection; each absent filter admits every question.
    #[must_use]
    pub fn new(
        conversation: Option<ConversationId>,
        ids: Option<IdSet>,
        types: Option<TypeSet>,
        window: Window,
        answerable: Answerability,
    ) -> Self {
        Self {
            conversation,
            ids,
            types,
            window,
            answerable,
        }
    }

    /// The one conversation selected, if any.
    #[must_use]
    pub fn conversation(&self) -> Option<&ConversationId> {
        self.conversation.as_ref()
    }

    /// The question ids selected, if restricted.
    #[must_use]
    pub fn ids(&self) -> Option<&IdSet> {
        self.ids.as_ref()
    }

    /// The question types selected, if restricted.
    #[must_use]
    pub fn types(&self) -> Option<&TypeSet> {
        self.types.as_ref()
    }

    /// The window over the matching questions.
    #[must_use]
    pub const fn window(&self) -> Window {
        self.window
    }

    /// Which questions are scored relative to the ingested turns.
    #[must_use]
    pub const fn answerable(&self) -> Answerability {
        self.answerable
    }
}

#[cfg(test)]
mod tests;
