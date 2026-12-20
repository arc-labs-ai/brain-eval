//! Which questions of a benchmark a run scores.

use std::fmt;
use std::str::FromStr;

/// Why a selection was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SelectionError {
    /// A conversation id is empty or surrounded by whitespace.
    #[error("requires a conversation id")]
    Conversation,
}

impl SelectionError {
    /// The setting the refusal is reported against.
    #[must_use]
    pub const fn setting(&self) -> &'static str {
        match self {
            Self::Conversation => "select.conversation",
        }
    }
}

/// A benchmark conversation id, as the dataset spells it.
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
        if id.is_empty() || id.trim() != id {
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

/// Which selected questions are scored relative to the ingested turns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Answerability {
    /// Every selected question.
    #[default]
    Any,
    /// Only questions whose evidence lies in the turns this run ingests.
    FromIngested,
}

/// The questions a run scores.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection {
    conversation: Option<ConversationId>,
    answerable: Answerability,
}

impl Selection {
    /// Questions of one conversation, or of all, filtered by answerability.
    #[must_use]
    pub fn new(conversation: Option<ConversationId>, answerable: Answerability) -> Self {
        Self {
            conversation,
            answerable,
        }
    }

    /// The one conversation selected, if any.
    #[must_use]
    pub fn conversation(&self) -> Option<&ConversationId> {
        self.conversation.as_ref()
    }

    /// Which questions are scored relative to the ingested turns.
    #[must_use]
    pub const fn answerable(&self) -> Answerability {
        self.answerable
    }
}
