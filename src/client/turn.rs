//! One conversation turn — the unit the harness encodes.
//!
//! This lives in [`crate::client`], the base layer, because the consumer is
//! the harness: one ENCODE per user turn. Every producer sits above it — the
//! dataset loaders under [`crate::bench::datasets`] and the black-box
//! scenarios under [`crate::blackbox`] — so the dependency runs downward and
//! `client` names no `bench` type.
//!
//! A turn carries the session number used by ENCODE. Dataset grouping and
//! question membership belong to [`crate::bench`].

use brain_db_sdk::wire::types::SourceContext;
use serde::{Deserialize, Serialize};

/// One turn — a single utterance with role + content.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnRecord {
    /// Conversation-local session number. Zero means the dataset supplies no session.
    #[serde(default, skip_serializing_if = "session_is_unset")]
    pub session_id: u64,
    /// `"user"` or `"assistant"`.
    pub role: String,
    /// The utterance text.
    pub content: String,
    /// Source creation time, actors, record identity, attachments, language,
    /// region and quoted-segment provenance. Segment spans address `content`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_context: Option<SourceContext>,
}

fn session_is_unset(session_id: &u64) -> bool {
    *session_id == 0
}

impl TurnRecord {
    /// When a dataset identifies individual turns, the source record ID is the turn ID.
    #[must_use]
    pub fn source_turn_id(&self) -> Option<&str> {
        self.source_context.as_ref()?.source.as_ref()?.id.as_deref()
    }

    /// Whether the harness issues an ENCODE for this turn.
    #[must_use]
    pub fn is_encode_eligible(&self) -> bool {
        self.role == "user" && !self.content.trim().is_empty()
    }
}
