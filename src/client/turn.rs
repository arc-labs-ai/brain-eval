//! One conversation turn — the unit the harness encodes.
//!
//! This lives in [`crate::client`], the base layer, because the consumer is
//! the harness: one ENCODE per user turn. Every producer sits above it — the
//! dataset loaders under [`crate::bench::datasets`] and the black-box
//! scenarios under [`crate::blackbox`] — so the dependency runs downward and
//! `client` names no `bench` type.
//!
//! A turn is wire-shaped, not dataset-shaped: how turns are grouped into
//! sessions, which questions they answer and which benchmark they belong to
//! are all [`crate::bench`] concerns and are not represented here.

use serde::{Deserialize, Serialize};

/// One turn — a single utterance with role + content.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnRecord {
    /// `"user"` or `"assistant"`.
    pub role: String,
    /// The utterance text.
    pub content: String,
    /// The real-world event time of this turn, in unix nanoseconds, when
    /// the dataset carries an absolute timestamp (e.g. LoCoMo's per-session
    /// / per-turn date). Passed to the server as structured `occurred_at` so
    /// the temporal extractor anchors relative dates ("yesterday") to the
    /// message date rather than the ingest time. `None` when the dataset
    /// provides no absolute date.
    #[serde(default)]
    pub occurred_at_unix_nanos: Option<u64>,
}

impl TurnRecord {
    /// Whether the harness issues an ENCODE for this turn.
    #[must_use]
    pub fn is_encode_eligible(&self) -> bool {
        self.role == "user" && !self.content.trim().is_empty()
    }
}
