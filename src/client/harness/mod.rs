//! `BrainEvalHarness` — the eval-side wrapper around
//! [`brain_db_sdk::BrainClient`].
//!
//! Each harness instance owns one client bound to a fresh space id.
//! Per-test isolation is achieved by spawning a new harness per scope —
//! every space maps to its own shard slice, so space A's memories are
//! never visible to space B (Brain's natural routing rule).
//!
//! Two methods cover the eval surface:
//!
//! - [`BrainEvalHarness::ingest`] — one ENCODE per user turn. Returns the
//!   ids of the freshly written memories so callers can correlate
//!   downstream.
//! - [`BrainEvalHarness::recall`] — issue a RECALL and return a
//!   [`RecallOutcome`] carrying the server's *answer shape*: the memories
//!   the smart router decided to return, tagged `Single` (one memory),
//!   `Many` (a set), or `None` (honest abstention). There is no read mode
//!   and no separate retrieval lane exposed on the wire — the server runs
//!   one unified real-memory path and the router shapes the result.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use brain_db_sdk::wire::types::WireUuid;
use brain_db_sdk::{BrainClient, BrainError};

use crate::client::auth::MintError;
use crate::client::CredentialError;

mod connect;
mod ingest;
mod recall;
mod stages;

pub use ingest::IngestOutcome;
pub use recall::{answer_kind, AnswerKind, RecallOutcome};
pub use stages::{
    MemoryStageCompletion, MemoryWriteLifecycle, MemoryWriteStage, ENV_STAGE_SUBSCRIBE,
};

/// Errors surfaced by the harness.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum HarnessError {
    /// The underlying SDK client returned an error.
    #[error("brain-db-sdk error: {0}")]
    Sdk(#[from] BrainError),
    /// Minting a data-plane key failed.
    #[error("key mint failed: {0}")]
    Mint(#[from] MintError),
    /// Configuring or registering a namespace LLM credential failed.
    #[error("namespace credential setup failed: {0}")]
    Credential(#[from] CredentialError),
}

/// One driver bound to one space.
///
/// Not `Clone`: the SDK client owns a live connection. A harness drives
/// one conversation's ingest plus its N per-question recalls through
/// `&self`, so cloning was never needed.
pub struct BrainEvalHarness {
    client: BrainClient,
    space_id: WireUuid,
}

impl BrainEvalHarness {
    /// The space id this harness was bound to.
    #[must_use]
    pub fn space_id(&self) -> WireUuid {
        self.space_id
    }

    /// Borrow the underlying SDK client (escape hatch for tests touching
    /// ops we haven't surfaced here yet, e.g. SUBSCRIBE).
    #[must_use]
    pub fn client(&self) -> &BrainClient {
        &self.client
    }

    /// The build identifier supplied by the server during the live handshake.
    #[must_use]
    pub fn server_id(&self) -> &str {
        &self.client.connection().server_id
    }

    /// Close the underlying client.
    pub async fn close(self) -> Result<(), HarnessError> {
        self.client.close().await?;
        Ok(())
    }
}

fn wall_clock_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos())
}

fn elapsed_ms(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}
