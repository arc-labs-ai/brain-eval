//! `BrainEvalHarness` — the eval-side wrapper around
//! [`brain_db_sdk::BrainClient`].
//!
//! Each harness owns one SDK client and targets one conversation space.
//!
//! Two methods cover the eval surface:
//!
//! - [`BrainEvalHarness::ingest`] — one ENCODE per user turn. Returns the
//!   ids of the freshly written memories so callers can correlate
//!   downstream.
//! - [`BrainEvalHarness::recall`] — issue a RECALL and return a
//!   [`RecallOutcome`] carrying the server's *answer shape*: the memories
//!   the smart router decided to return, tagged `Single` (one memory),
//!   `Many` (a set), or `None` (abstention). A traced read exposes its
//!   retrieval lanes through the native response.

use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use brain_db_sdk::error::WaitSettledError;
use brain_db_sdk::wire::types::{
    permissions, ActAs, MemoryListDirWire, MemoryListRequest, MemoryListSortWire,
    MemoryListStateWire, SpaceStatusRequest, SpaceStatusResponse, WireUuid,
};
use brain_db_sdk::{derive_space_id, BrainClient, BrainError, CallOptions, EncodeBuilder};

use crate::client::auth::MintError;
use crate::client::CredentialError;

mod connect;
mod ingest;
mod recall;
mod stages;

pub use connect::CheckedService;
pub use ingest::{IngestOutcome, IngestPolicy, WriteObservation, WriteObserver};
pub use recall::{answer_kind, AnswerKind, Premise, RecallOutcome};
pub use stages::{
    MemoryStageCompletion, MemoryWriteLifecycle, MemoryWriteStage, ObservedLifecycleEvent,
    ENV_STAGE_SUBSCRIBE,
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
    /// The authenticated identity did not match the planned service identity.
    #[error("Brain service identity mismatch; provision a data token for the configured namespace and service space")]
    ServiceIdentityMismatch,
    /// The dashboard key names a different namespace from the native worker.
    #[error("dashboard namespace key does not match the native worker namespace")]
    ProductNamespaceMismatch,
    /// The principal cannot be used as the Eval data-plane service.
    #[error("provision a Brain service token with ACT_AS, ENCODE, and RECALL and without ADMIN")]
    ServicePermissions,
    /// The SDK connection or handshake failed.
    #[error("Brain service connection failed; check the endpoint and data token")]
    ServiceConnection(#[source] BrainError),
    /// The exact delegated namespace and grants could not be verified.
    #[error("Brain delegation probe failed; check ACT_AS for the configured namespace and ENCODE and RECALL grants")]
    DelegationProbe(#[source] BrainError),
    /// The required active schema is missing.
    #[error("Brain namespace has no active schema; provision one for the configured namespace before running Eval")]
    MissingSchema(#[source] BrainError),
    /// A read-only lookup could not establish the required schema.
    #[error("Brain schema prerequisite lookup failed; check delegated RECALL for the configured namespace")]
    RequiredSchema(#[source] BrainError),
    /// The startup deadline elapsed.
    #[error("Brain service preflight timed out")]
    PreflightTimeout(#[from] tokio::time::error::Elapsed),
    /// Reading or persisting a write checkpoint failed.
    #[error("write checkpoint failed: {0}")]
    WriteCheckpoint(#[from] std::io::Error),
    /// Exact-space ingestion requires durable acknowledgements.
    #[error("exact-space ingest requires ACK")]
    UnsupportedIngestWait,
    /// The effective space could not be provisioned.
    #[error("conversation space creation failed: {0}")]
    SpaceCreate(#[source] BrainError),
    /// A delegated conversation must have a selector.
    #[error("conversation selector must be nonempty")]
    EmptyConversationSelector,
}

/// Resolved observation settings for delegated ingestion.
#[derive(Clone, Copy)]
pub struct HarnessOptions {
    write_trace: bool,
    stage_subscribe: bool,
    ingest_policy: Option<IngestPolicy>,
}

impl HarnessOptions {
    /// Bind the validated write-trace and stage-subscription choices.
    #[must_use]
    pub const fn new(write_trace: bool, stage_subscribe: bool) -> Self {
        Self {
            write_trace,
            stage_subscribe,
            ingest_policy: None,
        }
    }

    /// Set the resolved per-space ingest policy.
    #[must_use]
    pub const fn with_ingest_policy(mut self, policy: IngestPolicy) -> Self {
        self.ingest_policy = Some(policy);
        self
    }

    fn from_legacy_environment(mut read: impl FnMut(&str) -> Option<String>) -> Self {
        let mut enabled = |name| {
            read(name).is_none_or(|value| {
                !matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off"
                )
            })
        };
        Self::new(
            enabled("BRAIN_EVAL_WRITE_TRACE"),
            enabled(ENV_STAGE_SUBSCRIBE),
        )
    }
}

enum HarnessIdentity {
    Direct(WireUuid),
    Delegated(ConversationIdentity, HarnessOptions),
}

struct ConversationIdentity {
    namespace: String,
    selector: String,
    space_id: WireUuid,
    contributor: String,
}

impl ConversationIdentity {
    fn new(namespace: &str, selector: String) -> Result<Self, HarnessError> {
        if selector.trim().is_empty() {
            return Err(HarnessError::EmptyConversationSelector);
        }
        let space_id = derive_space_id(namespace, &selector);
        Ok(Self {
            space_id,
            contributor: format!("eval:{}", uuid::Uuid::from_bytes(space_id)),
            namespace: namespace.to_owned(),
            selector,
        })
    }

    fn act_as(&self, grant: u32) -> ActAs {
        ActAs {
            namespace: self.namespace.clone(),
            space: self.selector.clone(),
            subject: String::new(),
            grant,
        }
    }
}

impl HarnessIdentity {
    fn ingest_options(&self, legacy: impl FnOnce() -> HarnessOptions) -> HarnessOptions {
        match self {
            Self::Direct(_) => legacy(),
            Self::Delegated(_, options) => *options,
        }
    }

    fn space_id(&self) -> WireUuid {
        match self {
            Self::Direct(space_id) => *space_id,
            Self::Delegated(identity, _) => identity.space_id,
        }
    }

    fn act_as(&self, grant: u32) -> Option<ActAs> {
        match self {
            Self::Direct(_) => None,
            Self::Delegated(identity, _) => Some(identity.act_as(grant)),
        }
    }

    fn delegate_encode(&self, builder: EncodeBuilder) -> EncodeBuilder {
        match self {
            Self::Direct(_) => builder,
            Self::Delegated(identity, _) => builder.act_as(
                &identity.namespace,
                &identity.selector,
                &identity.contributor,
            ),
        }
    }
}

/// One driver bound to one space.
pub struct BrainEvalHarness {
    client: BrainClient,
    identity: HarnessIdentity,
}

impl BrainEvalHarness {
    /// The space id this harness was bound to.
    #[must_use]
    pub fn space_id(&self) -> WireUuid {
        self.identity.space_id()
    }

    /// Delegation for a request that requires the given permission bits.
    #[must_use]
    pub fn act_as(&self, grant: u32) -> Option<ActAs> {
        self.identity.act_as(grant)
    }

    /// Whether Brain has created this harness's space.
    pub async fn space_exists(&self) -> Result<bool, BrainError> {
        let request = SpaceStatusRequest {
            act_as: self.act_as(permissions::RECALL),
        };
        match self
            .client
            .space_status(&request, &CallOptions::default())
            .await
        {
            Ok(_) => Ok(true),
            Err(error) if error.is_space_not_found() => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// How many current memories the space holds, of every kind.
    pub async fn current_memories(&self) -> Result<u64, BrainError> {
        const PAGE: u32 = 500;
        let mut cursor = Vec::new();
        let mut held = 0u64;
        loop {
            let request = MemoryListRequest {
                sort: MemoryListSortWire::Created,
                dir: MemoryListDirWire::Asc,
                limit: PAGE,
                cursor,
                kinds: Vec::new(),
                q: None,
                state: MemoryListStateWire::Current,
                pipeline: None,
                speaker: None,
                entity: None,
                session: None,
                ids: Vec::new(),
                ingested_from: None,
                ingested_to: None,
                act_as: self.act_as(permissions::RECALL),
            };
            let page = self
                .client
                .memory_list(&request, &CallOptions::default())
                .await?
                .value;
            held = held.saturating_add(u64::try_from(page.items.len()).unwrap_or(u64::MAX));
            if page.next_cursor.is_empty() {
                return Ok(held);
            }
            cursor = page.next_cursor;
        }
    }

    /// Wait until Brain can search accepted writes through the target LSN.
    /// With no target, use the space's accepted watermark from the first snapshot.
    pub async fn wait_settled(
        &self,
        target: Option<u64>,
        timeout: Duration,
    ) -> Result<(), WaitSettledError> {
        let request = SpaceStatusRequest {
            act_as: self.act_as(permissions::RECALL),
        };
        self.client
            .wait_settled(&request, &CallOptions::default(), timeout, target)
            .await
            .map(|_| ())
    }

    /// Return the space snapshot once every write through the target is
    /// settled. A write whose derivation failed terminally is settled with its
    /// failure, so the snapshot's `failed_writes`, `first_failure` and
    /// `latest_failure` report it; whether a failure stops the run is the
    /// caller's decision.
    pub async fn wait_for_question_context(
        &self,
        target: Option<u64>,
        timeout: Duration,
    ) -> Result<SpaceStatusResponse, WaitSettledError> {
        let request = SpaceStatusRequest {
            act_as: self.act_as(permissions::RECALL),
        };
        self.client
            .wait_settled(&request, &CallOptions::default(), timeout, target)
            .await
            .map(|answer| answer.value)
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
