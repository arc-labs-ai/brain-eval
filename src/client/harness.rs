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

use std::net::SocketAddr;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use brain_db_sdk::transport::BrainStream;
use brain_db_sdk::wire::types::{
    AnswerKindWire, EncodeTraceStageStatus, EventType, MemoryResult, RecallScopeWire, StageKind,
    StageOutcome, SubscribeRequest, SubscriptionEvent, SubscriptionFilter, WaitMode, WireMemoryId,
    WireUuid,
};
use brain_db_sdk::{Auth, BrainClient, BrainError, ClientConfig, EncodeBuilder, RecallBuilder};
use sha2::{Digest, Sha256};
use tracing::info;

use crate::bench::core::instance::TurnRecord;
use crate::client::auth::{KeyMinter, MintError};

/// Generous per-request deadline. The eval write path triggers full
/// server-side extraction (pattern + LLM) on a CPU-only dev box, where a
/// single ENCODE can far exceed the SDK's 30s default. A short deadline fails
/// the whole session on one slow turn (the dreaded INGEST-FAIL); this gives
/// ingest headroom so latency, not a timeout, is what we measure.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);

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
    /// Open a fresh connection with a fresh space id, minting its data-plane
    /// key against an external server's admin plane (resolved from the
    /// environment — see [`KeyMinter::from_external_env`]). Drives the
    /// HELLO → WELCOME → AUTH → AUTH_OK handshake before returning.
    pub async fn connect(addr: SocketAddr) -> Result<Self, HarnessError> {
        let space_id = brain_db_sdk::new_id();
        Self::connect_with_space(addr, space_id).await
    }

    /// [`connect_with_space`](Self::connect_with_space), but minting the key
    /// into `namespace` instead of the environment's default.
    ///
    /// For scenarios that operate on a namespace they mint themselves —
    /// SCHEMA_UPLOAD is additive and persistent, so each run needs a fresh
    /// one. Brain authorizes a namespace-scoped write against the namespace
    /// the *key* is bound to, so connecting with the default `eval` key and
    /// then writing to `e2_<hex>` is a `PermissionDenied`, not a valid
    /// setup. The space id is taken as an argument because the namespace
    /// name is usually derived from it.
    pub async fn connect_in_namespace(
        addr: SocketAddr,
        space_id: WireUuid,
        namespace: impl Into<String>,
    ) -> Result<Self, HarnessError> {
        let minter = KeyMinter::from_external_env(addr).with_namespace(namespace);
        Self::connect_minted(&minter, addr, space_id).await
    }

    /// Connect with an explicit space id against an external server, minting
    /// its key from the environment. For a server the eval owns, prefer
    /// [`connect_minted`](Self::connect_minted) with the handle's
    /// [`KeyMinter`].
    pub async fn connect_with_space(
        addr: SocketAddr,
        space_id: WireUuid,
    ) -> Result<Self, HarnessError> {
        let minter = KeyMinter::from_external_env(addr);
        Self::connect_minted(&minter, addr, space_id).await
    }

    /// Mint a data-plane key for `space_id` through `minter`, then connect
    /// with it. The space id is what the key is minted *for* — it rides the
    /// token, not the client config (Brain assigns identity from auth).
    pub async fn connect_minted(
        minter: &KeyMinter,
        addr: SocketAddr,
        space_id: WireUuid,
    ) -> Result<Self, HarnessError> {
        let token = minter.mint(space_id).await?;
        Self::connect_with_token(addr, space_id, token).await
    }

    /// Connect with an already-minted token. The credential is the
    /// connection's whole identity; `space_id` is retained only so callers
    /// can correlate the harness with the space its key was minted for.
    pub async fn connect_with_token(
        addr: SocketAddr,
        space_id: WireUuid,
        token: String,
    ) -> Result<Self, HarnessError> {
        let mut config = ClientConfig::new(Auth::Token(token.into_bytes()));
        config.request_timeout = Some(REQUEST_TIMEOUT);
        let client = BrainClient::connect_with(addr, config).await?;
        Ok(Self { client, space_id })
    }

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

    /// Ingest a session's turns. Each user turn becomes one ENCODE;
    /// assistant turns are dropped because the dataset's ground truth
    /// was authored against user utterances. The returned
    /// [`IngestOutcome`] carries per-turn outcomes plus wall-clock
    /// latency for the entire ingest.
    ///
    /// Deduplication is not a client knob: Brain's write router decides
    /// whether a write merges into an existing near-duplicate. We still
    /// count the server's `was_deduplicated` verdict for write-quality
    /// reporting.
    pub async fn ingest(&self, turns: &[TurnRecord]) -> Result<IngestOutcome, HarnessError> {
        self.ingest_with_wait(turns, WaitMode::Derived).await
    }

    /// Ingest a session with an explicit ENCODE completion policy.
    pub async fn ingest_with_wait(
        &self,
        turns: &[TurnRecord],
        wait: WaitMode,
    ) -> Result<IngestOutcome, HarnessError> {
        let start = Instant::now();
        let mut stored_ids: Vec<WireMemoryId> = Vec::new();
        let mut stored_texts: Vec<String> = Vec::new();
        let mut memory_lifecycles = Vec::new();
        let mut attempted = 0u64;
        let mut deduplicated = 0u64;
        let mut completion_incomplete = false;
        let mut subscription = if stage_subscription_enabled() {
            let request = SubscribeRequest {
                filter: SubscriptionFilter {
                    session_filter: None,
                    kinds: None,
                    similar_to: None,
                    spaces: Some(vec![self.space_id]),
                    memory_ids: None,
                },
                include_history: false,
                from_lsn: None,
                max_inflight: 1024,
                act_as: None,
            };
            match self.client.subscribe(&request).await {
                Ok(subscription) => Some(subscription),
                Err(error) => {
                    completion_incomplete = true;
                    tracing::warn!(%error, "stage completion subscription unavailable");
                    None
                }
            }
        } else {
            completion_incomplete = true;
            None
        };
        let progress_start = Instant::now();
        let total = turns
            .iter()
            .filter(|turn| turn.role == "user" && !turn.content.trim().is_empty())
            .count() as u64;

        for turn in turns {
            if turn.role != "user" {
                continue;
            }
            if turn.content.trim().is_empty() {
                continue;
            }
            attempted += 1;
            let issued_at_unix_nanos = wall_clock_nanos();
            let mut b = EncodeBuilder::new(turn.content.as_str());
            if let Some(ts) = turn.occurred_at_unix_nanos {
                b = b.occurred_at(ts);
            }
            let request = b.wait(wait).build();
            if attempted == 1 || attempted.is_multiple_of(PROGRESS_EVERY) {
                log_ingest_progress(
                    attempted,
                    attempted - 1,
                    pending_in_flight(&memory_lifecycles),
                    total,
                    progress_start,
                    wait,
                );
            }
            let resp = self.client.encode(&request).await?;
            let returned_at_unix_nanos = wall_clock_nanos();
            memory_lifecycles.push(MemoryWriteLifecycle::from_response(
                resp.memory_id,
                resp.lsn,
                &turn.content,
                issued_at_unix_nanos,
                returned_at_unix_nanos,
                resp.pending_stages.clone(),
                resp.trace.as_ref().filter(|_| write_trace_enabled()),
            ));
            drain_stage_events(
                &mut subscription,
                &mut memory_lifecycles,
                &mut completion_incomplete,
            )
            .await;
            if resp.was_deduplicated {
                deduplicated += 1;
            } else {
                stored_ids.push(resp.memory_id);
                stored_texts.push(turn.content.clone());
            }
            if attempted.is_multiple_of(PROGRESS_EVERY) {
                log_ingest_progress(
                    attempted,
                    attempted,
                    pending_in_flight(&memory_lifecycles),
                    total,
                    progress_start,
                    wait,
                );
            }
        }
        if attempted > 0 && !attempted.is_multiple_of(PROGRESS_EVERY) {
            log_ingest_progress(
                attempted,
                attempted,
                pending_in_flight(&memory_lifecycles),
                total,
                progress_start,
                wait,
            );
        }

        drain_stage_events_until_settled(
            &mut subscription,
            &mut memory_lifecycles,
            &mut completion_incomplete,
        )
        .await;
        if let Some(subscription) = subscription {
            if subscription.unsubscribe().await.is_err() {
                completion_incomplete = true;
            }
        }
        let in_flight = memory_lifecycles
            .iter()
            .filter(|lifecycle| lifecycle.has_unobserved_pending_stage())
            .count() as u64;
        log_ingest_progress(attempted, attempted, in_flight, total, progress_start, wait);

        let latency_ms = elapsed_ms(start);
        Ok(IngestOutcome {
            stored_ids,
            stored_texts,
            attempted,
            deduplicated,
            latency_ms,
            memory_lifecycles,
            completion_incomplete,
        })
    }

    /// Run a RECALL and return the server's answer shape.
    ///
    /// There is no read mode: the server always runs the unified
    /// real-memory path behind a smart router that decides whether to
    /// return one memory (`Single`), a set (`Many`), or nothing at all
    /// (`None`, an honest abstention). `max_results` is a safety cap on
    /// the returned set size — not a ranking knob; the answer's shape
    /// comes from the stored data, never from this count.
    pub async fn recall(&self, cue: &str, max_results: u32) -> Result<RecallOutcome, HarnessError> {
        self.recall_scoped(cue, max_results, RecallScopeWire::Space)
            .await
    }

    /// Run a RECALL at an explicit [`RecallScopeWire`]. `Space` (the default via
    /// [`Self::recall`]) searches this harness's own space; `Namespace` fans
    /// out across every space in the caller's namespace (never crossing
    /// namespaces). The namespace-wide eval scenario uses this to compare the
    /// two read scopes over one persona split across spaces.
    pub async fn recall_scoped(
        &self,
        cue: &str,
        max_results: u32,
        scope: RecallScopeWire,
    ) -> Result<RecallOutcome, HarnessError> {
        let start = Instant::now();
        let request = RecallBuilder::new(cue)
            .max_results(max_results)
            .include_text(true)
            .scope(scope)
            .build();
        let answer = self.client.recall(&request).await?;
        let latency_ms = elapsed_ms(start);
        Ok(RecallOutcome {
            answer_kind: answer.answer_kind,
            memories: answer.memories,
            latency_ms,
        })
    }

    /// Close the underlying client.
    pub async fn close(self) -> Result<(), HarnessError> {
        self.client.close().await?;
        Ok(())
    }
}

/// Outcome of one [`BrainEvalHarness::ingest`] call.
#[derive(Debug, Clone)]
pub struct IngestOutcome {
    /// Ids of fresh memories the substrate accepted.
    pub stored_ids: Vec<WireMemoryId>,
    /// Source turn text for each id in `stored_ids`, same order and length —
    /// lets a caller re-fetch a stored memory's extracted graph by recalling
    /// its own text and matching the id.
    pub stored_texts: Vec<String>,
    /// Number of ENCODE attempts (user turns processed).
    pub attempted: u64,
    /// Number of attempts the server merged into a near-duplicate.
    pub deduplicated: u64,
    /// Wall-clock time for the whole ingest, in milliseconds.
    pub latency_ms: u64,
    /// Client-observed lifecycle and server-reported stage timeline per encode.
    pub memory_lifecycles: Vec<MemoryWriteLifecycle>,
    /// Whether completion observation was unavailable or ended before all
    /// pending stages could be reconciled.
    pub completion_incomplete: bool,
}

/// Client-visible lifecycle for one encode, including the server's ordered stage timeline.
#[derive(Debug, Clone)]
pub struct MemoryWriteLifecycle {
    /// Memory id returned by ENCODE, including a deduplication hit's existing id.
    pub memory_id: WireMemoryId,
    /// Log sequence number used to correlate asynchronous stage events.
    pub lsn: u64,
    /// Stable SHA-256 of the submitted text, not the text itself.
    pub text_sha256: String,
    /// Client wall-clock issue timestamp, Unix nanoseconds.
    pub issued_at_unix_nanos: u128,
    /// Client wall-clock response timestamp, Unix nanoseconds.
    pub returned_at_unix_nanos: u128,
    /// Background stages still outstanding when ENCODE acknowledged.
    pub pending_stages: Vec<StageKind>,
    /// End-to-end server trace latency, when the response carried a trace.
    pub total_latency_us: Option<u64>,
    /// Ordered trace stages; absent in ack mode or when capture is disabled.
    pub stages: Vec<MemoryWriteStage>,
    /// Stage completions observed on SUBSCRIBE after acknowledgement.
    pub observed_completions: Vec<MemoryStageCompletion>,
}

/// A background stage completion observed on the subscription stream.
#[derive(Debug, Clone)]
pub struct MemoryStageCompletion {
    /// Stage reported by the server.
    pub stage_kind: StageKind,
    /// Server outcome label.
    pub outcome: StageOutcome,
    /// Client wall-clock arrival timestamp, Unix nanoseconds.
    pub observed_at_unix_nanos: u128,
}

/// One ordered stage from an encode trace.
#[derive(Debug, Clone)]
pub struct MemoryWriteStage {
    /// Server stage name.
    pub name: String,
    /// Stable status label for operators and report consumers, including
    /// `unknown` when the server sends a newer status value.
    pub status: String,
    /// Server-reported stage duration.
    pub latency_us: u64,
}

impl MemoryWriteLifecycle {
    fn from_response(
        memory_id: WireMemoryId,
        lsn: u64,
        text: &str,
        issued_at_unix_nanos: u128,
        returned_at_unix_nanos: u128,
        pending_stages: Vec<StageKind>,
        trace: Option<&brain_db_sdk::wire::types::EncodeTrace>,
    ) -> Self {
        let (total_latency_us, stages) = trace.map_or((None, Vec::new()), |trace| {
            (
                Some(trace.total_latency_us),
                trace
                    .stages
                    .iter()
                    .map(|stage| MemoryWriteStage {
                        name: stage.name.clone(),
                        status: match stage.status {
                            EncodeTraceStageStatus::Ok => "ok",
                            EncodeTraceStageStatus::Skipped => "skipped",
                            EncodeTraceStageStatus::Failed => "failed",
                            EncodeTraceStageStatus::Timeout => "timeout",
                            EncodeTraceStageStatus::Unknown => "unknown",
                        }
                        .to_owned(),
                        latency_us: stage.latency_us,
                    })
                    .collect(),
            )
        });
        Self {
            memory_id,
            lsn,
            text_sha256: stable_text_hash(text),
            issued_at_unix_nanos,
            returned_at_unix_nanos,
            pending_stages,
            total_latency_us,
            stages,
            observed_completions: Vec::new(),
        }
    }

    pub(crate) fn has_unobserved_pending_stage(&self) -> bool {
        self.unobserved_pending_stage_count() > 0
    }

    pub(crate) fn unobserved_pending_stage_count(&self) -> usize {
        self.pending_stages
            .iter()
            .filter(|stage| {
                !self
                    .observed_completions
                    .iter()
                    .any(|completion| completion.stage_kind == **stage)
            })
            .count()
    }
}

const PROGRESS_EVERY: u64 = 10;

fn write_trace_enabled() -> bool {
    match std::env::var("BRAIN_EVAL_WRITE_TRACE") {
        Ok(value) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        Err(_) => true,
    }
}

fn stage_subscription_enabled() -> bool {
    match std::env::var(crate::bench::config::ENV_STAGE_SUBSCRIBE) {
        Ok(value) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        Err(_) => true,
    }
}

fn pending_in_flight(lifecycles: &[MemoryWriteLifecycle]) -> u64 {
    lifecycles
        .iter()
        .filter(|lifecycle| lifecycle.has_unobserved_pending_stage())
        .count() as u64
}

async fn drain_stage_events(
    subscription: &mut Option<brain_db_sdk::Subscription<BrainStream>>,
    lifecycles: &mut [MemoryWriteLifecycle],
    incomplete: &mut bool,
) {
    let Some(subscription_ref) = subscription.as_mut() else {
        return;
    };
    let mut dropped = false;
    loop {
        let next = tokio::time::timeout(Duration::from_millis(0), subscription_ref.next()).await;
        let result = match next {
            Ok(Some(result)) => result,
            Ok(None) => {
                dropped = true;
                break;
            }
            Err(_) => break,
        };
        let event = match result {
            Ok(event) => event,
            Err(error) => {
                *incomplete = true;
                tracing::warn!(%error, "stage completion subscription dropped");
                dropped = true;
                break;
            }
        };
        if event.event_type == EventType::StageCompleted {
            record_stage_event(lifecycles, &event);
        }
    }
    if dropped {
        *incomplete = true;
        *subscription = None;
    }
}

async fn drain_stage_events_until_settled(
    subscription: &mut Option<brain_db_sdk::Subscription<BrainStream>>,
    lifecycles: &mut [MemoryWriteLifecycle],
    incomplete: &mut bool,
) {
    const COMPLETION_WAIT: Duration = Duration::from_secs(30);
    while pending_in_flight(lifecycles) > 0 && subscription.is_some() {
        let next = {
            let Some(subscription_ref) = subscription.as_mut() else {
                break;
            };
            tokio::time::timeout(COMPLETION_WAIT, subscription_ref.next()).await
        };
        match next {
            Ok(Some(Ok(event))) => {
                if event.event_type == EventType::StageCompleted {
                    record_stage_event(lifecycles, &event);
                }
            }
            Ok(Some(Err(error))) => {
                tracing::warn!(%error, "stage completion subscription dropped");
                *incomplete = true;
                *subscription = None;
            }
            Ok(None) | Err(_) => {
                *incomplete = true;
                *subscription = None;
            }
        }
    }
    if pending_in_flight(lifecycles) > 0 {
        *incomplete = true;
    }
}

fn record_stage_event(lifecycles: &mut [MemoryWriteLifecycle], event: &SubscriptionEvent) {
    let Some(stage_kind) = event.stage_kind else {
        return;
    };
    let Some(stage_outcome) = event.stage_outcome else {
        return;
    };
    if let Some(lifecycle) = lifecycles
        .iter_mut()
        .find(|lifecycle| lifecycle.lsn == event.lsn)
    {
        lifecycle.observed_completions.push(MemoryStageCompletion {
            stage_kind,
            outcome: stage_outcome,
            observed_at_unix_nanos: wall_clock_nanos(),
        });
    }
}

fn stable_text_hash(text: &str) -> String {
    let digest = Sha256::digest(text.as_bytes());
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn wall_clock_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos())
}

fn log_ingest_progress(
    attempted: u64,
    completed: u64,
    in_flight: u64,
    total: u64,
    started: Instant,
    _wait: WaitMode,
) {
    let elapsed = started.elapsed().as_secs_f64();
    let rate = if elapsed > 0.0 {
        completed as f64 / elapsed
    } else {
        0.0
    };
    let eta_secs = if rate > 0.0 {
        (total.saturating_sub(completed) as f64) / rate
    } else {
        0.0
    };
    info!(
        attempted,
        completed,
        total,
        in_flight,
        rate_per_sec = rate,
        elapsed_secs = elapsed,
        eta_secs,
        "ingest progress"
    );
}

#[cfg(test)]
mod tests {
    use super::{MemoryStageCompletion, MemoryWriteLifecycle};
    use brain_db_sdk::wire::types::{StageKind, StageOutcome};

    #[test]
    fn pending_stage_is_in_flight_until_completion_is_observed() {
        let mut lifecycle = MemoryWriteLifecycle {
            memory_id: 1,
            lsn: 7,
            text_sha256: String::new(),
            issued_at_unix_nanos: 0,
            returned_at_unix_nanos: 0,
            pending_stages: vec![StageKind::Extractor],
            total_latency_us: None,
            stages: Vec::new(),
            observed_completions: Vec::new(),
        };
        assert!(lifecycle.has_unobserved_pending_stage());
        assert_eq!(lifecycle.unobserved_pending_stage_count(), 1);
        lifecycle.observed_completions.push(MemoryStageCompletion {
            stage_kind: StageKind::Extractor,
            outcome: StageOutcome::Ok,
            observed_at_unix_nanos: 1,
        });
        assert!(!lifecycle.has_unobserved_pending_stage());
        assert_eq!(lifecycle.unobserved_pending_stage_count(), 0);
    }
}

/// Outcome of one [`BrainEvalHarness::recall`] call — the memories the
/// server's smart router returned, tagged with the shape it chose.
///
/// `answer_kind` is the router's verdict: `Single` (exactly one memory),
/// `Many` (a set), or `None` (it declined — `memories` is empty). The
/// caller never sees a separate retrieval lane; the router has already
/// decided what to surface.
#[derive(Debug, Clone)]
pub struct RecallOutcome {
    /// The shape of the answer the router returned.
    pub answer_kind: AnswerKindWire,
    /// The memories the router surfaced. Empty iff `answer_kind` is
    /// `None`.
    pub memories: Vec<MemoryResult>,
    /// Wall-clock time for the RECALL, in milliseconds.
    pub latency_ms: u64,
}

impl RecallOutcome {
    /// The router declined — no memory answers this cue.
    #[must_use]
    pub fn is_abstention(&self) -> bool {
        matches!(self.answer_kind, AnswerKindWire::None)
    }
}

fn elapsed_ms(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}
