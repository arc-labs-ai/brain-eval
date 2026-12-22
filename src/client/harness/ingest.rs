//! One ENCODE per user turn, and what the whole ingest reports.

use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Duration;

use brain_db_sdk::wire::types::{
    permissions, EncodeRequest, EncodeTrace, SubscribeRequest, SubscriptionFilter, WaitMode,
    WireMemoryId,
};
use brain_db_sdk::EncodeBuilder;

use crate::client::drain::DeclaredStageLedger;
use crate::client::turn::TurnRecord;

use super::stages::MemoryWriteLifecycle;
#[cfg(doc)]
use super::BrainEvalHarness;
use super::{HarnessIdentity, HarnessOptions};

mod session;
mod window;

/// Per-space admission bound and deadline measured from each write's ACK.
#[derive(Clone, Copy)]
pub struct IngestPolicy {
    window: NonZeroUsize,
    terminal_timeout: Duration,
}

impl IngestPolicy {
    /// Build from a positive window and timeout in seconds.
    pub const fn new(window: NonZeroUsize, terminal_timeout_secs: NonZeroU32) -> Self {
        Self {
            window,
            terminal_timeout: Duration::from_secs(terminal_timeout_secs.get() as u64),
        }
    }

    /// CPU-derived admission bound when Brain's sizing is unavailable.
    pub fn machine_window() -> NonZeroUsize {
        std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN)
    }

    /// Default time to observe a terminal after an ACK, in seconds.
    pub const DEFAULT_TERMINAL_TIMEOUT_SECS: NonZeroU32 = NonZeroU32::new(300).unwrap();
}

impl Default for IngestPolicy {
    fn default() -> Self {
        Self::new(Self::machine_window(), Self::DEFAULT_TERMINAL_TIMEOUT_SECS)
    }
}

/// Write observations identify the original session and turn ordinals.
pub enum WriteObservation<'a> {
    /// The space opened a subscribed ingest window.
    WindowOpened(usize),
    /// Brain acknowledged a write. A zero LSN denotes a deduplicated ACK.
    Ack(usize, usize, &'a MemoryWriteLifecycle),
    /// ENCODE failed before the client received a receipt.
    Failed(usize, usize),
    /// The subscription observed a terminal lifecycle.
    Terminal(usize, usize, &'a MemoryWriteLifecycle),
    /// A write released its slot after the observation deadline.
    TimedOut(usize, usize, &'a MemoryWriteLifecycle),
}

/// Receives write evidence as the space is ingested.
pub trait WriteObserver: Sync {
    /// Publish an observation before continuing ingest.
    fn observe(
        &self,
        observation: WriteObservation<'_>,
    ) -> impl std::future::Future<Output = std::io::Result<()>> + Send;

    /// A stable operation key survives ambiguous acknowledgements and restarts.
    fn key(&self, _session: usize, _turn: usize) -> Option<[u8; 16]> {
        None
    }

    /// Recover an acknowledged turn before sending another ENCODE.
    fn recover(
        &self,
        _session: usize,
        _turn: usize,
    ) -> impl std::future::Future<Output = std::io::Result<Option<MemoryWriteLifecycle>>> + Send
    {
        std::future::ready(Ok(None))
    }

    /// Report the transport's final overload and retry window to the space scheduler.
    fn overloaded(&self, _delay: Option<Duration>) {}

    /// Release write admission and account for the pending lifecycle tail.
    fn writes_sent(&self, _pending: bool) -> impl std::future::Future<Output = ()> + Send {
        std::future::ready(())
    }

    /// Whether this caller owns the native settlement status check.
    fn confirms_status_in_ingest(&self) -> bool {
        true
    }

    /// Bounded historical lifecycle replay for outstanding ACKs on resume.
    fn history_capacity(&self) -> usize {
        0
    }
}

struct SilentObserver;

impl WriteObserver for SilentObserver {
    async fn observe(&self, _: WriteObservation<'_>) -> std::io::Result<()> {
        Ok(())
    }
}

impl HarnessOptions {
    fn captured_trace(self, trace: Option<&EncodeTrace>) -> Option<&EncodeTrace> {
        trace.filter(|_| self.write_trace)
    }

    fn stage_subscription_request(self, identity: &HarnessIdentity) -> Option<SubscribeRequest> {
        self.stage_subscribe.then(|| SubscribeRequest {
            filter: SubscriptionFilter {
                session_filter: None,
                kinds: None,
                similar_to: None,
                spaces: Some(vec![identity.space_id()]),
                memory_ids: None,
            },
            include_history: false,
            from_cursor: None,
            max_inflight: 1024,
            act_as: identity.act_as(permissions::RECALL),
        })
    }
}

fn encode_request(
    turn: &TurnRecord,
    identity: &HarnessIdentity,
    wait: WaitMode,
    preserve_unidentified_turns: bool,
) -> EncodeRequest {
    let mut builder = EncodeBuilder::new(turn.content.as_str())
        .session(turn.session_id)
        .allow_duplicates(preserve_unidentified_turns || turn.source_turn_id().is_some());
    if let Some(source_context) = &turn.source_context {
        builder = builder.source_context(source_context.clone());
    }
    identity.delegate_encode(builder).wait(wait).build()
}

/// A turn Brain acknowledged: its session and turn ordinals in the ingested
/// sessions, and the memory it was acknowledged as. A deduplicated turn names
/// the memory that already held its text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcknowledgedTurn {
    /// Session ordinal, counted from zero.
    pub session: usize,
    /// Turn ordinal within the session, counted from zero.
    pub turn: usize,
    /// The acknowledged memory.
    pub memory_id: WireMemoryId,
}

/// Outcome of one [`BrainEvalHarness::ingest`] call.
#[derive(Debug, Clone)]
pub struct IngestOutcome {
    /// Ids of fresh memories the substrate accepted.
    pub stored_ids: Vec<WireMemoryId>,
    /// Number of ENCODE attempts (user turns processed).
    pub attempted: u64,
    /// Number of attempts the server merged into a near-duplicate.
    pub deduplicated: u64,
    /// Wall-clock time for the whole ingest, in milliseconds.
    pub latency_ms: u64,
    /// Client-observed lifecycle and server-reported stage timeline per encode.
    pub memory_lifecycles: Vec<MemoryWriteLifecycle>,
    /// Every acknowledged turn, by its session and turn ordinals, with the
    /// memory Brain acknowledged it as.
    pub acknowledged: Vec<AcknowledgedTurn>,
    /// Whether completion observation was unavailable or ended before all
    /// pending stages could be reconciled.
    pub completion_incomplete: bool,
    /// Whether a stage-completion subscription was ever open for this
    /// ingest. `false` means no event evidence exists either way — see
    /// [`Self::declared_stage_ledger`].
    pub stage_events_subscribed: bool,
}

impl IngestOutcome {
    /// Record the pending stages named by ACKs and their observed completions.
    #[must_use]
    pub fn declared_stage_ledger(&self) -> DeclaredStageLedger {
        let mut ledger = DeclaredStageLedger::default();
        for lifecycle in &self.memory_lifecycles {
            ledger.record_write(
                lifecycle.pending_stages.len(),
                if lifecycle.is_settled() {
                    0
                } else {
                    lifecycle.unobserved_pending_stage_count()
                },
            );
        }
        if self.stage_events_subscribed && self.completion_incomplete {
            ledger.mark_observation_incomplete();
        }
        ledger
    }
}

#[cfg(test)]
mod observation_tests;

#[cfg(test)]
mod declared_stage_ledger_tests;
