//! One ENCODE per user turn, and what the whole ingest reports.

use std::num::NonZeroU32;
use std::time::Duration;

use brain_db_sdk::wire::types::{
    permissions, EncodeRequest, EncodeTrace, SubscribeRequest, SubscriptionFilter, WaitMode,
    WireMemoryId,
};
use brain_db_sdk::EncodeBuilder;

use crate::client::drain::DeclaredStageLedger;
use crate::client::turn::TurnRecord;

use super::settlement::{SettlementProgress, SettlementStall};
use super::stages::MemoryWriteLifecycle;
#[cfg(doc)]
use super::BrainEvalHarness;
use super::{HarnessIdentity, HarnessOptions};

mod backpressure;
mod capacity;
mod session;
mod window;

pub use backpressure::BackpressureStall;
pub use capacity::IngestWindow;

/// Per-space admission bound and the run's settlement progress clock. A
/// window slot is held from a write's ACK until Brain settles the write:
/// its lifecycle terminal arrives or the space status settles through it.
#[derive(Clone)]
pub struct IngestPolicy {
    window: IngestWindow,
    progress: SettlementProgress,
}

impl IngestPolicy {
    /// A source of each space's window of unsettled writes and a run-wide
    /// clock that stalls after `stall_window` without progress.
    pub fn new(window: IngestWindow, stall_window: Duration) -> Self {
        Self {
            window,
            progress: SettlementProgress::new(stall_window),
        }
    }

    /// The run's progress clock, shared by every space ingested under this
    /// policy.
    #[must_use]
    pub fn progress(&self) -> SettlementProgress {
        self.progress.clone()
    }

    /// How long a quiet lifecycle stream waits before the space status is
    /// read: a quarter of the stall window, at most five seconds.
    fn status_probe(&self) -> Duration {
        (self.progress.window() / 4).min(Duration::from_secs(5))
    }

    /// Default seconds without progress before a wait fails. Brain bounds
    /// one composition at 900 s, and an extraction cycle settles nothing
    /// while its slowest composition runs.
    pub const DEFAULT_STALL_SECS: NonZeroU32 = NonZeroU32::new(1200).unwrap();
}

impl Default for IngestPolicy {
    fn default() -> Self {
        Self::new(
            IngestWindow::default(),
            Duration::from_secs(Self::DEFAULT_STALL_SECS.get().into()),
        )
    }
}

/// Write observations identify the original session and turn ordinals.
pub enum WriteObservation<'a> {
    /// The space opened a subscribed ingest window of this many unsettled
    /// writes.
    WindowOpened(usize),
    /// Brain acknowledged a write. A zero LSN denotes a deduplicated ACK.
    Ack(usize, usize, &'a MemoryWriteLifecycle),
    /// ENCODE failed before the client received a receipt, and the turn
    /// will not be re-sent. An overloaded refusal is re-sent and never
    /// observed as failed unless the run stalls while it is held.
    Failed(usize, usize),
    /// The subscription observed a terminal lifecycle.
    Terminal(usize, usize, &'a MemoryWriteLifecycle),
    /// The space status settled through the write, whose lifecycle terminal
    /// never arrived.
    SettledUnobserved(usize, usize, &'a MemoryWriteLifecycle),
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

    /// Report an overloaded refusal and its retry window to the space
    /// scheduler; the harness re-sends the refused turn itself.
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
    fn captured_trace<'t>(&self, trace: Option<&'t EncodeTrace>) -> Option<&'t EncodeTrace> {
        trace.filter(|_| self.write_trace)
    }

    fn stage_subscription_request(&self, identity: &HarnessIdentity) -> Option<SubscribeRequest> {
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
    /// ENCODEs re-sent after Brain refused them as overloaded. Each such turn
    /// counts once in `attempted` however often it was re-sent.
    pub overloaded_retries: u64,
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
    /// Set when the run stopped progressing while writes of this space were
    /// unsettled.
    pub stall: Option<SettlementStall>,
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

#[cfg(test)]
mod backpressure_tests;
