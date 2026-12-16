//! One ENCODE per user turn, and what the whole ingest reports.

use std::collections::{BTreeSet, HashMap};
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

use futures::FutureExt;
use tokio::time::Instant as Deadline;

use brain_db_sdk::wire::types::{
    permissions, EncodeRequest, EncodeTrace, LifecycleState, SubscribeRequest, SubscriptionCursor,
    SubscriptionFilter, WaitMode, WireMemoryId,
};
use brain_db_sdk::CallOptions;
use brain_db_sdk::EncodeBuilder;
use tracing::{debug, info};

use crate::client::drain::DeclaredStageLedger;
use crate::client::turn::TurnRecord;

use super::stages::{
    lifecycle_from_response, next_stage_event, record_stage_event, JournalEvent,
    MemoryWriteLifecycle,
};
use super::{
    elapsed_ms, wall_clock_nanos, BrainEvalHarness, HarnessError, HarnessIdentity, HarnessOptions,
};

type StageSubscription = brain_db_sdk::Subscription<brain_db_sdk::transport::BrainStream>;
type SessionRefusals = Vec<(usize, HarnessError)>;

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

#[derive(Clone, Copy)]
struct PendingWrite {
    session: usize,
    turn: usize,
    evidence: usize,
    deadline: Option<Deadline>,
}

struct WriteWindow {
    capacity: NonZeroUsize,
    // Expiry releases admission while retaining the LSN for a late terminal.
    pending: HashMap<u64, PendingWrite>,
    active: BTreeSet<(Deadline, u64)>,
    historical: HashMap<u64, brain_db_sdk::wire::types::LifecycleEvent>,
    replay_capacity: usize,
}

impl WriteWindow {
    fn new(capacity: NonZeroUsize, replay_capacity: usize) -> Self {
        Self {
            capacity,
            pending: HashMap::new(),
            active: BTreeSet::new(),
            historical: HashMap::new(),
            replay_capacity,
        }
    }

    fn has_room(&self) -> bool {
        self.active.len() < self.capacity.get()
    }

    fn outstanding(&self) -> usize {
        self.pending.len()
    }

    fn admit(&mut self, lsn: u64, write: PendingWrite) {
        debug_assert!(self.has_room());
        self.active
            .insert((write.deadline.expect("new write deadline"), lsn));
        self.pending.insert(lsn, write);
    }

    fn next_deadline(&self) -> Option<Deadline> {
        self.active.first().map(|&(deadline, _)| deadline)
    }

    fn expire(&mut self, now: Deadline) -> Option<PendingWrite> {
        let &(deadline, lsn) = self
            .active
            .first()
            .filter(|&&(deadline, _)| deadline <= now)?;
        self.active.remove(&(deadline, lsn));
        let write = self.pending.get_mut(&lsn).expect("active write is pending");
        write.deadline = None;
        Some(*write)
    }

    async fn record(
        &mut self,
        event: brain_db_sdk::wire::types::LifecycleEvent,
        evidence: &mut [MemoryWriteLifecycle],
        observer: &impl WriteObserver,
    ) -> std::io::Result<()> {
        let Some(&write) = self.pending.get(&event.write_lsn) else {
            if self.historical.len() < self.replay_capacity
                && matches!(
                    event.state,
                    LifecycleState::Settled | LifecycleState::Failed { .. }
                )
            {
                self.historical.insert(event.write_lsn, event);
            }
            return Ok(());
        };
        let lsn = event.write_lsn;
        let lifecycle = &mut evidence[write.evidence];
        if record_stage_event(lifecycle, event) {
            self.pending.remove(&lsn);
            if let Some(deadline) = write.deadline {
                self.active.remove(&(deadline, lsn));
            }
            observer
                .observe(WriteObservation::Terminal(
                    write.session,
                    write.turn,
                    lifecycle,
                ))
                .await?;
        }
        Ok(())
    }
}

struct StageFeed {
    request: Option<SubscribeRequest>,
    subscription: Option<StageSubscription>,
}

impl StageFeed {
    async fn next(&mut self) -> JournalEvent {
        match &mut self.subscription {
            Some(stream) => next_stage_event(stream).await,
            None => std::future::pending().await,
        }
    }

    async fn resume(
        &mut self,
        client: &brain_db_sdk::BrainClient,
        cursor: SubscriptionCursor,
        deadline: Deadline,
    ) {
        let Some(mut stream) = self.subscription.take() else {
            return;
        };
        tracing::warn!(
            position = cursor.position,
            "resuming lagged write lifecycle subscription"
        );
        let request = self
            .request
            .as_mut()
            .expect("open subscription has a request");
        request.from_cursor = Some(cursor);
        let options = CallOptions::default();
        let resumed = tokio::time::timeout_at(deadline, async {
            if let Err(error) = stream.unsubscribe(&options).await {
                tracing::warn!(%error, "lagged subscription unsubscribe failed");
            }
            client.subscribe(request, &options).await
        })
        .await;
        match resumed {
            Ok(Ok(answer)) => self.subscription = Some(answer.value),
            Ok(Err(error)) => tracing::warn!(%error, "write lifecycle resume failed"),
            Err(error) => tracing::warn!(%error, "write lifecycle resume deadline reached"),
        }
    }
}

impl BrainEvalHarness {
    /// Ingest each eligible turn in order, deduplicating unidentified source turns.
    pub async fn ingest(&self, turns: &[TurnRecord]) -> Result<IngestOutcome, HarnessError> {
        self.ingest_with_wait(turns, WaitMode::Ack).await
    }

    /// Ingest a session with an explicit ENCODE completion policy.
    pub async fn ingest_with_wait(
        &self,
        turns: &[TurnRecord],
        wait: WaitMode,
    ) -> Result<IngestOutcome, HarnessError> {
        self.write_session(turns, wait, false, &SilentObserver)
            .await
    }

    /// Replay distinct source observations in input order, including repeated text.
    pub async fn replay_with_wait(
        &self,
        turns: &[TurnRecord],
        wait: WaitMode,
    ) -> Result<IngestOutcome, HarnessError> {
        self.write_session(turns, wait, true, &SilentObserver).await
    }

    /// Replay source turns with an observation sink.
    pub async fn replay_observed(
        &self,
        turns: &[TurnRecord],
        wait: WaitMode,
        observer: &impl WriteObserver,
    ) -> Result<IngestOutcome, HarnessError> {
        self.write_session(turns, wait, true, observer).await
    }

    async fn write_session(
        &self,
        turns: &[TurnRecord],
        wait: WaitMode,
        preserve_unidentified_turns: bool,
        observer: &impl WriteObserver,
    ) -> Result<IngestOutcome, HarnessError> {
        let (outcome, errors) = self
            .write_turns(
                turns
                    .iter()
                    .enumerate()
                    .map(|(turn, record)| (0, turn, record)),
                wait,
                preserve_unidentified_turns,
                observer,
            )
            .await?;
        if let Some((_, error)) = errors.into_iter().next() {
            return Err(error);
        }
        Ok(outcome)
    }

    /// Replay one conversation with one subscription and a window spanning its sessions.
    /// ENCODE refusals stop their session and return alongside the accepted-write evidence.
    pub async fn replay_conversation<'a>(
        &self,
        sessions: impl IntoIterator<Item = &'a [TurnRecord]>,
        wait: WaitMode,
        observer: &impl WriteObserver,
    ) -> Result<(IngestOutcome, SessionRefusals), HarnessError> {
        let turns = sessions
            .into_iter()
            .enumerate()
            .flat_map(|(session, turns)| {
                turns
                    .iter()
                    .enumerate()
                    .map(move |(turn, record)| (session, turn, record))
            });
        self.write_turns(turns, wait, true, observer).await
    }

    async fn write_turns<'a>(
        &self,
        turns: impl Iterator<Item = (usize, usize, &'a TurnRecord)>,
        wait: WaitMode,
        preserve_unidentified_turns: bool,
        observer: &impl WriteObserver,
    ) -> Result<(IngestOutcome, SessionRefusals), HarnessError> {
        if wait != WaitMode::Ack {
            return Err(HarnessError::UnsupportedIngestWait);
        }
        let start = Instant::now();
        let mut out = IngestOutcome {
            stored_ids: Vec::new(),
            attempted: 0,
            deduplicated: 0,
            latency_ms: 0,
            memory_lifecycles: Vec::new(),
            completion_incomplete: false,
            stage_events_subscribed: false,
        };
        let mut errors = Vec::new();
        let mut eligible = turns
            .filter(|(_, _, turn)| turn.is_encode_eligible())
            .peekable();
        if eligible.peek().is_none() {
            return Ok((out, errors));
        }

        let delegated = matches!(&self.identity, HarnessIdentity::Delegated(..));
        let options = self.identity.ingest_options(|| {
            HarnessOptions::from_legacy_environment(|name| std::env::var(name).ok())
        });
        let policy = options.ingest_policy.unwrap_or_default();
        let mut request = options.stage_subscription_request(&self.identity);
        let replay_capacity = observer.history_capacity();
        if let Some(request) = &mut request {
            request.include_history = replay_capacity > 0;
        }
        let subscription = if let Some(request) = request.as_ref() {
            match self
                .client
                .subscribe(request, &CallOptions::default())
                .await
            {
                Ok(answer) => Some(answer.value),
                Err(error) if delegated => return Err(error.into()),
                Err(error) => {
                    out.completion_incomplete = true;
                    tracing::warn!(%error, "stage completion subscription unavailable");
                    None
                }
            }
        } else {
            None
        };
        let mut feed = StageFeed {
            request,
            subscription,
        };
        out.stage_events_subscribed = feed.subscription.is_some();
        if out.stage_events_subscribed {
            observer
                .observe(WriteObservation::WindowOpened(policy.window.get()))
                .await?;
        }

        let mut window = WriteWindow::new(policy.window, replay_capacity);
        let mut target = 0;
        let mut stop_sending = false;
        let mut released = false;
        loop {
            if !released && (stop_sending || eligible.peek().is_none()) {
                observer.writes_sent(window.outstanding() > 0).await;
                released = true;
            }
            let now = Deadline::now();
            if let Some(event) = feed.next().now_or_never() {
                let deadline = window
                    .next_deadline()
                    .unwrap_or(now + policy.terminal_timeout);
                self.apply_stage_event(
                    event,
                    &mut feed,
                    &mut window,
                    &mut out.memory_lifecycles,
                    observer,
                    deadline,
                )
                .await?;
                continue;
            }
            if let Some(write) = window.expire(now) {
                let lifecycle = &out.memory_lifecycles[write.evidence];
                tracing::warn!(
                    memory_id = %format_args!("{:032x}", lifecycle.memory_id),
                    write_lsn = lifecycle.lsn,
                    "write lifecycle terminal deadline expired"
                );
                observer
                    .observe(WriteObservation::TimedOut(
                        write.session,
                        write.turn,
                        lifecycle,
                    ))
                    .await?;
                continue;
            }
            if !stop_sending && window.has_room() {
                if let Some((session, ordinal, turn)) = eligible.next() {
                    out.attempted += 1;
                    let ack = match observer.recover(session, ordinal).await? {
                        Some(write) => Ok(write),
                        None => {
                            let issued = wall_clock_nanos();
                            let encode = encode_request(
                                turn,
                                &self.identity,
                                wait,
                                preserve_unidentified_turns,
                            );
                            let call = CallOptions {
                                idempotency_key: observer.key(session, ordinal),
                                ..CallOptions::default()
                            };
                            self.client.encode(&encode, &call).await.map(|answer| {
                                let resp = answer.value;
                                debug!(
                                    session_id = turn.session_id,
                                    source_turn_id = turn.source_turn_id(),
                                    memory_id = %format_args!("{:032x}", resp.memory_id),
                                    write_lsn = resp.lsn,
                                    ingested_at = resp.ingested_at,
                                    "turn acknowledged"
                                );
                                lifecycle_from_response(
                                    resp.memory_id,
                                    resp.lsn,
                                    &encode.text,
                                    issued,
                                    wall_clock_nanos(),
                                    resp.pending_stages,
                                    options.captured_trace(resp.trace.as_ref()),
                                )
                            })
                        }
                    };
                    match ack {
                        Ok(write) => {
                            let lsn = write.lsn;
                            observer
                                .observe(WriteObservation::Ack(session, ordinal, &write))
                                .await?;
                            if lsn == 0 {
                                out.deduplicated += 1;
                            } else {
                                out.stored_ids.push(write.memory_id);
                            }
                            target = target.max(lsn);
                            let evidence = out.memory_lifecycles.len();
                            let terminal = write.terminal().is_some();
                            out.memory_lifecycles.push(write);
                            if out.stage_events_subscribed && lsn != 0 {
                                if terminal {
                                    observer
                                        .observe(WriteObservation::Terminal(
                                            session,
                                            ordinal,
                                            &out.memory_lifecycles[evidence],
                                        ))
                                        .await?;
                                    window.historical.remove(&lsn);
                                } else {
                                    window.admit(
                                        lsn,
                                        PendingWrite {
                                            session,
                                            turn: ordinal,
                                            evidence,
                                            deadline: Some(
                                                Deadline::now() + policy.terminal_timeout,
                                            ),
                                        },
                                    );
                                    if let Some(event) = window.historical.remove(&lsn) {
                                        window
                                            .record(event, &mut out.memory_lifecycles, observer)
                                            .await?;
                                    }
                                }
                            }
                        }
                        Err(error) => {
                            if error.is_overloaded() {
                                observer.overloaded(error.retry_after());
                            }
                            stop_sending = error.is_llm_credential_missing();
                            errors.push((session, error.into()));
                            observer
                                .observe(WriteObservation::Failed(session, ordinal))
                                .await?;
                            while eligible.next_if(|(next, _, _)| *next == session).is_some() {}
                        }
                    }
                    continue;
                }
                stop_sending = true;
            }
            let Some(deadline) = window.next_deadline() else {
                break;
            };
            if let Ok(event) = tokio::time::timeout_at(deadline, feed.next()).await {
                self.apply_stage_event(
                    event,
                    &mut feed,
                    &mut window,
                    &mut out.memory_lifecycles,
                    observer,
                    deadline,
                )
                .await?;
            }
        }

        if out.stage_events_subscribed && target != 0 {
            let deadline = Deadline::now() + policy.terminal_timeout;
            let catch_up = async {
                while window.outstanding() > 0 && feed.subscription.is_some() {
                    let Ok(event) = tokio::time::timeout_at(deadline, feed.next()).await else {
                        break;
                    };
                    self.apply_stage_event(
                        event,
                        &mut feed,
                        &mut window,
                        &mut out.memory_lifecycles,
                        observer,
                        deadline,
                    )
                    .await?;
                }
                Ok::<_, HarnessError>(())
            };
            let failed = if observer.confirms_status_in_ingest() {
                let (caught_up, settlement) = tokio::join!(
                    catch_up,
                    self.wait_settled(Some(target), policy.terminal_timeout),
                );
                caught_up?;
                if let Err(error) = &settlement {
                    tracing::warn!(%error, "space settlement could not confirm ingest");
                }
                settlement.is_err()
            } else {
                catch_up.await?;
                false
            };
            out.completion_incomplete = failed
                || out
                    .memory_lifecycles
                    .iter()
                    .any(|write| !write.is_settled());
        }

        if let Some(mut stream) = feed.subscription {
            if let Err(error) = stream.unsubscribe(&CallOptions::default()).await {
                if delegated {
                    return Err(error.into());
                }
                tracing::warn!(%error, "write lifecycle unsubscribe failed");
            }
        }
        out.latency_ms = elapsed_ms(start);
        info!(
            attempted = out.attempted,
            writes_outstanding = window.outstanding(),
            window = policy.window.get(),
            elapsed_ms = out.latency_ms,
            "space ingest finished"
        );
        Ok((out, errors))
    }

    async fn apply_stage_event(
        &self,
        event: JournalEvent,
        feed: &mut StageFeed,
        window: &mut WriteWindow,
        writes: &mut [MemoryWriteLifecycle],
        observer: &impl WriteObserver,
        deadline: Deadline,
    ) -> Result<(), HarnessError> {
        match event {
            JournalEvent::Lifecycle(event) => window.record(event, writes, observer).await?,
            JournalEvent::Lagged(cursor) => {
                feed.resume(&self.client, cursor, deadline).await;
            }
            JournalEvent::Closed => feed.subscription = None,
            JournalEvent::Other => {}
        }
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
mod observation_tests {
    use brain_db_sdk::wire::types::{EncodeTraceArtifacts, EncodeTraceDedup, SourceContext};

    use super::*;
    use crate::client::harness::{ConversationIdentity, ENV_STAGE_SUBSCRIBE};

    fn user_turn() -> TurnRecord {
        TurnRecord {
            session_id: 0,
            role: "user".into(),
            content: "benchmark turn".into(),
            source_context: Some(SourceContext::default()),
        }
    }

    #[test]
    fn source_context_preserves_identified_repeats_and_absent_creation_time() {
        let identity = HarnessIdentity::Direct([0; 16]);
        let requests = ["record-6", "record-7"].map(|id| {
            let turn = TurnRecord {
                source_context: Some(
                    serde_json::from_value(serde_json::json!({
                        "creator": "Nate",
                        "audience": [],
                        "source": { "id": id, "title": "Observations", "part_of": "journal-7" },
                        "attachments": [],
                        "segments": []
                    }))
                    .unwrap(),
                ),
                ..user_turn()
            };
            let request = encode_request(&turn, &identity, WaitMode::Ack, false);
            assert!(request.allow_duplicates);
            assert_eq!(request.text, turn.content);
            assert_eq!(request.source_context, turn.source_context);
            assert!(request
                .source_context
                .as_ref()
                .unwrap()
                .created_at
                .is_none());
            assert_eq!(turn.source_turn_id(), Some(id));
            request
        });
        assert_eq!(requests[0].text, requests[1].text);
        assert_ne!(requests[0].source_context, requests[1].source_context);

        let turn = user_turn();
        let replay = encode_request(&turn, &identity, WaitMode::Ack, true);
        assert!(replay.allow_duplicates);
        assert_eq!(replay.source_context, turn.source_context);
    }

    #[test]
    fn delegated_ingest_uses_explicit_observation_options() {
        let trace = EncodeTrace {
            stages: Vec::new(),
            artifacts: EncodeTraceArtifacts {
                entities: Vec::new(),
                statements: Vec::new(),
                relations: Vec::new(),
                indexes: Vec::new(),
                dedup: EncodeTraceDedup {
                    was_deduplicated: false,
                    matched_memory_id: None,
                },
            },
            total_latency_us: 15,
        };

        for (write_trace, stage_subscribe) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let identity = HarnessIdentity::Delegated(
                ConversationIdentity::new("eval", "conversation".into()).unwrap(),
                HarnessOptions::new(write_trace, stage_subscribe),
            );
            let options =
                identity.ingest_options(|| panic!("delegated ingest read legacy settings"));
            assert_eq!(options.captured_trace(Some(&trace)).is_some(), write_trace);
            let turn = user_turn();
            let encode = encode_request(&turn, &identity, WaitMode::Ack, false);
            assert_eq!(encode.wait, WaitMode::Ack);
            assert!(serde_json::to_value(&encode).unwrap().get("wait").is_none());
            assert_eq!(encode.source_context, turn.source_context);
            assert!(!encode.allow_duplicates);
            let act_as = encode.act_as.unwrap();
            assert_eq!(act_as.namespace, "eval");
            assert_eq!(act_as.space, "conversation");
            assert_eq!(act_as.grant, permissions::ENCODE);
            let request = options.stage_subscription_request(&identity);
            assert_eq!(request.is_some(), stage_subscribe);
            if let Some(request) = request {
                assert_eq!(request.from_cursor, None);
                assert!(!request.include_history);
                assert_eq!(request.filter.spaces, Some(vec![identity.space_id()]));
                let act_as = request.act_as.unwrap();
                assert_eq!(act_as.namespace, "eval");
                assert_eq!(act_as.space, "conversation");
                assert_eq!(act_as.grant, permissions::RECALL);
            }
        }
    }

    #[test]
    fn direct_ingest_uses_legacy_defaults_and_overrides() {
        let identity = HarnessIdentity::Direct([0; 16]);
        let defaults =
            identity.ingest_options(|| HarnessOptions::from_legacy_environment(|_| None));
        assert!(defaults.write_trace);
        let request = defaults.stage_subscription_request(&identity).unwrap();
        assert!(request.act_as.is_none());
        assert_eq!(request.filter.spaces, Some(vec![identity.space_id()]));

        for disabled in ["0", " FALSE ", "No", "off"] {
            for disabled_key in ["BRAIN_EVAL_WRITE_TRACE", ENV_STAGE_SUBSCRIBE] {
                let options = identity.ingest_options(|| {
                    HarnessOptions::from_legacy_environment(|name| {
                        (name == disabled_key).then(|| disabled.to_owned())
                    })
                });
                assert_eq!(options.write_trace, disabled_key == ENV_STAGE_SUBSCRIBE);
                for configured in [WaitMode::Ack, WaitMode::Derived] {
                    let encode = encode_request(&user_turn(), &identity, configured, false);
                    assert_eq!(encode.wait, configured);
                    assert!(encode.act_as.is_none());
                }
                assert_eq!(
                    options.stage_subscription_request(&identity).is_some(),
                    disabled_key != ENV_STAGE_SUBSCRIBE,
                );
            }
        }
    }
}

#[cfg(test)]
mod declared_stage_ledger_tests {
    use brain_db_sdk::wire::types::{StageKind, StageOutcome};

    use super::IngestOutcome;
    use crate::client::harness::{MemoryStageCompletion, MemoryWriteLifecycle};

    fn lifecycle(lsn: u64, declared: &[StageKind], observed: &[StageKind]) -> MemoryWriteLifecycle {
        MemoryWriteLifecycle {
            memory_id: u128::from(lsn),
            lsn,
            text_sha256: String::new(),
            issued_at_unix_nanos: 0,
            returned_at_unix_nanos: 0,
            pending_stages: declared.to_vec(),
            total_latency_us: None,
            stages: Vec::new(),
            journal: if declared == observed {
                vec![super::super::ObservedLifecycleEvent {
                    event: brain_db_sdk::wire::types::LifecycleEvent {
                        cursor: brain_db_sdk::wire::types::SubscriptionCursor {
                            generation: [0; 16],
                            position: 1,
                        },
                        memory_id: None,
                        write_lsn: lsn,
                        member: 0,
                        attempt: 0,
                        state: brain_db_sdk::wire::types::LifecycleState::Settled,
                    },
                    observed_at_unix_nanos: 2,
                }]
            } else {
                Vec::new()
            },
            observed_completions: observed
                .iter()
                .map(|stage_kind| MemoryStageCompletion {
                    stage_kind: *stage_kind,
                    outcome: StageOutcome::Ok,
                    observed_at_unix_nanos: 1,
                })
                .collect(),
        }
    }

    fn outcome(
        lifecycles: Vec<MemoryWriteLifecycle>,
        subscribed: bool,
        incomplete: bool,
    ) -> IngestOutcome {
        IngestOutcome {
            stored_ids: Vec::new(),
            attempted: u64::try_from(lifecycles.len()).unwrap_or(u64::MAX),
            deduplicated: 0,
            latency_ms: 0,
            memory_lifecycles: lifecycles,
            completion_incomplete: incomplete,
            stage_events_subscribed: subscribed,
        }
    }

    #[test]
    fn every_declared_stage_reported_proves_completion() {
        let out = outcome(
            vec![
                lifecycle(1, &[StageKind::Extractor], &[StageKind::Extractor]),
                lifecycle(
                    2,
                    &[StageKind::Extractor, StageKind::AutoEdge],
                    &[StageKind::Extractor, StageKind::AutoEdge],
                ),
            ],
            true,
            false,
        );
        let ledger = out.declared_stage_ledger();
        assert_eq!(ledger.writes, 2);
        assert_eq!(ledger.declared, 3);
        assert_eq!(ledger.unreported, 0);
        assert!(ledger.proves_completion());
        assert!(!ledger.has_unreported());
    }

    #[test]
    fn a_declared_stage_that_never_reported_refuses_completion() {
        let out = outcome(
            vec![lifecycle(
                1,
                &[StageKind::Extractor, StageKind::AutoEdge],
                &[StageKind::Extractor],
            )],
            true,
            true,
        );
        let ledger = out.declared_stage_ledger();
        assert_eq!(ledger.unreported, 1);
        assert!(!ledger.proves_completion());
        assert!(ledger.has_unreported());
    }

    #[test]
    fn an_unsubscribed_ingest_retains_declared_pending_work() {
        let out = outcome(
            vec![lifecycle(1, &[StageKind::Extractor], &[])],
            false,
            true,
        );
        assert!(out.completion_incomplete);
        assert!(out.memory_lifecycles[0].has_unobserved_pending_stage());
        assert_eq!(out.declared_stage_ledger().unreported, 1);
        assert!(out.declared_stage_ledger().has_unreported());
    }
}
