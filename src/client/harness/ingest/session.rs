//! The harness entry points that write turns and follow their lifecycles.

use std::time::Instant;

use futures::FutureExt;
use tokio::time::Instant as Deadline;

use brain_db_sdk::wire::types::WaitMode;
use brain_db_sdk::CallOptions;
use tracing::{debug, info};

use crate::client::turn::TurnRecord;

use super::super::stages::{lifecycle_from_response, JournalEvent, MemoryWriteLifecycle};
use super::super::{elapsed_ms, wall_clock_nanos, BrainEvalHarness, HarnessError, HarnessIdentity};
use super::window::{PendingWrite, StageFeed, WriteWindow};
use super::{encode_request, IngestOutcome, SilentObserver, WriteObservation, WriteObserver};

type SessionRefusals = Vec<(usize, HarnessError)>;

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
        let options = self.identity.ingest_options();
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
        let mut feed = StageFeed::new(request, subscription);
        out.stage_events_subscribed = feed.is_subscribed();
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
                                    window.take_historical(lsn);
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
                                    if let Some(event) = window.take_historical(lsn) {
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
                while window.outstanding() > 0 && feed.is_subscribed() {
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

        if let Some(mut stream) = feed.into_subscription() {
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
            JournalEvent::Closed => feed.close(),
            JournalEvent::Other => {}
        }
        Ok(())
    }
}
