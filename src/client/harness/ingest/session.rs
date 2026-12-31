//! The harness entry points that write turns and follow their lifecycles.

use std::time::Instant;

use futures::FutureExt;
use tokio::time::Instant as Deadline;

use brain_db_sdk::wire::types::WaitMode;
use brain_db_sdk::CallOptions;
use tracing::{debug, info};

use crate::client::turn::TurnRecord;

use super::super::settlement::{LifecycleStream, SettlementProgress, SettlementStall};
use super::super::stages::{lifecycle_from_response, JournalEvent, MemoryWriteLifecycle};
use super::super::{elapsed_ms, wall_clock_nanos, BrainEvalHarness, HarnessError, HarnessIdentity};
use super::backpressure::Backpressure;
use super::window::{PendingWrite, StageFeed, WriteWindow};
use super::{
    encode_request, AcknowledgedTurn, IngestOutcome, SilentObserver, WriteObservation,
    WriteObserver,
};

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
        let (outcome, errors) = self
            .write_turns(
                turns
                    .iter()
                    .enumerate()
                    .map(|(turn, record)| (0, turn, record)),
                wait,
                false,
                &SilentObserver,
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
            overloaded_retries: 0,
            latency_ms: 0,
            memory_lifecycles: Vec::new(),
            acknowledged: Vec::new(),
            completion_incomplete: false,
            stage_events_subscribed: false,
            stall: None,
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
        let policy = options.ingest_policy();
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
        let mut window = WriteWindow::new(policy.window.open(), replay_capacity);
        let mut last_status = None;
        if out.stage_events_subscribed {
            if window.capacity().needs_status() {
                match self.space_settlement().await {
                    Ok(status) => {
                        window
                            .capacity()
                            .observe_lag_budget(status.processing_lag_budget);
                        last_status = Some(status);
                    }
                    Err(error) => tracing::warn!(%error, "space lag budget unavailable"),
                }
            }
            window.capacity().log_opened();
            observer
                .observe(WriteObservation::WindowOpened(window.limit()))
                .await?;
        }

        let progress = policy.progress();
        let probe = policy.status_probe();
        let mut target = 0;
        let mut stop_sending = false;
        let mut released = false;
        let mut backpressure = Backpressure::new();
        loop {
            if !released
                && !backpressure.is_holding()
                && (stop_sending || eligible.peek().is_none())
            {
                observer.writes_sent(window.outstanding() > 0).await;
                released = true;
            }
            if let Some(event) = feed.next().now_or_never() {
                self.apply_stage_event(
                    event,
                    &mut feed,
                    &mut window,
                    &mut out.memory_lifecycles,
                    observer,
                    &progress,
                )
                .await?;
                continue;
            }
            if !stop_sending && window.has_room() {
                let next = match backpressure.take_due() {
                    Some(held) => Some(held),
                    None if backpressure.is_holding() => None,
                    None => {
                        let next = eligible.next();
                        match next {
                            Some(_) => out.attempted += 1,
                            None => stop_sending = true,
                        }
                        next
                    }
                };
                if let Some((session, ordinal, turn)) = next {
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
                            progress.advanced();
                            let lsn = write.lsn;
                            observer
                                .observe(WriteObservation::Ack(session, ordinal, &write))
                                .await?;
                            out.acknowledged.push(AcknowledgedTurn {
                                session,
                                turn: ordinal,
                                memory_id: write.memory_id,
                            });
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
                        Err(error) if error.is_overloaded() => {
                            let retry_after = error.retry_after();
                            observer.overloaded(retry_after);
                            debug!(
                                session,
                                turn = ordinal,
                                retry_after_ms = retry_after.map(|delay| delay.as_millis()),
                                %error,
                                "write refused as overloaded; held for re-sending"
                            );
                            backpressure.refused((session, ordinal, turn), retry_after);
                        }
                        Err(error) => {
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
            }
            if window.outstanding() == 0 && !backpressure.is_holding() {
                break;
            }
            let mut wake = (Deadline::now() + probe).min(progress.stall_deadline());
            if window.has_room() {
                if let Some(resend_at) = backpressure.resend_at() {
                    wake = wake.min(resend_at);
                }
            }
            if let Ok(event) = tokio::time::timeout_at(wake, feed.next()).await {
                self.apply_stage_event(
                    event,
                    &mut feed,
                    &mut window,
                    &mut out.memory_lifecycles,
                    observer,
                    &progress,
                )
                .await?;
                if !progress.stalled() {
                    continue;
                }
            }
            match self.space_settlement().await {
                Ok(status) => {
                    while let Some(event) = feed.next().now_or_never() {
                        self.apply_stage_event(
                            event,
                            &mut feed,
                            &mut window,
                            &mut out.memory_lifecycles,
                            observer,
                            &progress,
                        )
                        .await?;
                    }
                    window
                        .capacity()
                        .observe_lag_budget(status.processing_lag_budget);
                    backpressure.observe(&status);
                    let settled = window.settle_through(status.settled_through_lsn);
                    if !settled.is_empty() {
                        progress.advanced();
                    }
                    for write in settled {
                        observer
                            .observe(WriteObservation::SettledUnobserved(
                                write.session,
                                write.turn,
                                &out.memory_lifecycles[write.evidence],
                            ))
                            .await?;
                    }
                    last_status = Some(status);
                }
                Err(error) => tracing::warn!(%error, "space settlement status unavailable"),
            }
            if progress.stalled() {
                if let Some(((session, ordinal, _), stall)) = backpressure.abandon(progress.idle())
                {
                    tracing::warn!(%stall, "space write backpressure stalled");
                    errors.push((session, HarnessError::BackpressureStalled(Box::new(stall))));
                    observer
                        .observe(WriteObservation::Failed(session, ordinal))
                        .await?;
                    stop_sending = true;
                }
            }
            if window.outstanding() != 0 && progress.stalled() {
                let stall = SettlementStall::in_ingest(
                    &progress,
                    window.outstanding(),
                    window
                        .oldest()
                        .map(|(lsn, write)| (lsn, out.memory_lifecycles[write.evidence].memory_id)),
                    last_status.as_ref(),
                    if feed.is_subscribed() {
                        LifecycleStream::Open
                    } else {
                        LifecycleStream::Lost
                    },
                );
                tracing::warn!(%stall, "space settlement stalled");
                out.stall = Some(stall);
                break;
            }
        }

        if out.stage_events_subscribed && target != 0 {
            let failed = if out.stall.is_none() && observer.confirms_status_in_ingest() {
                let settlement = self.await_settlement(Some(target)).await;
                if let Err(error) = &settlement {
                    tracing::warn!(%error, "space settlement could not confirm ingest");
                }
                settlement.is_err()
            } else {
                out.stall.is_some()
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
        out.overloaded_retries = backpressure.retries();
        out.latency_ms = elapsed_ms(start);
        info!(
            attempted = out.attempted,
            overloaded_retries = out.overloaded_retries,
            writes_outstanding = window.outstanding(),
            window = window.limit(),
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
        progress: &SettlementProgress,
    ) -> Result<(), HarnessError> {
        match event {
            JournalEvent::Lifecycle(event) => {
                if window.record(event, writes, observer).await? {
                    progress.advanced();
                }
            }
            JournalEvent::Lagged(cursor) => {
                feed.resume(&self.client, cursor, progress.stall_deadline())
                    .await;
            }
            JournalEvent::Closed => {
                feed.reopen(&self.client, progress.stall_deadline()).await;
            }
            JournalEvent::Other => {}
        }
        Ok(())
    }
}
