//! One ENCODE per user turn, and what the whole ingest reports.

use std::time::{Duration, Instant};

use brain_db_sdk::wire::types::{
    permissions, EncodeRequest, EncodeTrace, SubscribeRequest, SubscriptionFilter, WaitMode,
    WireMemoryId,
};
use brain_db_sdk::CallOptions;
use brain_db_sdk::EncodeBuilder;
use tracing::{debug, info};

use crate::client::drain::DeclaredStageLedger;
use crate::client::turn::TurnRecord;

use super::stages::{
    drain_stage_events, lifecycle_from_response, pending_in_flight, JournalDrain,
    MemoryWriteLifecycle,
};
use super::{
    elapsed_ms, wall_clock_nanos, BrainEvalHarness, HarnessError, HarnessIdentity, HarnessOptions,
};

impl BrainEvalHarness {
    /// Ingest a session's turns. Each nonempty user turn becomes one ENCODE;
    /// assistant turns are dropped because the dataset's ground truth
    /// was authored against user utterances. The returned
    /// [`IngestOutcome`] carries per-turn outcomes plus wall-clock
    /// latency for the entire ingest.
    ///
    /// Identified source turns are distinct observations even when their
    /// utterances match. Other turns use Brain's content deduplication.
    pub async fn ingest(&self, turns: &[TurnRecord]) -> Result<IngestOutcome, HarnessError> {
        self.ingest_with_wait(turns, WaitMode::Ack).await
    }

    /// Ingest a session with an explicit ENCODE completion policy.
    pub async fn ingest_with_wait(
        &self,
        turns: &[TurnRecord],
        wait: WaitMode,
    ) -> Result<IngestOutcome, HarnessError> {
        self.write_turns(turns, wait, false).await
    }

    /// Replay distinct source observations in input order, including repeated text.
    pub async fn replay_with_wait(
        &self,
        turns: &[TurnRecord],
        wait: WaitMode,
    ) -> Result<IngestOutcome, HarnessError> {
        self.write_turns(turns, wait, true).await
    }

    async fn write_turns(
        &self,
        turns: &[TurnRecord],
        wait: WaitMode,
        preserve_unidentified_turns: bool,
    ) -> Result<IngestOutcome, HarnessError> {
        if wait != WaitMode::Ack {
            return Err(HarnessError::UnsupportedIngestWait);
        }
        let start = Instant::now();
        let mut stored_ids: Vec<WireMemoryId> = Vec::new();
        let mut memory_lifecycles = Vec::new();
        let mut attempted = 0u64;
        let mut deduplicated = 0u64;
        let mut completion_incomplete = false;
        let delegated = matches!(&self.identity, HarnessIdentity::Delegated(..));
        let options = self.identity.ingest_options(|| {
            HarnessOptions::from_legacy_environment(|name| std::env::var(name).ok())
        });
        let mut subscription_request = options.stage_subscription_request(&self.identity);
        let mut subscription = if let Some(request) = subscription_request.as_ref() {
            match self
                .client
                .subscribe(request, &CallOptions::default())
                .await
            {
                Ok(subscription) => Some(subscription.value),
                Err(error) if delegated => return Err(error.into()),
                Err(error) => {
                    completion_incomplete = true;
                    tracing::warn!(%error, "stage completion subscription unavailable");
                    None
                }
            }
        } else {
            None
        };
        let stage_events_subscribed = subscription.is_some();
        let progress_start = Instant::now();
        let eligible_turns = turns.iter().filter(|turn| turn.is_encode_eligible());
        let total = eligible_turns.clone().count() as u64;

        for turn in eligible_turns {
            attempted += 1;
            let issued_at_unix_nanos = wall_clock_nanos();
            let request = encode_request(turn, &self.identity, wait, preserve_unidentified_turns);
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
            let resp = self
                .client
                .encode(&request, &CallOptions::default())
                .await?
                .value;
            let returned_at_unix_nanos = wall_clock_nanos();
            debug!(
                session_id = turn.session_id,
                source_turn_id = turn.source_turn_id(),
                memory_id = %format_args!("{:032x}", resp.memory_id),
                write_lsn = resp.lsn,
                ingested_at = resp.ingested_at,
                "turn acknowledged"
            );
            memory_lifecycles.push(lifecycle_from_response(
                resp.memory_id,
                resp.lsn,
                &request.text,
                issued_at_unix_nanos,
                returned_at_unix_nanos,
                resp.pending_stages,
                options.captured_trace(resp.trace.as_ref()),
            ));
            if let Some(stream) = subscription.as_mut() {
                let drain = drain_stage_events(
                    stream,
                    &mut memory_lifecycles,
                    tokio::time::Instant::now(),
                    false,
                )
                .await;
                match drain {
                    JournalDrain::Ready => {}
                    JournalDrain::Lagged(cursor) => {
                        if let Some(request) = subscription_request.as_mut() {
                            request.from_cursor = Some(cursor);
                        }
                        close_lagged_subscription(
                            stream,
                            tokio::time::Instant::now() + STAGE_SETTLE_WAIT,
                        )
                        .await;
                        subscription = None;
                    }
                    JournalDrain::Closed => subscription = None,
                }
            }
            if resp.was_deduplicated {
                deduplicated += 1;
            } else {
                stored_ids.push(resp.memory_id);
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

        let deadline = tokio::time::Instant::now() + STAGE_SETTLE_WAIT;
        if stage_events_subscribed {
            let request = subscription_request
                .as_mut()
                .expect("open subscription has a request");
            let target = memory_lifecycles
                .iter()
                .map(|write| write.lsn)
                .max()
                .filter(|lsn| *lsn != 0);
            if let Some(target) = target {
                let outstanding = pending_in_flight(&memory_lifecycles);
                if outstanding > 0 {
                    info!(
                        writes_outstanding = outstanding,
                        "waiting for write lifecycle terminals"
                    );
                }
                let ((), settlement) = tokio::join!(
                    self.finish_lifecycle_subscription(
                        &mut subscription,
                        request,
                        &mut memory_lifecycles,
                        deadline,
                    ),
                    self.wait_settled(Some(target), STAGE_SETTLE_WAIT),
                );
                if let Err(error) = &settlement {
                    tracing::warn!(%error, "space settlement could not confirm ingest");
                }
                completion_incomplete = settlement.is_err()
                    || memory_lifecycles.iter().any(|write| !write.is_settled());
            }
        }
        if let Some(mut subscription) = subscription {
            if let Err(error) = subscription.unsubscribe(&CallOptions::default()).await {
                if delegated {
                    return Err(error.into());
                }
                tracing::warn!(%error, "write lifecycle unsubscribe failed");
            }
        }
        let in_flight = pending_in_flight(&memory_lifecycles);
        if stage_events_subscribed && in_flight > 0 {
            tracing::warn!(
                writes_outstanding = in_flight,
                "write lifecycle terminal observations incomplete"
            );
        }
        log_ingest_progress(attempted, attempted, in_flight, total, progress_start, wait);

        let latency_ms = elapsed_ms(start);
        Ok(IngestOutcome {
            stored_ids,
            attempted,
            deduplicated,
            latency_ms,
            memory_lifecycles,
            completion_incomplete,
            stage_events_subscribed,
        })
    }

    async fn finish_lifecycle_subscription(
        &self,
        subscription: &mut Option<brain_db_sdk::Subscription<brain_db_sdk::transport::BrainStream>>,
        request: &mut SubscribeRequest,
        writes: &mut [MemoryWriteLifecycle],
        deadline: tokio::time::Instant,
    ) {
        while pending_in_flight(writes) > 0 && tokio::time::Instant::now() < deadline {
            if subscription.is_none() {
                if request.from_cursor.is_none() {
                    break;
                }
                match tokio::time::timeout_at(
                    deadline,
                    self.client.subscribe(request, &CallOptions::default()),
                )
                .await
                {
                    Ok(Ok(resumed)) => *subscription = Some(resumed.value),
                    Ok(Err(error)) => {
                        tracing::warn!(%error, "write lifecycle resume failed");
                        break;
                    }
                    Err(error) => {
                        tracing::warn!(%error, "write lifecycle resume deadline reached");
                        break;
                    }
                }
            }
            let stream = subscription.as_mut().expect("subscription opened");
            match drain_stage_events(stream, writes, deadline, true).await {
                JournalDrain::Ready => break,
                JournalDrain::Lagged(cursor) => {
                    tracing::warn!(
                        position = cursor.position,
                        "resuming lagged write lifecycle subscription"
                    );
                    request.from_cursor = Some(cursor);
                    close_lagged_subscription(stream, deadline).await;
                    *subscription = None;
                }
                JournalDrain::Closed => break,
            }
        }
    }
}

async fn close_lagged_subscription(
    stream: &mut brain_db_sdk::Subscription<brain_db_sdk::transport::BrainStream>,
    deadline: tokio::time::Instant,
) {
    match tokio::time::timeout_at(deadline, stream.unsubscribe(&CallOptions::default())).await {
        Ok(Ok(_)) => {}
        Ok(Err(error)) => tracing::warn!(%error, "lagged subscription unsubscribe failed"),
        Err(error) => tracing::warn!(%error, "lagged subscription unsubscribe timed out"),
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

const PROGRESS_EVERY: u64 = 10;
const STAGE_SETTLE_WAIT: Duration = Duration::from_secs(300);

fn log_ingest_progress(
    attempted: u64,
    completed: u64,
    in_flight: u64,
    total: u64,
    started: Instant,
    wait: WaitMode,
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
        wait = wait as u8,
        rate_per_sec = rate,
        elapsed_secs = elapsed,
        eta_secs,
        "ingest progress"
    );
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
