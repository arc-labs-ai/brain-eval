//! One ENCODE per user turn, and what the whole ingest reports.

use std::time::{Duration, Instant};

use brain_db_sdk::wire::types::{
    permissions, EncodeRequest, EncodeTrace, SubscribeRequest, SubscriptionFilter, WaitMode,
    WireMemoryId,
};
use brain_db_sdk::EncodeBuilder;
use tracing::info;

use crate::client::drain::DeclaredStageLedger;
use crate::client::turn::TurnRecord;

use super::stages::{
    drain_stage_events, drain_stage_events_until_settled, lifecycle_from_response,
    pending_in_flight, stage_replay_anchor, MemoryWriteLifecycle,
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
        let mut memory_lifecycles = Vec::new();
        let mut attempted = 0u64;
        let mut deduplicated = 0u64;
        let mut completion_incomplete = false;
        let delegated = matches!(&self.identity, HarnessIdentity::Delegated(..));
        let options = self.identity.ingest_options(|| {
            HarnessOptions::from_legacy_environment(|name| std::env::var(name).ok())
        });
        let wait = self.identity.effective_encode_wait(wait);
        let mut subscription =
            if let Some(request) = options.stage_subscription_request(&self.identity, None) {
                match self.client.subscribe(&request).await {
                    Ok(subscription) => Some(subscription),
                    Err(error) if delegated => return Err(error.into()),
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
        let stage_events_subscribed = subscription.is_some();
        let progress_start = Instant::now();
        let eligible_turns = turns.iter().filter(|turn| turn.is_encode_eligible());
        let total = eligible_turns.clone().count() as u64;

        for turn in eligible_turns {
            attempted += 1;
            let issued_at_unix_nanos = wall_clock_nanos();
            let request = encode_request(turn, &self.identity, wait);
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
            memory_lifecycles.push(lifecycle_from_response(
                resp.memory_id,
                resp.lsn,
                &turn.content,
                issued_at_unix_nanos,
                returned_at_unix_nanos,
                resp.pending_stages,
                options.captured_trace(resp.trace.as_ref()),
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
        if stage_events_subscribed && subscription.is_none() {
            let deadline = tokio::time::Instant::now() + STAGE_REPLAY_WAIT;
            for _ in 0..MAX_STAGE_REPLAYS {
                let Some(anchor) = stage_replay_anchor(&memory_lifecycles) else {
                    break;
                };
                if tokio::time::Instant::now() >= deadline {
                    break;
                }
                let Some(request) =
                    options.stage_subscription_request(&self.identity, Some(anchor.get()))
                else {
                    break;
                };
                match self.client.subscribe(&request).await {
                    Ok(replay) => subscription = Some(replay),
                    Err(error) if delegated => return Err(error.into()),
                    Err(error) => {
                        tracing::warn!(%error, "stage completion replay unavailable");
                        break;
                    }
                }
                info!(
                    from_lsn = anchor.get(),
                    "replaying declared stage completions"
                );
                let drain = drain_stage_events_until_settled(
                    &mut subscription,
                    &mut memory_lifecycles,
                    &mut completion_incomplete,
                );
                if tokio::time::timeout_at(deadline, drain).await.is_err() {
                    tracing::warn!("stage completion replay deadline reached");
                }
                if pending_in_flight(&memory_lifecycles) == 0 {
                    completion_incomplete = false;
                    break;
                }
                if subscription.is_some() {
                    break;
                }
            }
        }
        if let Some(subscription) = subscription {
            if let Err(error) = subscription.unsubscribe().await {
                if delegated {
                    return Err(error.into());
                }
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
            attempted,
            deduplicated,
            latency_ms,
            memory_lifecycles,
            completion_incomplete,
            stage_events_subscribed,
        })
    }
}

impl HarnessIdentity {
    fn effective_encode_wait(&self, configured: WaitMode) -> WaitMode {
        match self {
            Self::Direct(_) => configured,
            Self::Delegated(_, options) => options.delegated_encode_wait(configured),
        }
    }
}

impl HarnessOptions {
    /// Delegated ENCODE uses Ack when write trace capture is disabled.
    #[must_use]
    pub fn delegated_encode_wait(self, configured: WaitMode) -> WaitMode {
        if !self.write_trace {
            WaitMode::Ack
        } else {
            configured
        }
    }

    fn captured_trace(self, trace: Option<&EncodeTrace>) -> Option<&EncodeTrace> {
        trace.filter(|_| self.write_trace)
    }

    fn stage_subscription_request(
        self,
        identity: &HarnessIdentity,
        from_lsn: Option<u64>,
    ) -> Option<SubscribeRequest> {
        self.stage_subscribe.then(|| SubscribeRequest {
            filter: SubscriptionFilter {
                session_filter: None,
                kinds: None,
                similar_to: None,
                spaces: Some(vec![identity.space_id()]),
                memory_ids: None,
            },
            include_history: false,
            from_lsn,
            max_inflight: 1024,
            act_as: identity.act_as(permissions::RECALL),
        })
    }
}

fn encode_request(turn: &TurnRecord, identity: &HarnessIdentity, wait: WaitMode) -> EncodeRequest {
    let mut builder = EncodeBuilder::new(turn.content.as_str());
    if let Some(timestamp) = turn.occurred_at_unix_nanos {
        builder = builder.occurred_at(timestamp);
    }
    let mut request = builder.wait(wait).build();
    request.act_as = identity.act_as(permissions::ENCODE);
    request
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
    /// What this ingest's writes declared outstanding, and how much of it
    /// the completion stream reported, for the write-drain barrier.
    ///
    /// `None` when no subscription was ever open: no stage was observed, so
    /// the absence of completions is an absence of evidence rather than
    /// evidence of outstanding work, and the barrier must fall back to the
    /// metrics path rather than charge the run for a stage nobody was
    /// listening for.
    #[must_use]
    pub fn declared_stage_ledger(&self) -> Option<DeclaredStageLedger> {
        if !self.stage_events_subscribed {
            return None;
        }
        let mut ledger = DeclaredStageLedger::default();
        for lifecycle in &self.memory_lifecycles {
            ledger.record_write(
                lifecycle.pending_stages.len(),
                lifecycle.unobserved_pending_stage_count(),
            );
        }
        if self.completion_incomplete {
            ledger.mark_observation_incomplete();
        }
        Some(ledger)
    }
}

const PROGRESS_EVERY: u64 = 10;
const MAX_STAGE_REPLAYS: usize = 3;
const STAGE_REPLAY_WAIT: Duration = Duration::from_secs(30);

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
    use brain_db_sdk::wire::types::{EncodeTraceArtifacts, EncodeTraceDedup};

    use super::*;
    use crate::client::harness::{ConversationIdentity, ENV_STAGE_SUBSCRIBE};

    fn user_turn() -> TurnRecord {
        TurnRecord {
            role: "user".into(),
            content: "benchmark turn".into(),
            occurred_at_unix_nanos: Some(42),
        }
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
            let wait = identity.effective_encode_wait(WaitMode::Derived);
            let encode = encode_request(&user_turn(), &identity, wait);
            if write_trace {
                assert_eq!(encode.wait, WaitMode::Derived);
                assert_eq!(serde_json::to_value(&encode).unwrap()["wait"], 1);
            } else {
                assert_eq!(encode.wait, WaitMode::Ack);
                assert!(serde_json::to_value(&encode).unwrap().get("wait").is_none());
            }
            assert_eq!(identity.effective_encode_wait(WaitMode::Ack), WaitMode::Ack);
            assert_eq!(encode.occurred_at_unix_nanos, Some(42));
            let act_as = encode.act_as.unwrap();
            assert_eq!(act_as.namespace, "eval");
            assert_eq!(act_as.space, "conversation");
            assert_eq!(act_as.grant, permissions::ENCODE);
            for from_lsn in [None, Some(42)] {
                let request = options.stage_subscription_request(&identity, from_lsn);
                assert_eq!(request.is_some(), stage_subscribe);
                if let Some(request) = request {
                    assert_eq!(request.from_lsn, from_lsn);
                    assert_eq!(request.filter.spaces, Some(vec![identity.space_id()]));
                    let act_as = request.act_as.unwrap();
                    assert_eq!(act_as.namespace, "eval");
                    assert_eq!(act_as.space, "conversation");
                    assert_eq!(act_as.grant, permissions::RECALL);
                }
            }
        }
    }

    #[test]
    fn direct_ingest_uses_legacy_defaults_and_overrides() {
        let identity = HarnessIdentity::Direct([0; 16]);
        let defaults =
            identity.ingest_options(|| HarnessOptions::from_legacy_environment(|_| None));
        assert!(defaults.write_trace);
        let request = defaults
            .stage_subscription_request(&identity, None)
            .unwrap();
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
                    let wait = identity.effective_encode_wait(configured);
                    let encode = encode_request(&user_turn(), &identity, wait);
                    assert_eq!(encode.wait, configured);
                    assert!(encode.act_as.is_none());
                }
                assert_eq!(
                    options
                        .stage_subscription_request(&identity, None)
                        .is_some(),
                    disabled_key != ENV_STAGE_SUBSCRIBE,
                );
            }
        }
    }
}

#[cfg(test)]
mod declared_stage_ledger_tests {
    use brain_db_sdk::wire::types::{StageKind, StageOutcome};

    use super::{drain_stage_events_until_settled, IngestOutcome};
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
                    &[StageKind::Extractor, StageKind::Hype],
                    &[StageKind::Extractor, StageKind::Hype],
                ),
            ],
            true,
            false,
        );
        let ledger = out
            .declared_stage_ledger()
            .expect("a subscription was open");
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
                &[StageKind::Extractor, StageKind::Hype],
                &[StageKind::Extractor],
            )],
            true,
            true,
        );
        let ledger = out
            .declared_stage_ledger()
            .expect("a subscription was open");
        assert_eq!(ledger.unreported, 1);
        assert!(!ledger.proves_completion());
        assert!(ledger.has_unreported());
    }

    /// With no subscription there is no event evidence, and the absence must
    /// not read as an outstanding stage: the barrier falls back to the
    /// metrics path instead.
    #[tokio::test]
    async fn an_unsubscribed_ingest_preserves_pending_work_without_a_ledger() {
        let mut out = outcome(
            vec![lifecycle(1, &[StageKind::Extractor], &[])],
            false,
            false,
        );
        drain_stage_events_until_settled(
            &mut None,
            &mut out.memory_lifecycles,
            &mut out.completion_incomplete,
        )
        .await;
        assert!(out.completion_incomplete);
        assert!(out.memory_lifecycles[0].has_unobserved_pending_stage());
        assert_eq!(out.declared_stage_ledger(), None);
    }
}
