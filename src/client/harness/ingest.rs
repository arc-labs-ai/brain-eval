//! One ENCODE per user turn, and what the whole ingest reports.

use std::time::Instant;

use brain_db_sdk::wire::types::{SubscribeRequest, SubscriptionFilter, WaitMode, WireMemoryId};
use brain_db_sdk::EncodeBuilder;
use tracing::info;

use crate::bench::core::instance::TurnRecord;

use super::stages::{
    drain_stage_events, drain_stage_events_until_settled, pending_in_flight,
    stage_subscription_enabled, MemoryWriteLifecycle,
};
use super::{elapsed_ms, wall_clock_nanos, BrainEvalHarness, HarnessError};

impl BrainEvalHarness {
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
