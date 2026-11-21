//! The server-reported write lifecycle of one encode, and the SUBSCRIBE
//! stream the background stage completions arrive on.
//!
//! A completion event is keyed by the `lsn` of the write that declared the
//! stage, so this stream can only ever answer "did the stages THIS write
//! declared finish?". Work no write declared — the HyPE refresh sweep in
//! particular — has no LSN to be keyed to and never appears here.

use std::time::{Duration, Instant};

use brain_db_sdk::transport::BrainStream;
use brain_db_sdk::wire::types::{
    EncodeTraceStageStatus, EventType, StageKind, StageOutcome, SubscriptionEvent, WireMemoryId,
};
use sha2::{Digest, Sha256};

use super::wall_clock_nanos;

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
    pub(super) fn from_response(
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

pub(super) fn stage_subscription_enabled() -> bool {
    match std::env::var(crate::bench::config::ENV_STAGE_SUBSCRIBE) {
        Ok(value) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        Err(_) => true,
    }
}

pub(super) fn pending_in_flight(lifecycles: &[MemoryWriteLifecycle]) -> u64 {
    lifecycles
        .iter()
        .filter(|lifecycle| lifecycle.has_unobserved_pending_stage())
        .count() as u64
}

pub(super) async fn drain_stage_events(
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

/// Wait until every stage the given writes declared has reported, logging
/// progress from the stream the run is already subscribed to.
///
/// This is the long block of an ingest: the encodes are done and what is
/// left is the server's background derivation, which on a full LoCoMo
/// conversation runs for tens of minutes. It therefore reports progress on
/// the same cadence as the encode loop, so a stretch with no output means a
/// stall rather than merely a wait.
pub(super) async fn drain_stage_events_until_settled(
    subscription: &mut Option<brain_db_sdk::Subscription<BrainStream>>,
    lifecycles: &mut [MemoryWriteLifecycle],
    incomplete: &mut bool,
) {
    const COMPLETION_WAIT: Duration = Duration::from_secs(30);
    let mut progress = StageProgress::new();
    let outstanding_at_entry = pending_in_flight(lifecycles);
    if outstanding_at_entry > 0 {
        tracing::info!(
            writes = lifecycles.len(),
            writes_outstanding = outstanding_at_entry,
            "waiting for declared stage completions"
        );
    }
    while pending_in_flight(lifecycles) > 0 && subscription.is_some() {
        let next = {
            let Some(subscription_ref) = subscription.as_mut() else {
                break;
            };
            tokio::time::timeout(COMPLETION_WAIT, subscription_ref.next()).await
        };
        match next {
            Ok(Some(Ok(event))) => {
                if event.event_type == EventType::StageCompleted
                    && record_stage_event(lifecycles, &event)
                    && progress.line_due()
                {
                    tracing::info!(
                        completions = progress.observed,
                        writes = lifecycles.len(),
                        writes_outstanding = pending_in_flight(lifecycles),
                        elapsed_secs = progress.elapsed_secs(),
                        "stage completion progress"
                    );
                }
            }
            Ok(Some(Err(error))) => {
                tracing::warn!(%error, "stage completion subscription dropped");
                *incomplete = true;
                *subscription = None;
            }
            Ok(None) => {
                tracing::warn!(
                    completions = progress.observed,
                    writes_outstanding = pending_in_flight(lifecycles),
                    elapsed_secs = progress.elapsed_secs(),
                    "stage completion stream closed with declared stages outstanding"
                );
                *incomplete = true;
                *subscription = None;
            }
            Err(_) => {
                tracing::warn!(
                    completions = progress.observed,
                    writes_outstanding = pending_in_flight(lifecycles),
                    waited_secs = COMPLETION_WAIT.as_secs(),
                    "no stage completion arrived within the wait; declared stages outstanding"
                );
                *incomplete = true;
                *subscription = None;
            }
        }
    }
    if pending_in_flight(lifecycles) > 0 {
        *incomplete = true;
    } else if outstanding_at_entry > 0 {
        tracing::info!(
            completions = progress.observed,
            writes = lifecycles.len(),
            elapsed_secs = progress.elapsed_secs(),
            "every declared stage reported a completion"
        );
    }
}

/// Completions between progress lines. Matches the encode loop's cadence,
/// so the two halves of an ingest report at the same register.
const STAGE_PROGRESS_EVERY: u64 = 10;

/// Counts recorded stage completions and says when a progress line is due.
struct StageProgress {
    /// Completions recorded against one of this run's writes.
    observed: u64,
    started: Instant,
}

impl StageProgress {
    fn new() -> Self {
        Self {
            observed: 0,
            started: Instant::now(),
        }
    }

    /// Count one recorded completion, returning whether a progress line is
    /// due for it.
    fn line_due(&mut self) -> bool {
        self.observed += 1;
        self.observed.is_multiple_of(STAGE_PROGRESS_EVERY)
    }

    fn elapsed_secs(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }
}

/// Record one completion against the write that declared the stage.
///
/// Returns whether the event belonged to one of these writes: an event is
/// keyed to a specific `lsn`, so a completion for any other write — or for
/// work no write declared — is not this set's business and is dropped.
fn record_stage_event(lifecycles: &mut [MemoryWriteLifecycle], event: &SubscriptionEvent) -> bool {
    let Some(stage_kind) = event.stage_kind else {
        return false;
    };
    let Some(stage_outcome) = event.stage_outcome else {
        return false;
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
        return true;
    }
    false
}

fn stable_text_hash(text: &str) -> String {
    let digest = Sha256::digest(text.as_bytes());
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::{record_stage_event, MemoryStageCompletion, MemoryWriteLifecycle, StageProgress};
    use brain_db_sdk::wire::types::{
        EventType, MemoryKindWire, StageKind, StageOutcome, SubscriptionEvent,
    };

    fn lifecycle(lsn: u64, pending: Vec<StageKind>) -> MemoryWriteLifecycle {
        MemoryWriteLifecycle {
            memory_id: 1,
            lsn,
            text_sha256: String::new(),
            issued_at_unix_nanos: 0,
            returned_at_unix_nanos: 0,
            pending_stages: pending,
            total_latency_us: None,
            stages: Vec::new(),
            observed_completions: Vec::new(),
        }
    }

    fn stage_completed(lsn: u64, stage_kind: StageKind) -> SubscriptionEvent {
        SubscriptionEvent {
            event_type: EventType::StageCompleted,
            memory_id: 1,
            session_id: 0,
            text: String::new(),
            kind: MemoryKindWire::Episodic,
            salience: 0.0,
            timestamp_unix_nanos: 0,
            lsn,
            graph_payload: None,
            edge_payload: None,
            stage_kind: Some(stage_kind),
            stage_outcome: Some(StageOutcome::Ok),
            stage_payload: None,
        }
    }

    /// An event is keyed to the write that declared the stage. A completion
    /// for any other LSN — including work no write in this set declared —
    /// is not evidence about these writes and must not be counted as such.
    #[test]
    fn a_completion_for_a_foreign_lsn_is_not_recorded() {
        let mut lifecycles = vec![lifecycle(7, vec![StageKind::Extractor])];
        assert!(!record_stage_event(
            &mut lifecycles,
            &stage_completed(8, StageKind::Extractor)
        ));
        assert!(lifecycles[0].has_unobserved_pending_stage());
        assert!(record_stage_event(
            &mut lifecycles,
            &stage_completed(7, StageKind::Extractor)
        ));
        assert!(!lifecycles[0].has_unobserved_pending_stage());
    }

    /// Progress is reported on the encode loop's cadence, so the derivation
    /// wait cannot go silent for tens of minutes the way it did on the full
    /// LoCoMo run.
    #[test]
    fn a_progress_line_is_due_every_tenth_completion() {
        let mut progress = StageProgress::new();
        for completion in 1..=9u64 {
            assert!(
                !progress.line_due(),
                "a progress line was due at completion {completion}"
            );
        }
        assert!(
            progress.line_due(),
            "no progress line was due at the tenth completion"
        );
        for completion in 11..=19u64 {
            assert!(
                !progress.line_due(),
                "a progress line was due at completion {completion}"
            );
        }
        assert!(
            progress.line_due(),
            "no progress line was due at the twentieth completion"
        );
        assert_eq!(progress.observed, 20);
    }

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
