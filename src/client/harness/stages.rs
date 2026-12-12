//! The server-reported write lifecycle of one encode, and the SUBSCRIBE
//! stream the background stage completions arrive on.
//!
//! A completion event names the `memory_id` whose stage finished, so this
//! stream can only ever answer "did the stages THIS write declared finish?".
//! Work no write declared — the HyPE refresh sweep in particular — publishes
//! no completion event and never appears here.
//!
//! [`MemoryWriteLifecycle::lsn`] is not that key. The event's own `lsn` is
//! the WAL position of the stage notification record, stamped when the event
//! is published, so it is never the encode's own position: measured on
//! `brain-server/0.4.3`, one encode at `lsn` 1 declaring four stages drew
//! completions at `lsn` 2, 3, 4 and 5, every one of them carrying that
//! encode's `memory_id`. A join on `lsn` therefore matches nothing, on every
//! run.

use std::num::NonZeroU64;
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
    /// Memory id returned by ENCODE, including a deduplication hit's existing
    /// id. The key a stage completion is joined on.
    pub memory_id: WireMemoryId,
    /// Log sequence number ENCODE assigned this write — its own WAL position,
    /// and `0` for a deduplication hit, which wrote no record. Provenance for
    /// a report; not the key stage completions are joined on.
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

/// Adapt an ENCODE response into the lifecycle owned by this module.
/// This factory is consumed only through the private stage adapter module.
pub fn lifecycle_from_response(
    memory_id: WireMemoryId,
    lsn: u64,
    text: &str,
    issued_at_unix_nanos: u128,
    returned_at_unix_nanos: u128,
    pending_stages: Vec<StageKind>,
    trace: Option<&brain_db_sdk::wire::types::EncodeTrace>,
) -> MemoryWriteLifecycle {
    MemoryWriteLifecycle::from_response(
        memory_id,
        lsn,
        text,
        issued_at_unix_nanos,
        returned_at_unix_nanos,
        pending_stages,
        trace,
    )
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

    /// Whether at least one declared stage has no observed completion.
    pub fn has_unobserved_pending_stage(&self) -> bool {
        self.unobserved_pending_stage_count() > 0
    }

    /// Count declared stages whose completion has not been observed.
    pub fn unobserved_pending_stage_count(&self) -> usize {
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

/// Turns ingest-time SUBSCRIBE stage-completion observation off. Anything
/// but an explicit negative leaves it on, including an unset variable: a run
/// that is not told otherwise observes its own writes.
pub const ENV_STAGE_SUBSCRIBE: &str = "BRAIN_EVAL_STAGE_SUBSCRIBE";

pub fn pending_in_flight(lifecycles: &[MemoryWriteLifecycle]) -> u64 {
    lifecycles
        .iter()
        .filter(|lifecycle| lifecycle.has_unobserved_pending_stage())
        .count() as u64
}

/// Resume from the earliest unresolved encode. A dropped stream may have
/// delivered a later completion ahead of one that remains outstanding.
pub fn stage_replay_anchor(lifecycles: &[MemoryWriteLifecycle]) -> Option<NonZeroU64> {
    lifecycles
        .iter()
        .filter(|lifecycle| lifecycle.has_unobserved_pending_stage())
        .filter_map(|lifecycle| NonZeroU64::new(lifecycle.lsn))
        .min()
}

pub async fn drain_stage_events(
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
pub async fn drain_stage_events_until_settled(
    subscription: &mut Option<brain_db_sdk::Subscription<BrainStream>>,
    lifecycles: &mut [MemoryWriteLifecycle],
    incomplete: &mut bool,
    deadline: tokio::time::Instant,
) {
    if let Some(receiver) = subscription.as_mut() {
        if wait_for_declared_stages(
            async || receiver.next().await,
            lifecycles,
            incomplete,
            deadline,
        )
        .await
        {
            *subscription = None;
        }
    } else if pending_in_flight(lifecycles) > 0 {
        *incomplete = true;
    }
}

async fn wait_for_declared_stages(
    mut next_event: impl AsyncFnMut() -> Option<brain_db_sdk::Result<SubscriptionEvent>>,
    lifecycles: &mut [MemoryWriteLifecycle],
    incomplete: &mut bool,
    deadline: tokio::time::Instant,
) -> bool {
    let mut progress = StageProgress::new();
    let outstanding_at_entry = pending_in_flight(lifecycles);
    if outstanding_at_entry > 0 {
        tracing::info!(
            writes = lifecycles.len(),
            writes_outstanding = outstanding_at_entry,
            "waiting for declared stage completions"
        );
    }
    let timer = tokio::time::sleep_until(deadline);
    tokio::pin!(timer);
    while pending_in_flight(lifecycles) > 0 {
        let next = tokio::select! {
            biased;
            () = &mut timer => None,
            event = next_event() => Some(event),
        };
        match next {
            Some(Some(Ok(event))) => {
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
            Some(Some(Err(error))) => {
                tracing::warn!(%error, "stage completion subscription dropped");
                *incomplete = true;
                return true;
            }
            Some(None) => {
                tracing::warn!(
                    completions = progress.observed,
                    writes_outstanding = pending_in_flight(lifecycles),
                    elapsed_secs = progress.elapsed_secs(),
                    "stage completion stream closed with declared stages outstanding"
                );
                *incomplete = true;
                return true;
            }
            None => {
                tracing::warn!(
                    completions = progress.observed,
                    writes_outstanding = pending_in_flight(lifecycles),
                    "stage completion deadline reached with declared stages outstanding"
                );
                *incomplete = true;
                break;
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
    false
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
/// Returns whether the event belonged to one of these writes: an event names
/// the `memory_id` whose stage finished, so a completion for any other
/// memory — or for work no write declared — is not this set's business and is
/// dropped.
///
/// A deduplication hit reports the existing memory's id and declares no
/// stages of its own, so several writes in one set can carry one id; the
/// completion is recorded against the first of them.
fn record_stage_event(lifecycles: &mut [MemoryWriteLifecycle], event: &SubscriptionEvent) -> bool {
    let Some(stage_kind) = event.stage_kind else {
        return false;
    };
    let Some(stage_outcome) = event.stage_outcome else {
        return false;
    };
    if let Some(lifecycle) = lifecycles
        .iter_mut()
        .find(|lifecycle| lifecycle.memory_id == event.memory_id && lifecycle.lsn != 0)
    {
        if lifecycle
            .observed_completions
            .iter()
            .any(|completion| completion.stage_kind == stage_kind)
        {
            return false;
        }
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
    use super::{
        record_stage_event, stage_replay_anchor, MemoryStageCompletion, MemoryWriteLifecycle,
        StageProgress,
    };
    use brain_db_sdk::wire::types::{
        EventType, MemoryKindWire, StageKind, StageOutcome, SubscriptionEvent, WireMemoryId,
    };
    use std::time::Duration;

    fn lifecycle(
        memory_id: WireMemoryId,
        lsn: u64,
        pending: Vec<StageKind>,
    ) -> MemoryWriteLifecycle {
        MemoryWriteLifecycle {
            memory_id,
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

    fn stage_completed(
        memory_id: WireMemoryId,
        lsn: u64,
        stage_kind: StageKind,
    ) -> SubscriptionEvent {
        SubscriptionEvent {
            event_type: EventType::StageCompleted,
            memory_id,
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

    #[tokio::test(start_paused = true)]
    async fn ack_stage_wait_records_completion_before_returning() {
        let mut writes = [lifecycle(1, 1, vec![StageKind::Extractor])];
        let mut incomplete = false;
        let mut events = [
            Ok(stage_completed(2, 2, StageKind::Extractor)),
            Ok(stage_completed(1, 3, StageKind::Extractor)),
        ]
        .into_iter();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
        let disconnected = super::wait_for_declared_stages(
            async || events.next(),
            &mut writes,
            &mut incomplete,
            deadline,
        )
        .await;
        assert!(!disconnected);
        assert!(!incomplete);
        assert_eq!(writes[0].unobserved_pending_stage_count(), 0);
        assert_eq!(writes[0].observed_completions.len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn ack_stage_wait_enforces_deadline_despite_unrelated_events() {
        let mut writes = [lifecycle(1, 1, vec![StageKind::Extractor])];
        let mut incomplete = false;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
        let disconnected = super::wait_for_declared_stages(
            async || {
                tokio::time::sleep(Duration::from_millis(100)).await;
                Some(Ok(stage_completed(2, 2, StageKind::Extractor)))
            },
            &mut writes,
            &mut incomplete,
            deadline,
        )
        .await;
        assert_eq!(tokio::time::Instant::now(), deadline);
        assert!(!disconnected);
        assert!(incomplete);
        assert!(writes[0].has_unobserved_pending_stage());
    }

    #[tokio::test(start_paused = true)]
    async fn ack_stage_wait_retains_pending_work_on_stream_failure() {
        let mut writes = [lifecycle(1, 1, vec![StageKind::Extractor])];
        let mut incomplete = false;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
        let disconnected = super::wait_for_declared_stages(
            async || Some(Err(brain_db_sdk::BrainError::Protocol("fixture".into()))),
            &mut writes,
            &mut incomplete,
            deadline,
        )
        .await;
        assert!(disconnected);
        assert!(incomplete);
        assert!(writes[0].has_unobserved_pending_stage());
    }

    /// An event names the memory whose stage finished. A completion for any
    /// other memory — including work no write in this set declared — is not
    /// evidence about these writes and must not be counted as such.
    ///
    /// Every real completion arrives with an `lsn` the write does not carry,
    /// because that `lsn` is the notification record's own WAL position:
    /// measured on `brain-server/0.4.3`, an encode at `lsn` 1 drew its four
    /// completions at `lsn` 2, 3, 4 and 5. So the matching event here is
    /// given a foreign `lsn` deliberately — an `lsn` join recorded nothing
    /// on any run.
    #[test]
    fn a_completion_is_recorded_by_memory_id_not_by_lsn() {
        let mut lifecycles = vec![lifecycle(0xa1, 1, vec![StageKind::Extractor])];
        assert!(
            !record_stage_event(
                &mut lifecycles,
                &stage_completed(0xb2, 2, StageKind::Extractor)
            ),
            "a completion for another memory was recorded against this write"
        );
        assert!(lifecycles[0].has_unobserved_pending_stage());
        assert!(
            record_stage_event(
                &mut lifecycles,
                &stage_completed(0xa1, 2, StageKind::Extractor)
            ),
            "this write's own completion was dropped"
        );
        assert!(!lifecycles[0].has_unobserved_pending_stage());
    }

    /// A deduplication hit reports the existing memory's id and declares no
    /// stages of its own, so two writes in one set can carry one id. The
    /// completion belongs to the write that declared the stage.
    #[test]
    fn a_completion_for_a_deduplicated_id_lands_on_the_declaring_write() {
        let mut lifecycles = vec![
            lifecycle(0xa1, 1, vec![StageKind::Extractor]),
            lifecycle(0xa1, 0, Vec::new()),
        ];
        assert!(record_stage_event(
            &mut lifecycles,
            &stage_completed(0xa1, 2, StageKind::Extractor)
        ));
        assert_eq!(lifecycles[0].observed_completions.len(), 1);
        assert!(lifecycles[1].observed_completions.is_empty());
        assert!(!lifecycles[0].has_unobserved_pending_stage());
    }

    #[test]
    fn replay_anchors_to_the_oldest_unresolved_encode_and_counts_each_stage_once() {
        let mut lifecycles = [
            lifecycle(0xc3, 40, vec![StageKind::Extractor]),
            lifecycle(0xb2, 12, vec![StageKind::Extractor, StageKind::AutoEdge]),
            lifecycle(0xa1, 2, vec![StageKind::Extractor]),
            lifecycle(0xb2, 0, Vec::new()),
        ];
        assert!(record_stage_event(
            &mut lifecycles,
            &stage_completed(0xa1, 5, StageKind::Extractor)
        ));
        let already_seen = stage_completed(0xb2, 45, StageKind::Extractor);
        assert!(record_stage_event(&mut lifecycles, &already_seen));
        assert_eq!(
            stage_replay_anchor(&lifecycles).map(|lsn| lsn.get()),
            Some(12)
        );
        assert!(!record_stage_event(&mut lifecycles, &already_seen));
        assert_eq!(lifecycles[1].observed_completions.len(), 1);
        assert!(lifecycles[1].has_unobserved_pending_stage());
        assert!(record_stage_event(
            &mut lifecycles,
            &stage_completed(0xb2, 28, StageKind::AutoEdge)
        ));
        assert_eq!(lifecycles[1].observed_completions.len(), 2);
        assert_eq!(
            stage_replay_anchor(&lifecycles).map(|lsn| lsn.get()),
            Some(40)
        );
        assert!(lifecycles[2..]
            .iter()
            .all(|write| !write.has_unobserved_pending_stage()));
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
