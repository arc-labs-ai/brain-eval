//! The server-reported write lifecycle of one encode, and the SUBSCRIBE
//! stream the background stage completions arrive on.

use std::time::Duration;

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

pub(super) async fn drain_stage_events_until_settled(
    subscription: &mut Option<brain_db_sdk::Subscription<BrainStream>>,
    lifecycles: &mut [MemoryWriteLifecycle],
    incomplete: &mut bool,
) {
    const COMPLETION_WAIT: Duration = Duration::from_secs(30);
    while pending_in_flight(lifecycles) > 0 && subscription.is_some() {
        let next = {
            let Some(subscription_ref) = subscription.as_mut() else {
                break;
            };
            tokio::time::timeout(COMPLETION_WAIT, subscription_ref.next()).await
        };
        match next {
            Ok(Some(Ok(event))) => {
                if event.event_type == EventType::StageCompleted {
                    record_stage_event(lifecycles, &event);
                }
            }
            Ok(Some(Err(error))) => {
                tracing::warn!(%error, "stage completion subscription dropped");
                *incomplete = true;
                *subscription = None;
            }
            Ok(None) | Err(_) => {
                *incomplete = true;
                *subscription = None;
            }
        }
    }
    if pending_in_flight(lifecycles) > 0 {
        *incomplete = true;
    }
}

fn record_stage_event(lifecycles: &mut [MemoryWriteLifecycle], event: &SubscriptionEvent) {
    let Some(stage_kind) = event.stage_kind else {
        return;
    };
    let Some(stage_outcome) = event.stage_outcome else {
        return;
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
    }
}

fn stable_text_hash(text: &str) -> String {
    let digest = Sha256::digest(text.as_bytes());
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::{MemoryStageCompletion, MemoryWriteLifecycle};
    use brain_db_sdk::wire::types::{StageKind, StageOutcome};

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
