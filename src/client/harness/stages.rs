//! ENCODE receipts and their exact-space lifecycle journal observations.

use brain_db_sdk::transport::BrainStream;
use brain_db_sdk::wire::types::{
    EncodeTraceStageStatus, LifecycleEvent, LifecycleStage, LifecycleState, StageKind,
    SubscriptionCursor, SubscriptionJournalEvent, WireMemoryId,
};
use sha2::{Digest, Sha256};

use super::wall_clock_nanos;

/// Client-visible lifecycle for one encode, including the server's ordered stage timeline.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MemoryWriteLifecycle {
    /// Memory id returned by ENCODE, including a deduplication hit's existing id.
    pub memory_id: WireMemoryId,
    /// ENCODE position used to join journal events, or zero for a deduplicated ACK.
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
    /// Typed lifecycle transitions and their observation times, in journal order.
    pub journal: Vec<ObservedLifecycleEvent>,
}

/// A journal transition and the client wall-clock time it arrived.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ObservedLifecycleEvent {
    /// Exact-space lifecycle record.
    pub event: LifecycleEvent,
    /// Client wall-clock arrival time, in Unix nanoseconds.
    pub observed_at_unix_nanos: u128,
}

/// How one background stage of a write ended, read from its lifecycle
/// verdict: `Completed` is `Ok`, `Skipped` is `Empty`, `Failed` is `Failed`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageOutcome {
    /// The stage completed.
    Ok,
    /// The stage had nothing to do for this write.
    Empty,
    /// The stage failed.
    Failed,
}

/// A background stage completion observed on the subscription stream.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MemoryStageCompletion {
    /// Stage reported by the server.
    pub stage_kind: StageKind,
    /// Server outcome label.
    pub outcome: StageOutcome,
    /// Client wall-clock arrival timestamp, Unix nanoseconds.
    pub observed_at_unix_nanos: u128,
}

/// One ordered stage from an encode trace.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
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
            journal: Vec::new(),
        }
    }

    /// Terminal evidence for the ENCODE position, if observed.
    pub fn terminal(&self) -> Option<&ObservedLifecycleEvent> {
        self.journal.last().filter(|entry| {
            matches!(
                entry.event.state,
                LifecycleState::Settled | LifecycleState::Failed { .. }
            )
        })
    }

    /// Milliseconds from issuing the ENCODE to receiving its acknowledgement.
    pub fn ack_latency_ms(&self) -> u64 {
        nanos_to_ms(
            self.returned_at_unix_nanos
                .saturating_sub(self.issued_at_unix_nanos),
        )
    }

    /// Milliseconds from issuing the ENCODE to observing it settled. `None`
    /// for a deduplicated ACK, which writes nothing, and for a write whose
    /// settlement was not observed or that failed.
    pub fn settle_latency_ms(&self) -> Option<u64> {
        if self.lsn == 0 {
            return None;
        }
        self.terminal()
            .filter(|entry| entry.event.state == LifecycleState::Settled)
            .map(|entry| {
                nanos_to_ms(
                    entry
                        .observed_at_unix_nanos
                        .saturating_sub(self.issued_at_unix_nanos),
                )
            })
    }

    /// Deduplicated ACKs introduce no journal write.
    pub fn is_settled(&self) -> bool {
        self.lsn == 0
            || self
                .terminal()
                .is_some_and(|entry| entry.event.state == LifecycleState::Settled)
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

pub enum JournalEvent {
    Lifecycle(LifecycleEvent),
    Lagged(SubscriptionCursor),
    Other,
    Closed,
}

pub async fn next_stage_event(
    subscription: &mut brain_db_sdk::Subscription<BrainStream>,
) -> JournalEvent {
    match subscription.next().await {
        Some(Ok(event)) => match event.journal.map(|journal| *journal) {
            Some(SubscriptionJournalEvent::Lifecycle(event)) => JournalEvent::Lifecycle(event),
            Some(SubscriptionJournalEvent::Lagged(lag)) => JournalEvent::Lagged(lag.cursor),
            // Lost live business events. This waiter reads lifecycle events,
            // which come from the journal, and the journal lost nothing: the
            // notice is no settlement evidence and needs no resume.
            Some(
                SubscriptionJournalEvent::LiveLagged(_)
                | SubscriptionJournalEvent::Superseded(_)
                | SubscriptionJournalEvent::Forgotten(_)
                | SubscriptionJournalEvent::Restored(_),
            )
            | None => JournalEvent::Other,
        },
        Some(Err(error)) => {
            tracing::warn!(%error, "write lifecycle subscription failed");
            JournalEvent::Closed
        }
        None => JournalEvent::Closed,
    }
}

/// Returns true when this event resolves the write.
pub fn record_stage_event(write: &mut MemoryWriteLifecycle, event: LifecycleEvent) -> bool {
    if write.terminal().is_some()
        || write
            .journal
            .last()
            .is_some_and(|last| last.event.cursor.position >= event.cursor.position)
    {
        return false;
    }
    let observed_at_unix_nanos = wall_clock_nanos();
    let completion = match event.state {
        LifecycleState::Completed { obligation, .. } => Some((obligation.stage, StageOutcome::Ok)),
        LifecycleState::Skipped { obligation } => Some((obligation.stage, StageOutcome::Empty)),
        LifecycleState::Failed { stage, .. } => Some((stage, StageOutcome::Failed)),
        _ => None,
    };
    if let Some((stage, outcome)) = completion {
        let stage_kind = match stage {
            LifecycleStage::Extraction => Some(StageKind::Extractor),
            LifecycleStage::AutoEdges => Some(StageKind::AutoEdge),
            LifecycleStage::TemporalEdges => Some(StageKind::TemporalEdge),
            LifecycleStage::Embedding => Some(StageKind::Embedding),
            _ => None,
        };
        if let Some(stage_kind) = stage_kind {
            write.observed_completions.push(MemoryStageCompletion {
                stage_kind,
                outcome,
                observed_at_unix_nanos,
            });
        }
    }
    write.journal.push(ObservedLifecycleEvent {
        event,
        observed_at_unix_nanos,
    });
    matches!(
        event.state,
        LifecycleState::Settled | LifecycleState::Failed { .. }
    )
}

fn stable_text_hash(text: &str) -> String {
    let digest = Sha256::digest(text.as_bytes());
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn nanos_to_ms(nanos: u128) -> u64 {
    u64::try_from(nanos / 1_000_000).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod stage_outcome_contract;

#[cfg(test)]
mod tests {
    use super::*;
    use brain_db_sdk::wire::types::{LifecycleFailureCause, LifecycleObligation};

    fn write(lsn: u64) -> MemoryWriteLifecycle {
        lifecycle_from_response(1, lsn, "test", 0, 0, vec![StageKind::Extractor], None)
    }

    fn event(write_lsn: u64, position: u64, state: LifecycleState) -> LifecycleEvent {
        LifecycleEvent {
            cursor: SubscriptionCursor {
                generation: [0; 16],
                position,
            },
            memory_id: None,
            write_lsn,
            member: 0,
            attempt: 0,
            state,
        }
    }

    #[test]
    fn stage_completion_and_terminal_settlement_belong_to_the_write_lsn() {
        let mut writes = [write(40), write(41), write(0)];
        let obligation = LifecycleObligation {
            stage: LifecycleStage::Extraction,
            item: [0; 16],
            token: 1,
        };
        assert!(!record_stage_event(
            &mut writes[1],
            event(41, 2, LifecycleState::Started { obligation })
        ));
        let completed = event(
            41,
            3,
            LifecycleState::Completed {
                obligation,
                count: 1,
                extracted: None,
            },
        );
        assert!(!record_stage_event(&mut writes[1], completed));
        assert!(!record_stage_event(&mut writes[1], completed));
        assert_eq!(writes[1].observed_completions.len(), 1);
        assert!(record_stage_event(
            &mut writes[0],
            event(40, 4, LifecycleState::Settled)
        ));
        assert!(record_stage_event(
            &mut writes[1],
            event(41, 5, LifecycleState::Settled)
        ));
        assert!(writes.iter().all(MemoryWriteLifecycle::is_settled));
    }

    #[test]
    fn every_stage_the_ack_names_pending_is_observed_by_its_terminal_event() {
        let mut write = lifecycle_from_response(
            1,
            43,
            "test",
            0,
            0,
            vec![
                StageKind::Embedding,
                StageKind::AutoEdge,
                StageKind::TemporalEdge,
                StageKind::Extractor,
            ],
            None,
        );
        let obligation = |stage| LifecycleObligation {
            stage,
            item: [0; 16],
            token: 1,
        };
        let completed = |stage| LifecycleState::Completed {
            obligation: obligation(stage),
            count: 1,
            extracted: None,
        };
        let states = [
            completed(LifecycleStage::Embedding),
            completed(LifecycleStage::AutoEdges),
            LifecycleState::Skipped {
                obligation: obligation(LifecycleStage::TemporalEdges),
            },
            completed(LifecycleStage::Extraction),
        ];
        for (position, state) in (1..).zip(states) {
            assert!(!record_stage_event(&mut write, event(43, position, state)));
        }
        assert_eq!(
            write.unobserved_pending_stage_count(),
            0,
            "{:?}",
            write.observed_completions
        );
        let skipped = write
            .observed_completions
            .iter()
            .find(|completion| completion.stage_kind == StageKind::TemporalEdge)
            .expect("a skipped stage is observed");
        assert_eq!(skipped.outcome, StageOutcome::Empty);
    }

    #[test]
    fn an_unended_embedding_stays_unobserved() {
        let mut write =
            lifecycle_from_response(1, 44, "test", 0, 0, vec![StageKind::Embedding], None);
        let started = LifecycleState::Started {
            obligation: LifecycleObligation {
                stage: LifecycleStage::Embedding,
                item: [0; 16],
                token: 1,
            },
        };
        assert!(!record_stage_event(&mut write, event(44, 1, started)));
        assert_eq!(write.unobserved_pending_stage_count(), 1);
    }

    #[test]
    fn failed_terminal_keeps_stage_and_cause() {
        let mut write = write(42);
        let failed = LifecycleState::Failed {
            stage: LifecycleStage::LexicalPublication,
            cause: LifecycleFailureCause::PublicationFailed,
        };
        assert!(record_stage_event(&mut write, event(42, 1, failed)));
        assert_eq!(write.terminal().unwrap().event.state, failed);
        assert!(!write.is_settled());
    }

    fn timed(lsn: u64, issued_ms: u128, acked_ms: u128) -> MemoryWriteLifecycle {
        lifecycle_from_response(
            1,
            lsn,
            "test",
            issued_ms * 1_000_000,
            acked_ms * 1_000_000,
            Vec::new(),
            None,
        )
    }

    fn observed(write: &mut MemoryWriteLifecycle, state: LifecycleState, at_ms: u128) {
        write.journal.push(ObservedLifecycleEvent {
            event: event(write.lsn, 1, state),
            observed_at_unix_nanos: at_ms * 1_000_000,
        });
    }

    /// A write's acknowledgement and its settlement are timed separately,
    /// both from the moment the ENCODE was issued.
    #[test]
    fn a_write_is_timed_to_its_ack_and_separately_to_its_settlement() {
        let mut write = timed(7, 1_000, 1_012);
        assert_eq!(write.ack_latency_ms(), 12);
        assert_eq!(write.settle_latency_ms(), None);
        observed(&mut write, LifecycleState::Settled, 3_500);
        assert_eq!(write.settle_latency_ms(), Some(2_500));
    }

    /// A deduplicated acknowledgement writes nothing to settle, and a failed
    /// write never settled.
    #[test]
    fn deduplicated_and_failed_writes_have_no_settle_latency() {
        let deduplicated = timed(0, 0, 3);
        assert_eq!(deduplicated.ack_latency_ms(), 3);
        assert_eq!(deduplicated.settle_latency_ms(), None);
        let mut failed = timed(9, 0, 3);
        observed(
            &mut failed,
            LifecycleState::Failed {
                stage: LifecycleStage::LexicalPublication,
                cause: LifecycleFailureCause::PublicationFailed,
            },
            50,
        );
        assert_eq!(failed.settle_latency_ms(), None);
    }
}
