//! Client timestamps and the server stage timeline for one attempted memory.

use serde::{Deserialize, Serialize};

use brain_db_sdk::wire::types::{LifecycleObligation, LifecycleStage, LifecycleState, StageKind};

use crate::client::harness::StageOutcome;

/// Durable write timing detail for one attempted memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryLifecycle {
    /// Decimal memory id returned by ENCODE.
    pub memory_id: String,
    /// ENCODE position used to join lifecycle events, or zero for a deduplicated ACK.
    pub lsn: u64,
    /// Stable hash of the submitted text.
    pub text_sha256: String,
    /// Client issue timestamp, Unix nanoseconds.
    pub issued_at_unix_nanos: u128,
    /// Client response timestamp, Unix nanoseconds.
    pub returned_at_unix_nanos: u128,
    /// Background stages still outstanding when ENCODE acknowledged.
    pub pending_stages: Vec<StageKind>,
    /// Stage completions observed after acknowledgement.
    pub observed_completions: Vec<ObservedStageCompletion>,
    /// Typed journal transitions with client observation times.
    pub journal: Vec<crate::client::harness::ObservedLifecycleEvent>,
    /// Observation time of the Settled terminal, or receipt time for a deduplicated ACK.
    pub fully_written_at_unix_nanos: Option<u128>,
    /// Sum of validate/embed/reserve/persist durations.
    pub synchronous_latency_us: u64,
    /// Sum of asynchronous derivation-stage durations.
    pub async_latency_us: u64,
    /// Client-composed estimate of when async work began, based on durations.
    pub estimated_async_started_at_unix_nanos: u128,
    /// End-to-end server trace duration, when returned.
    pub total_latency_us: Option<u64>,
    /// Ordered synchronous and asynchronous server stages.
    pub stages: Vec<MemoryLifecycleStage>,
}

/// One stage completion received from SUBSCRIBE.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservedStageCompletion {
    /// Completed background stage.
    pub stage_kind: StageKind,
    /// Server completion outcome.
    pub outcome: StageOutcome,
    /// Client wall-clock arrival timestamp, Unix nanoseconds.
    pub observed_at_unix_nanos: u128,
}

/// One stage in a memory's ordered encode timeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryLifecycleStage {
    /// Stage name.
    pub name: String,
    /// Stage status (`ok`, `failed`, `timeout`, or `skipped`).
    pub status: String,
    /// Server-reported duration.
    pub latency_us: u64,
}

impl MemoryLifecycleStage {
    /// Whether the stage contributes to the synchronous encode subtotal.
    pub fn is_synchronous(name: &str) -> bool {
        matches!(name, "validate" | "embed" | "reserve" | "persist")
    }

    /// A timeout has no observed completion duration.
    pub fn measured_latency_us(&self) -> Option<u64> {
        (self.status != "timeout").then_some(self.latency_us)
    }
}

/// How a background stage obligation ended in the write's journal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackgroundStageEnd {
    /// The stage completed its work.
    Completed,
    /// The stage had nothing to do.
    Skipped,
    /// The stage failed; the write does not settle in this attempt.
    Failed,
}

/// One background stage obligation of a write, from the moment the client
/// first saw it in the journal to the moment the client saw it end.
///
/// Both instants are client observation times of SUBSCRIBE events, so the
/// latency includes queueing and the stream's delivery batching; it is the
/// write's wait for the stage, not the stage's service time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackgroundStage {
    /// The stage.
    pub stage: LifecycleStage,
    /// Microseconds from the obligation's first observation (or the ENCODE
    /// acknowledgement, when its queueing was not observed) to its end.
    pub latency_us: u64,
    /// How it ended.
    pub end: BackgroundStageEnd,
    /// Items the stage reported writing; zero unless it completed.
    pub items: u64,
}

impl BackgroundStage {
    /// The stage's report name.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self.stage {
            LifecycleStage::Extraction => "extraction",
            LifecycleStage::EntityResolution => "entity_resolution",
            LifecycleStage::StatementIndexing => "statement_indexing",
            LifecycleStage::LexicalPublication => "lexical_publication",
            LifecycleStage::StatementVectors => "statement_vectors",
            LifecycleStage::AutoEdges => "auto_edges",
            LifecycleStage::TemporalEdges => "temporal_edges",
            LifecycleStage::Embedding => "embedding",
        }
    }
}

impl MemoryLifecycle {
    /// Every background stage obligation the journal shows ending, in the
    /// order they ended. An obligation still open when the journal stops is
    /// not a sample; a stage failure ends every open obligation of that stage.
    #[must_use]
    pub fn background_stages(&self) -> Vec<BackgroundStage> {
        let mut open: Vec<(LifecycleObligation, u128)> = Vec::new();
        let mut ended = Vec::new();
        let start_of = |open: &mut Vec<(LifecycleObligation, u128)>,
                        obligation: LifecycleObligation| {
            open.iter()
                .position(|(known, _)| *known == obligation)
                .map_or(self.returned_at_unix_nanos, |at| open.remove(at).1)
        };
        let latency_us = |start: u128, end: u128| {
            u64::try_from(end.saturating_sub(start) / 1_000).unwrap_or(u64::MAX)
        };
        for entry in &self.journal {
            let at = entry.observed_at_unix_nanos;
            match entry.event.state {
                LifecycleState::Queued { obligation } | LifecycleState::Started { obligation } => {
                    if !open.iter().any(|(known, _)| *known == obligation) {
                        open.push((obligation, at));
                    }
                }
                LifecycleState::Replaced {
                    obligation,
                    replacement,
                } => {
                    let start = start_of(&mut open, obligation);
                    open.push((replacement, start));
                }
                LifecycleState::Completed {
                    obligation, count, ..
                } => ended.push(BackgroundStage {
                    stage: obligation.stage,
                    latency_us: latency_us(start_of(&mut open, obligation), at),
                    end: BackgroundStageEnd::Completed,
                    items: count,
                }),
                LifecycleState::Skipped { obligation } => ended.push(BackgroundStage {
                    stage: obligation.stage,
                    latency_us: latency_us(start_of(&mut open, obligation), at),
                    end: BackgroundStageEnd::Skipped,
                    items: 0,
                }),
                LifecycleState::Failed { stage, .. } => {
                    let failed: Vec<u128> = open
                        .iter()
                        .filter(|(obligation, _)| obligation.stage == stage)
                        .map(|(_, start)| *start)
                        .collect();
                    open.retain(|(obligation, _)| obligation.stage != stage);
                    let starts = if failed.is_empty() {
                        vec![self.returned_at_unix_nanos]
                    } else {
                        failed
                    };
                    ended.extend(starts.into_iter().map(|start| BackgroundStage {
                        stage,
                        latency_us: latency_us(start, at),
                        end: BackgroundStageEnd::Failed,
                        items: 0,
                    }));
                }
                _ => {}
            }
        }
        ended
    }
}

#[cfg(test)]
mod background_stage_tests {
    use brain_db_sdk::wire::types::{
        LifecycleEvent, LifecycleFailureCause, LifecycleObligation, LifecycleStage, LifecycleState,
        SubscriptionCursor,
    };

    use super::{BackgroundStageEnd, MemoryLifecycle};
    use crate::client::harness::ObservedLifecycleEvent;

    const MS: u128 = 1_000_000;

    fn obligation(stage: LifecycleStage, token: u64) -> LifecycleObligation {
        LifecycleObligation {
            stage,
            item: [0; 16],
            token,
        }
    }

    fn lifecycle(events: &[(u128, LifecycleState)]) -> MemoryLifecycle {
        MemoryLifecycle {
            memory_id: "1".into(),
            lsn: 9,
            text_sha256: String::new(),
            issued_at_unix_nanos: 0,
            returned_at_unix_nanos: 2 * MS,
            pending_stages: Vec::new(),
            observed_completions: Vec::new(),
            journal: (1..)
                .zip(events)
                .map(|(position, (at_ms, state))| ObservedLifecycleEvent {
                    event: LifecycleEvent {
                        cursor: SubscriptionCursor {
                            generation: [0; 16],
                            position,
                        },
                        memory_id: None,
                        write_lsn: 9,
                        member: 0,
                        attempt: 0,
                        state: *state,
                    },
                    observed_at_unix_nanos: at_ms * MS,
                })
                .collect(),
            fully_written_at_unix_nanos: None,
            synchronous_latency_us: 0,
            async_latency_us: 0,
            estimated_async_started_at_unix_nanos: 0,
            total_latency_us: None,
            stages: Vec::new(),
        }
    }

    /// A background stage is timed from when its obligation was queued to
    /// when it ended, and carries the items it reported writing — the
    /// statement vectors a write embedded among them.
    #[test]
    fn a_background_stage_is_timed_from_its_queueing_to_its_end() {
        let vectors = |token| obligation(LifecycleStage::StatementVectors, token);
        let embedding = obligation(LifecycleStage::Embedding, 1);
        let stages = lifecycle(&[
            (
                3,
                LifecycleState::Queued {
                    obligation: embedding,
                },
            ),
            (
                10,
                LifecycleState::Queued {
                    obligation: vectors(0),
                },
            ),
            (
                10,
                LifecycleState::Queued {
                    obligation: vectors(1),
                },
            ),
            (
                40,
                LifecycleState::Started {
                    obligation: embedding,
                },
            ),
            (
                50,
                LifecycleState::Completed {
                    obligation: embedding,
                    count: 1,
                    extracted: None,
                },
            ),
            (
                70,
                LifecycleState::Completed {
                    obligation: vectors(1),
                    count: 1,
                    extracted: None,
                },
            ),
            (
                90,
                LifecycleState::Skipped {
                    obligation: vectors(0),
                },
            ),
            (95, LifecycleState::Settled),
        ])
        .background_stages();
        let summary: Vec<_> = stages
            .iter()
            .map(|stage| (stage.name(), stage.latency_us, stage.end, stage.items))
            .collect();
        assert_eq!(
            summary,
            [
                ("embedding", 47_000, BackgroundStageEnd::Completed, 1),
                (
                    "statement_vectors",
                    60_000,
                    BackgroundStageEnd::Completed,
                    1
                ),
                ("statement_vectors", 80_000, BackgroundStageEnd::Skipped, 0),
            ]
        );
    }

    /// A stage whose queueing was never observed is timed from the
    /// acknowledgement; a stage failure ends every open obligation of that
    /// stage; an obligation still open is not a sample.
    #[test]
    fn unobserved_queueing_failures_and_open_obligations_are_accounted_for() {
        let extraction = obligation(LifecycleStage::Extraction, 1);
        let stages = lifecycle(&[
            (
                12,
                LifecycleState::Completed {
                    obligation: obligation(LifecycleStage::Embedding, 1),
                    count: 1,
                    extracted: None,
                },
            ),
            (
                20,
                LifecycleState::Queued {
                    obligation: extraction,
                },
            ),
            (
                20,
                LifecycleState::Queued {
                    obligation: obligation(LifecycleStage::AutoEdges, 1),
                },
            ),
            (
                30,
                LifecycleState::Failed {
                    stage: LifecycleStage::Extraction,
                    cause: LifecycleFailureCause::RetryExhausted,
                },
            ),
        ])
        .background_stages();
        let summary: Vec<_> = stages
            .iter()
            .map(|stage| (stage.name(), stage.latency_us, stage.end))
            .collect();
        assert_eq!(
            summary,
            [
                ("embedding", 10_000, BackgroundStageEnd::Completed),
                ("extraction", 10_000, BackgroundStageEnd::Failed),
            ]
        );
    }
}
