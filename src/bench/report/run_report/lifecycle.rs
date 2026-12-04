//! Client timestamps and the server stage timeline for one attempted memory.

use serde::{Deserialize, Serialize};

use brain_db_sdk::wire::types::{StageKind, StageOutcome};

/// Durable write timing detail for one attempted memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryLifecycle {
    /// Decimal memory id returned by ENCODE.
    pub memory_id: String,
    /// Log sequence number ENCODE assigned this write; `0` for a
    /// deduplication hit. Provenance only — subscription events are
    /// joined on `memory_id`, because a `StageCompleted` event carries
    /// the WAL position of the stage notification record rather than of
    /// the encode.
    #[serde(default)]
    pub lsn: u64,
    /// Stable hash of the submitted text.
    pub text_sha256: String,
    /// Client issue timestamp, Unix nanoseconds.
    pub issued_at_unix_nanos: u128,
    /// Client response timestamp, Unix nanoseconds.
    pub returned_at_unix_nanos: u128,
    /// Background stages still outstanding when ENCODE acknowledged.
    #[serde(default)]
    pub pending_stages: Vec<StageKind>,
    /// Stage completions observed after acknowledgement.
    #[serde(default)]
    pub observed_completions: Vec<ObservedStageCompletion>,
    /// Arrival time of the last observed pending-stage completion, when all
    /// pending stages were observed.
    #[serde(default)]
    pub fully_written_at_unix_nanos: Option<u128>,
    /// Sum of validate/embed/reserve/persist durations.
    pub synchronous_latency_us: u64,
    /// Sum of asynchronous derivation-stage durations.
    pub async_latency_us: u64,
    /// Client-composed estimate of when async work began, based on durations.
    pub estimated_async_started_at_unix_nanos: u128,
    /// End-to-end server trace duration, when returned.
    #[serde(default)]
    pub total_latency_us: Option<u64>,
    /// Ordered synchronous and asynchronous server stages.
    #[serde(default)]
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
