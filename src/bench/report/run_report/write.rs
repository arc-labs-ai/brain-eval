//! Write side: the aggregate write report and the per-conversation ledger.

use serde::{Deserialize, Serialize};

use crate::bench::score::metrics::WriteQualityMetrics;
use crate::bench::score::stats::StageLatencyStats;

use super::extraction::ExtractionHealth;
use super::graph::MemoryExtraction;
use super::lifecycle::MemoryLifecycle;
use super::DrainBarrierStats;

/// Everything the write path produced this run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WriteReport {
    /// Aggregate encode-quality summary (accepted / merged / discarded).
    pub summary: WriteQualityMetrics,
    /// One row per ingested conversation.
    #[serde(default)]
    pub conversations: Vec<ConversationWrite>,
    /// Server-side extraction health, when a metrics endpoint was reachable.
    #[serde(default)]
    pub extraction: Option<ExtractionHealth>,
    /// The final drain-barrier plateau, when the run waited on one.
    #[serde(default)]
    pub drain: Option<DrainBarrierStats>,
    /// Per-stage latency distributions across encode traces in this run.
    #[serde(default)]
    pub stage_latency: Vec<StageLatencyStats>,
}

/// Per-conversation write ledger.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationWrite {
    /// Conversation grouping key (or the question id for singletons).
    pub conversation_id: String,
    /// The space id this conversation was ingested under (hyphenated uuid).
    pub space_id: String,
    /// Total ingest latency for the conversation, ms.
    pub write_latency_ms: u64,
    /// ENCODE attempts (user turns processed).
    pub attempted: u64,
    /// ENCODEs that produced a fresh memory.
    pub stored: u64,
    /// ENCODEs that hit the fingerprint dedupe path.
    pub deduplicated: u64,
    /// Ids of the fresh memories (decimal `WireMemoryId`), previously
    /// discarded after counting.
    #[serde(default)]
    pub stored_memory_ids: Vec<String>,
    /// Conversation-wide graph export from `GRAPH_FETCH`, when capture was
    /// enabled and completed successfully. This is not per-stored-memory
    /// detail; at most one export is recorded for the conversation.
    #[serde(default)]
    pub memory_extractions: Vec<MemoryExtraction>,
    /// Whether the conversation-wide `GRAPH_FETCH` capture completed.
    #[serde(default)]
    pub extraction_capture_complete: bool,
    /// Error from the conversation-wide `GRAPH_FETCH` capture, if any.
    #[serde(default)]
    pub extraction_capture_error: Option<String>,
    /// Client timestamps and server stage timeline for every attempted memory.
    #[serde(default)]
    pub memory_lifecycles: Vec<MemoryLifecycle>,
    /// Whether the completion stream was unavailable or ended before all
    /// pending stages could be reconciled.
    #[serde(default)]
    pub completion_observation_incomplete: bool,
    /// Pending stages reported by ENCODE acknowledgements.
    #[serde(default)]
    pub pending_stage_count: usize,
    /// Pending stages for which no matching completion was observed.
    #[serde(default)]
    pub unobserved_pending_stage_count: usize,
    /// `true` if any session in this conversation failed to ingest.
    pub ingest_failed: bool,
}

#[cfg(test)]
mod tests {
    use super::ConversationWrite;
    use crate::bench::report::run_report::{GraphEntityView, MemoryExtraction, MemoryGraph};

    #[test]
    fn conversation_write_carries_per_memory_extraction() {
        let cw = ConversationWrite {
            conversation_id: "c1".to_owned(),
            space_id: "space".to_owned(),
            write_latency_ms: 5,
            attempted: 2,
            stored: 2,
            deduplicated: 0,
            stored_memory_ids: vec!["1".to_owned(), "2".to_owned()],
            memory_extractions: vec![MemoryExtraction {
                memory_id: "1".to_owned(),
                graph: MemoryGraph {
                    entities: vec![GraphEntityView {
                        name: "Acme".to_owned(),
                        type_qname: "brain:Org".to_owned(),
                    }],
                    statements: Vec::new(),
                    relations: Vec::new(),
                },
            }],
            extraction_capture_complete: true,
            extraction_capture_error: None,
            memory_lifecycles: Vec::new(),
            completion_observation_incomplete: false,
            pending_stage_count: 0,
            unobserved_pending_stage_count: 0,
            ingest_failed: false,
        };
        let json = serde_json::to_string(&cw).expect("serialize");
        let back: ConversationWrite = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.memory_extractions.len(), 1);
        assert_eq!(back.memory_extractions[0].memory_id, "1");
        assert_eq!(back.memory_extractions[0].graph.entities[0].name, "Acme");
    }

    #[test]
    fn v1_json_without_new_fields_still_deserializes() {
        // A v1 record has neither plan_trace, retrieved[].graph, nor
        // memory_extractions — the new fields must default cleanly.
        let v1 = r#"{
            "conversation_id": "c1", "space_id": "a", "write_latency_ms": 1,
            "attempted": 1, "stored": 1, "deduplicated": 0,
            "stored_memory_ids": ["1"], "ingest_failed": false
        }"#;
        let cw: ConversationWrite = serde_json::from_str(v1).expect("v1 deserialize");
        assert!(cw.memory_extractions.is_empty());
        assert!(!cw.extraction_capture_complete);
        assert_eq!(cw.extraction_capture_error, None);
    }
}
