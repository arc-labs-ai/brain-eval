//! Read side: the per-question record, its retrieved memories, and the
//! server-side query trace captured beside them.

use serde::{Deserialize, Serialize};

use brain_db_sdk::wire::types::{MemoryResult, QueryTraceResponse, RetrieverNameWire};

use crate::bench::core::outcome::QuestionResult;

use super::attribution::{FailStage, FailureAttribution};
use super::graph::MemoryGraph;

/// Everything the read path produced this run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReadReport {
    /// One record per question — the full [`QuestionResult`] plus the full
    /// retrieved memories and a failure attribution.
    #[serde(default)]
    pub per_question: Vec<QuestionRecord>,
    /// Roll-up of per-question failure stages.
    pub failure_attribution: FailureAttribution,
}

/// A per-question record: the summary [`QuestionResult`] plus the full
/// retrieved memories (not just their text) and the attributed fail stage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuestionRecord {
    /// The summary result, flattened so its fields sit at this level.
    #[serde(flatten)]
    pub result: QuestionResult,
    /// The full retrieved memories — every scored field the SDK returned,
    /// not just `.text`.
    #[serde(default)]
    pub retrieved: Vec<RetrievedMemory>,
    /// Which stage lost a non-correct answer, if attributable.
    #[serde(default)]
    pub fail_stage: Option<FailStage>,
    /// The server's per-read plan/execution trace for this question's cue —
    /// the `QUERY_TRACE` output (routing → retrievers → fusion → filter chain,
    /// with per-stage latencies). Captured only when full-trace is on
    /// (`BRAIN_EVAL_FULL_TRACE`); `None` otherwise.
    #[serde(default)]
    pub plan_trace: Option<PlanTrace>,
}

/// A captured server-side query trace.
///
/// The SDK's `QUERY_TRACE` returns the trace as an **opaque text blob** plus a
/// total latency — the server renders routing, each retriever's config, the
/// fusion params, and the filter-chain survivor counts into that text, and
/// does not expose a parsed struct on the wire. So the structured capture
/// here is this thin wrapper: the verbatim trace text (the routing / retriever
/// / fusion / filter detail lives inside it, line by line) plus the numeric
/// total latency the trace response carries separately.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanTrace {
    /// The server's verbatim per-stage trace text.
    pub trace_text: String,
    /// Total server-measured latency for the traced query, ms.
    pub total_latency_ms: f64,
}

impl PlanTrace {
    /// Capture from the SDK's `QUERY_TRACE` response.
    #[must_use]
    pub fn from_wire(r: &QueryTraceResponse) -> Self {
        Self {
            trace_text: r.trace_text.clone(),
            total_latency_ms: r.total_latency_ms,
        }
    }
}

/// A retrieved memory, carrying the scored fields the summary report drops.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievedMemory {
    /// Decimal `WireMemoryId`.
    pub memory_id: String,
    /// Memory text.
    pub text: String,
    /// Cosine similarity of the semantic retriever.
    pub similarity_score: f32,
    /// Post-fusion score.
    pub fused_score: f32,
    /// Cross-encoder rerank score, when rerank ran.
    #[serde(default)]
    pub rerank_score: Option<f32>,
    /// Stored confidence / salience.
    pub confidence: f32,
    /// Retriever families that surfaced this memory.
    #[serde(default)]
    pub contributing_retrievers: Vec<String>,
    /// The extracted typed-graph attached to this memory by recall's graph
    /// enrichment — exactly what the write pipeline produced. Populated only
    /// when full-trace is on (`BRAIN_EVAL_FULL_TRACE`) and the enriched recall
    /// carried a graph for this id; `None` otherwise.
    #[serde(default)]
    pub graph: Option<MemoryGraph>,
}

impl RetrievedMemory {
    /// Project the SDK's `MemoryResult` down to the report shape. Captures the
    /// graph enrichment when the source memory carried one (i.e. the recall
    /// was issued with `include_graph`).
    #[must_use]
    pub fn from_wire(m: &MemoryResult) -> Self {
        Self {
            memory_id: m.memory_id.to_string(),
            text: m.text.clone(),
            similarity_score: m.similarity_score,
            fused_score: m.fused_score,
            rerank_score: m.rerank_score,
            confidence: m.confidence,
            contributing_retrievers: m
                .contributing_retrievers
                .iter()
                .map(|r| retriever_name(*r).to_owned())
                .collect(),
            graph: m.graph.as_ref().map(MemoryGraph::from_wire),
        }
    }
}

/// Map a wire retriever family to its lower-case name, preserving newer
/// unrecognised values as `unknown` rather than assigning a known family.
fn retriever_name(r: RetrieverNameWire) -> &'static str {
    match r {
        RetrieverNameWire::Semantic => "semantic",
        RetrieverNameWire::Lexical => "lexical",
        RetrieverNameWire::Graph => "graph",
        RetrieverNameWire::Unknown => "unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::{PlanTrace, QuestionRecord, RetrievedMemory};
    use crate::bench::report::run_report::{
        GraphEntityView, GraphRelationView, GraphStatementView, MemoryGraph,
    };

    #[test]
    fn question_record_with_trace_and_graph_round_trips() {
        use crate::bench::core::instance::QuestionType;
        use crate::bench::core::outcome::{AnswerKind, QuestionResult, Verdict};

        let graph = MemoryGraph {
            entities: vec![GraphEntityView {
                name: "Alice Johnson".to_owned(),
                type_qname: "brain:Person".to_owned(),
            }],
            statements: vec![GraphStatementView {
                subject: "Alice Johnson".to_owned(),
                predicate: "worksAt".to_owned(),
                object: "Acme Corporation".to_owned(),
                confidence: 0.91,
            }],
            relations: vec![GraphRelationView {
                subject: "Alice Johnson".to_owned(),
                predicate: "employedBy".to_owned(),
                object: "Acme Corporation".to_owned(),
            }],
        };
        let record = QuestionRecord {
            result: QuestionResult {
                question_id: "q1".to_owned(),
                dataset_category: None,
                question_type: QuestionType::SingleHop,
                question: "Where does Alice work?".to_owned(),
                ground_truth: "Acme Corporation".to_owned(),
                system_answer: "Acme Corporation".to_owned(),
                answer_kind: AnswerKind::Single,
                verdict: Verdict::Correct,
                score: 1.0,
                write_latency_ms: 12,
                read_latency_ms: 3,
                tokens_write: 0,
                tokens_read: 0,
                synth_tokens: None,
                memories_retrieved: 1,
                retrieved_memory_contents: vec!["Alice works at Acme".to_owned()],
                judge_reasoning: String::new(),
                context_supported: Some(true),
                context_support_reasoning: String::new(),
                ingestion_failed: false,
                retrieval_failed: false,
                write_attempted: 1,
                write_stored: 1,
                write_deduplicated: 0,
            },
            retrieved: vec![RetrievedMemory {
                memory_id: "42".to_owned(),
                text: "Alice works at Acme".to_owned(),
                similarity_score: 0.8,
                fused_score: 0.7,
                rerank_score: Some(0.6),
                confidence: 0.9,
                contributing_retrievers: vec!["semantic".to_owned()],
                graph: Some(graph.clone()),
            }],
            fail_stage: None,
            plan_trace: Some(PlanTrace {
                trace_text: "route: semantic+lexical+graph\nfusion: rrf k=60".to_owned(),
                total_latency_ms: 4.2,
            }),
        };

        let json = serde_json::to_string(&record).expect("serialize");
        assert!(json.contains(r#""score":1.0"#));
        let back: QuestionRecord = serde_json::from_str(&json).expect("deserialize");
        assert!((back.result.score - 1.0).abs() < f64::EPSILON);

        let string_score = json.replace(r#""score":1.0"#, r#""score":"1.0""#);
        assert!(serde_json::from_str::<QuestionRecord>(&string_score).is_err());
        let overflowing_score = json.replace(r#""score":1.0"#, r#""score":1e400"#);
        assert!(serde_json::from_str::<QuestionRecord>(&overflowing_score).is_err());

        let pt = back.plan_trace.expect("plan_trace preserved");
        assert!(pt.trace_text.contains("fusion: rrf"));
        assert!((pt.total_latency_ms - 4.2).abs() < 1e-9);

        let g = back.retrieved[0].graph.as_ref().expect("graph preserved");
        assert_eq!(g.entities[0].name, "Alice Johnson");
        assert_eq!(g.statements[0].predicate, "worksAt");
        assert!((g.statements[0].confidence - 0.91).abs() < 1e-6);
        assert_eq!(g.relations[0].object, "Acme Corporation");
    }

    #[test]
    fn unknown_retriever_survives_wire_projection_and_json() {
        use brain_db_sdk::wire::types::{MemoryKindWire, MemoryResult, RetrieverNameWire};

        let wire = MemoryResult {
            memory_id: 42,
            text: "retained memory".into(),
            similarity_score: 0.5,
            confidence: 0.75,
            salience: 0.5,
            kind: MemoryKindWire::Episodic,
            space_id: [0; 16],
            session_id: 0,
            created_at_unix_nanos: 0,
            last_accessed_at_unix_nanos: 0,
            edges: None,
            contributing_retrievers: vec![
                RetrieverNameWire::from_raw(254),
                RetrieverNameWire::Semantic,
            ],
            fused_score: 0.5,
            rerank_score: None,
            salience_initial: 0.5,
            access_count: 0,
            lsn: 0,
            flags: 0,
            consolidated_at_unix_nanos: None,
            occurred_at_unix_nanos: None,
            edges_out_count: 0,
            edges_in_count: 0,
            graph: None,
        };
        let projected = RetrievedMemory::from_wire(&wire);
        let json = serde_json::to_value(&projected).unwrap();
        assert_eq!(
            json["contributing_retrievers"],
            serde_json::json!(["unknown", "semantic"])
        );
        assert_eq!(json["memory_id"], "42");
        assert!(json["rerank_score"].is_null());
        let restored: RetrievedMemory = serde_json::from_value(json).unwrap();
        assert_eq!(restored.contributing_retrievers, ["unknown", "semantic"]);
    }
}
