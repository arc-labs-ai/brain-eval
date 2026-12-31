//! Read side: the per-question record, its retrieved memories, and the
//! server-side query trace captured beside them.

use serde::{Deserialize, Serialize};

use brain_db_sdk::wire::types::{
    Attachment, CheckedAnswerWire, CreatedAt, ExchangeMember, HitClaim, MemoryResult, Paths,
    PromotedAssertion, RecallTrace, RetrieverNameWire, Sets,
};

use crate::bench::core::outcome::QuestionResult;
use crate::client::harness::Premise;

use super::attribution::{FailStage, FailureAttribution};
use super::graph::MemoryGraph;

/// Everything the read path produced this run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReadReport {
    /// One record per question — the full [`QuestionResult`] plus the full
    /// retrieved memories and a failure attribution.
    pub per_question: Vec<QuestionRecord>,
    /// Roll-up of per-question failure stages.
    pub failure_attribution: FailureAttribution,
    /// Reader context tokens (o200k_base) summed across questions.
    pub reader_context_tokens_sum: u64,
    /// Reader context tokens (o200k_base) per question, including zero when no reader ran.
    pub reader_context_tokens_mean: f64,
}

/// A per-question record: the summary [`QuestionResult`] plus the full
/// retrieved memories (not just their text) and the attributed fail stage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuestionRecord {
    /// The summary result, flattened so its fields sit at this level.
    #[serde(flatten)]
    pub result: QuestionResult,
    /// Tokens in the reader memory block using o200k_base.
    pub reader_context_tokens: u64,
    /// The full retrieved memories — every scored field the SDK returned,
    /// not just `.text`.
    pub retrieved: Vec<RetrievedMemory>,
    /// The members each holder the cue binds has under the spans the cue
    /// bound, read past the hit limit; from the recall's final frame.
    #[serde(default, skip_serializing_if = "Sets::is_empty")]
    pub sets: Sets,
    /// Ordered paths and their citing sources from the recall's final frame.
    #[serde(default, skip_serializing_if = "Paths::is_empty")]
    pub paths: Paths,
    /// The checked value or reason the recall published on its final frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked_answer: Option<Box<CheckedAnswerWire>>,
    /// Which stage lost a non-correct answer, if attributable.
    pub fail_stage: Option<FailStage>,
    /// Rendered query diagnostic recorded in existing reports.
    pub plan_trace: Option<PlanTrace>,
    /// Structured trace from the measured RECALL response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recall_trace: Option<Box<RecallTrace>>,
    /// Whether the recall's evidence held the question's premise:
    /// `supported`, `contradicted` or `no_evidence`. Absent when the recall
    /// did not check or did not run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub premise: Option<Premise>,
    /// Exact-space settlement snapshot when derivation failures affect this question context.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write_settlement: Option<brain_db_sdk::wire::types::SpaceStatusResponse>,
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

/// A retrieved memory, carrying the scored fields the summary report drops.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievedMemory {
    /// Decimal `WireMemoryId`.
    pub memory_id: String,
    /// Memory text.
    pub text: String,
    /// What the memory's attachments are described as.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<Attachment>,
    /// Source time at the precision supplied by the source.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_at: Option<CreatedAt>,
    /// Brain-owned ingestion time in Unix nanoseconds.
    pub ingested_at: u64,
    /// Identity and optional fact time of the assertion that promoted the hit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub assertion: Option<PromotedAssertion>,
    /// The claims this memory evidences that helped retrieve it, each
    /// attributed to its holder.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub claims: Vec<HitClaim>,
    /// Source turns in session order, with the recalled turn marked.
    pub exchange: Vec<RetrievedExchangeMember>,
    /// Cosine similarity of the semantic retriever.
    pub similarity_score: f32,
    /// Post-fusion score.
    pub fused_score: f32,
    /// Cross-encoder rerank score, when rerank ran.
    pub rerank_score: Option<f32>,
    /// Stored confidence / salience.
    pub confidence: f32,
    /// Retriever families that surfaced this memory.
    pub contributing_retrievers: Vec<String>,
    /// Typed graph supplied with the memory, when present in the response.
    pub graph: Option<MemoryGraph>,
}

/// A reported turn with a decimal memory ID.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievedExchangeMember {
    /// Decimal wire memory ID.
    pub memory_id: String,
    /// Projected UTF-8 text.
    pub text: String,
    /// What the turn's attachments are described as.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<Attachment>,
    /// Source time at the precision supplied by the source.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_at: Option<CreatedAt>,
    /// Identity and optional fact time of the assertion that promoted this turn.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub assertion: Option<PromotedAssertion>,
    /// Brain-owned ingestion time in Unix nanoseconds.
    pub ingested_at: u64,
    /// Source creator when known.
    pub creator: Option<String>,
    /// Whether the turn is the ranked hit.
    pub matched: bool,
}

impl From<&ExchangeMember> for RetrievedExchangeMember {
    fn from(member: &ExchangeMember) -> Self {
        Self {
            memory_id: member.memory_id.to_string(),
            text: member.text.clone(),
            attachments: member.attachments.clone(),
            created_at: member.created_at.clone(),
            assertion: member.promoted_assertion.clone(),
            ingested_at: member.ingested_at,
            creator: member.speaker.clone(),
            matched: member.matched,
        }
    }
}

impl RetrievedMemory {
    /// Project the SDK's `MemoryResult` into the report.
    #[must_use]
    pub fn from_wire(m: &MemoryResult) -> Self {
        Self {
            memory_id: m.memory_id.to_string(),
            text: m.text.clone(),
            attachments: m.attachments.clone(),
            created_at: m.created_at.clone(),
            assertion: m.promoted_assertion.clone(),
            ingested_at: m.ingested_at,
            claims: m.claims.to_vec(),
            exchange: m
                .exchange
                .iter()
                .map(RetrievedExchangeMember::from)
                .collect(),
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

/// Map a wire retriever family to its lower-case report name.
fn retriever_name(r: RetrieverNameWire) -> &'static str {
    match r {
        RetrieverNameWire::Semantic => "semantic",
        RetrieverNameWire::Lexical => "lexical",
        RetrieverNameWire::Graph => "graph",
        RetrieverNameWire::Statement => "statement",
    }
}

#[cfg(test)]
mod tests {
    use brain_db_sdk::wire::types::{Modality, Polarity, Recurrence, SetTruncationWire};

    use crate::bench::synthesize::evidence::tests::pets_set;

    use super::{PlanTrace, QuestionRecord, RetrievedMemory};
    use crate::report::run_report::{
        GraphEntityView, GraphRelationView, GraphStatementView, MemoryGraph,
    };

    #[test]
    fn question_record_with_trace_and_graph_round_trips() {
        use crate::bench::core::outcome::{AnswerKind, QuestionResult, Verdict};
        use crate::domain::QuestionType;

        let graph = MemoryGraph {
            entities: vec![GraphEntityView {
                name: "Alice Johnson".to_owned(),
                type_qname: "brain:Person".to_owned(),
            }],
            statements: vec![GraphStatementView {
                subject: "Alice Johnson".to_owned(),
                predicate: "worksAt".to_owned(),
                object: "Acme Corporation".to_owned(),
                confidence: Some(0.91),
            }],
            relations: vec![GraphRelationView {
                subject: "Alice Johnson".to_owned(),
                predicate: "employedBy".to_owned(),
                object: "Acme Corporation".to_owned(),
                polarity: Polarity::Positive,
                modality: Modality::Actual,
                recurrence: Recurrence::Single,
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
                recall_degraded: None,
                evidence_ranks: None,
            },
            reader_context_tokens: 0,
            retrieved: vec![RetrievedMemory {
                attachments: Vec::new(),
                claims: Vec::new(),
                exchange: Vec::new(),
                memory_id: "42".to_owned(),
                text: "Alice works at Acme".to_owned(),
                created_at: None,
                assertion: None,
                ingested_at: 0,
                similarity_score: 0.8,
                fused_score: 0.7,
                rerank_score: Some(0.6),
                confidence: 0.9,
                contributing_retrievers: vec!["semantic".to_owned()],
                graph: Some(graph.clone()),
            }],
            sets: vec![pets_set(&[("Rex", vec![0])], 3, true)],
            paths: Default::default(),
            checked_answer: None,
            fail_stage: None,
            recall_trace: None,
            premise: None,
            write_settlement: None,
            plan_trace: Some(PlanTrace {
                trace_text: "route: semantic+lexical+graph\nfusion: rrf k=60".to_owned(),
                total_latency_ms: 4.2,
            }),
        };

        let json = serde_json::to_string(&record).expect("serialize");
        let back: QuestionRecord = serde_json::from_str(&json).expect("deserialize");

        assert_eq!(back.sets, record.sets);
        assert_eq!(back.sets[0].total(), 3);
        assert_eq!(back.sets[0].truncation(), Some(SetTruncationWire::Budget));
        let pt = back.plan_trace.expect("plan_trace preserved");
        assert!(pt.trace_text.contains("fusion: rrf"));
        assert!((pt.total_latency_ms - 4.2).abs() < 1e-9);

        let g = back.retrieved[0].graph.as_ref().expect("graph preserved");
        assert_eq!(g.entities[0].name, "Alice Johnson");
        assert_eq!(g.statements[0].predicate, "worksAt");
        assert!((g.statements[0].confidence.expect("confidence kept") - 0.91).abs() < 1e-6);
        assert_eq!(g.relations[0].object, "Acme Corporation");
    }

    #[test]
    fn recall_exchange_and_retrievers_survive_wire_projection_and_json() {
        use brain_db_sdk::wire::types::{
            Capped, CreatedAt, ExchangeMember, Known, MemoryKindWire, MemoryLifecycleWire,
            MemoryPipelineWire, MemoryResult, PromotedAssertion, RetrieverNameWire, TimePoint,
            TimePrecision, UnknownReason,
        };

        use crate::bench::synthesize::evidence::tests::{claim, literal};

        let memory_id = 42_u64 << 16;
        let created_at = CreatedAt {
            value: TimePoint::Instant(1_749_721_200_000_000_000),
            precision: TimePrecision::Minute,
            zone: None,
        };
        let assertion: PromotedAssertion = serde_json::from_value(serde_json::json!({
            "assertion_id": {"memory_id": memory_id, "generation": 2, "ordinal": 1},
            "time": {
                "start": {"known": {"Instant": 1_749_694_200_000_000_000_i64}},
                "end": {"known": {"Instant": 1_749_694_260_000_000_000_i64}},
                "precision": "Minute",
                "approximate": false,
                "span": {"start": 7, "end": 19},
                "anchor": null,
                "text": "at 02:10 UTC"
            }
        }))
        .unwrap();
        let wire = MemoryResult {
            attachments: Vec::new(),
            speaker: None,
            claims: Capped::new(vec![claim("Operator", "deploys at", literal("02:10 UTC"))])
                .unwrap(),
            matched_question: None,
            exchange: vec![
                ExchangeMember {
                    attachments: Vec::new(),
                    memory_id: memory_id.into(),
                    text: "Deploy at 02:10 UTC".into(),
                    created_at: Some(created_at.clone()),
                    promoted_assertion: Some(assertion.clone()),
                    ingested_at: 1,
                    speaker: Some("Operator".into()),
                    matched: true,
                },
                ExchangeMember {
                    attachments: Vec::new(),
                    memory_id: 43 << 16,
                    text: "Undated turn".into(),
                    created_at: None,
                    promoted_assertion: None,
                    ingested_at: 2,
                    speaker: None,
                    matched: false,
                },
            ],
            memory_id: memory_id.into(),
            text: "Deploy at 02:10 UTC".into(),
            similarity_score: 0.5,
            confidence: 0.75,
            salience_now: 0.5,
            kind: MemoryKindWire::Episodic,
            space_id: [0; 16],
            session_id: 0,
            ingested_at: 1,
            session_ordinal: None,
            lifecycle: MemoryLifecycleWire::Current,
            counts: Known::Unknown {
                reason: UnknownReason::Unavailable,
            },
            pipeline: MemoryPipelineWire::Settled,
            edges: None,
            contributing_retrievers: vec![
                RetrieverNameWire::Semantic,
                RetrieverNameWire::Statement,
            ],
            fused_score: 0.5,
            rerank_score: None,
            salience_initial: 0.5,
            lsn: 0,
            flags: 0,
            consolidated_at_unix_nanos: None,
            created_at: Some(created_at.clone()),
            promoted_assertion: Some(assertion.clone()),
            edges_out_count: 0,
            edges_in_count: 0,
            graph: None,
        };
        let projected = RetrievedMemory::from_wire(&wire);
        let json = serde_json::to_value(&projected).unwrap();
        assert_eq!(
            json["contributing_retrievers"],
            serde_json::json!(["semantic", "statement"])
        );
        assert_eq!(json["memory_id"], memory_id.to_string());
        assert_eq!(json["exchange"][0]["memory_id"], memory_id.to_string());
        assert_eq!(json["exchange"][0]["matched"], true);
        assert_eq!(json["ingested_at"], 1);
        assert_eq!(json["assertion"]["time"]["text"], "at 02:10 UTC");
        assert_eq!(json["exchange"][0]["creator"], "Operator");
        assert!(json["exchange"][1].get("created_at").is_none());
        assert!(json["exchange"][1].get("assertion").is_none());
        assert!(json["rerank_score"].is_null());
        assert_eq!(json["claims"][0]["holder"]["name"], "Operator");
        assert_eq!(json["claims"][0]["relation"]["label"], "deploys at");
        let restored: RetrievedMemory = serde_json::from_value(json).unwrap();
        assert_eq!(restored.contributing_retrievers, ["semantic", "statement"]);
        assert_eq!(restored.created_at, Some(created_at.clone()));
        assert_eq!(restored.assertion.as_ref(), Some(&assertion));
        assert_eq!(restored.exchange[0].created_at, Some(created_at));
        assert_eq!(restored.exchange[0].assertion.as_ref(), Some(&assertion));
        assert_eq!(restored.exchange[1].ingested_at, 2);
        assert_eq!(restored.exchange[1].created_at, None);
        assert_eq!(restored.exchange[1].assertion, None);
        assert_eq!(restored.claims, wire.claims.to_vec());
    }
}
