//! Opt-in capture that observes a read without measuring it: the server's plan
//! trace for a cue, the typed graph behind each retrieved memory, and one
//! conversation-wide graph export.
//!
//! Every capture here costs extra server round-trips, so a failure warns and
//! yields an empty or incomplete capture — extraction observability never
//! turns an already-paid-for run into a failed one.

use std::collections::BTreeMap;

use tracing::warn;

use super::EvalRunner;
use crate::bench::core::instance::EvalInstance;
use crate::bench::report::run_report::{
    GraphEntityView, GraphRelationView, GraphStatementView, MemoryGraph, PlanTrace, RetrievedMemory,
};
use crate::client::harness::BrainEvalHarness;
use brain_db_sdk::wire::types::{
    GraphEdge, GraphFetchRequest, GraphFetchResponseFrame, GraphNode, QueryRequest,
    QueryTraceRequest, RetrieverSelectionWire,
};
use brain_db_sdk::RecallBuilder;

/// Capture the server's `QUERY_TRACE` for this question's cue. Best-effort:
/// a trace failure warns and yields `None`.
pub async fn capture_plan_trace(
    runner: &EvalRunner,
    harness: &BrainEvalHarness,
    instance: &EvalInstance,
) -> Option<PlanTrace> {
    let req = QueryTraceRequest {
        query: trace_query_request(&instance.question, runner.config.max_results),
        act_as: None,
    };
    match harness.client().query_trace(&req).await {
        Ok(resp) => Some(PlanTrace::from_wire(&resp)),
        Err(e) => {
            warn!(
                question_id = %instance.question_id,
                error = %e,
                "query_trace capture failed; plan_trace omitted",
            );
            None
        }
    }
}

/// Re-recall this question with graph enrichment and attach each returned
/// memory's extracted graph to the matching entry in `retrieved` (by id).
/// Best-effort: a failure warns and leaves the graphs unset.
pub async fn attach_retrieved_graph(
    runner: &EvalRunner,
    harness: &BrainEvalHarness,
    instance: &EvalInstance,
    retrieved: &mut [RetrievedMemory],
) {
    let req = RecallBuilder::new(instance.question.as_str())
        .max_results(runner.config.max_results)
        .include_graph(true)
        .include_text(true)
        .build();
    let enriched = match harness.client().recall(&req).await {
        Ok(a) => a,
        Err(e) => {
            warn!(
                question_id = %instance.question_id,
                error = %e,
                "graph-enriched recall failed; retrieved graphs omitted",
            );
            return;
        }
    };
    for m in &enriched.memories {
        let Some(g) = &m.graph else { continue };
        let id = m.memory_id.to_string();
        if let Some(rm) = retrieved.iter_mut().find(|r| r.memory_id == id) {
            rm.graph = Some(MemoryGraph::from_wire(g));
        }
    }
}

/// GRAPH_FETCH is deliberately a conversation-level export. A 500-row page
/// keeps the request bounded, while this cap prevents a corrupt continuation
/// token or pathological space from turning an opt-in trace into an unbounded
/// benchmark run.
const GRAPH_FETCH_PAGE_SIZE: u32 = 500;
const GRAPH_FETCH_MAX_PAGES: usize = 64;

#[derive(Debug, Default)]
pub struct GraphCapture {
    nodes: Vec<GraphNode>,
    edges: Vec<GraphEdge>,
    complete: bool,
    error: Option<String>,
}

impl GraphCapture {
    /// Whether the export reached the end of its cursor stream.
    pub fn is_complete(&self) -> bool {
        self.complete
    }

    /// Project captured rows once and transfer the original diagnostic.
    pub fn into_graph_and_error(self) -> (MemoryGraph, Option<String>) {
        let graph = memory_graph_from_fetch(&self);
        (graph, self.error)
    }
}

/// Fetch one conversation's graph, following the opaque cursor until the
/// server reports exhaustion or the safety bound is reached. A failed fetch
/// returns an empty, incomplete capture because extraction observability must
/// never turn an already-paid-for ingest into a failed benchmark run.
pub async fn capture_conversation_graph(harness: &BrainEvalHarness) -> GraphCapture {
    let mut pages = Vec::new();
    let mut cursor = Vec::new();

    for _ in 0..GRAPH_FETCH_MAX_PAGES {
        let request = graph_fetch_request(cursor);
        let frames = match harness.client().graph_fetch_frames(&request).await {
            Ok(frames) => frames,
            Err(error) => {
                warn!(error = %error, "GRAPH_FETCH failed; extraction capture is incomplete");
                let mut capture = collect_graph_pages(pages, GRAPH_FETCH_MAX_PAGES);
                capture.error = Some(error.to_string());
                return capture;
            }
        };
        let next_cursor = frames
            .last()
            .map(|frame| frame.next_cursor.clone())
            .unwrap_or_default();
        pages.extend(frames.into_iter().map(Ok));
        if next_cursor.is_empty() {
            return collect_graph_pages(pages, GRAPH_FETCH_MAX_PAGES);
        }
        cursor = next_cursor;
    }

    warn!(
        max_pages = GRAPH_FETCH_MAX_PAGES,
        "GRAPH_FETCH page bound reached; extraction capture is incomplete"
    );
    collect_graph_pages(pages, GRAPH_FETCH_MAX_PAGES)
}

fn graph_fetch_request(cursor: Vec<u8>) -> GraphFetchRequest {
    GraphFetchRequest {
        limit: GRAPH_FETCH_PAGE_SIZE,
        cursor,
        include_statements: true,
        include_memories: false,
        // The SDK/server reject this flag unless memories are included.
        include_memory_edges: false,
        include_tombstoned: false,
        act_as: None,
    }
}

/// Concatenate streamed GRAPH_FETCH frames and deduplicate repeated rows.
/// The wire contract permits repeats across pages, so completeness is based
/// on the cursor rather than on row counts.
fn collect_graph_pages(
    pages: Vec<Result<GraphFetchResponseFrame, String>>,
    max_pages: usize,
) -> GraphCapture {
    let mut capture = GraphCapture::default();
    if max_pages == 0 {
        return capture;
    }

    let total_pages = pages.len();
    for (page_index, page) in pages.into_iter().enumerate() {
        if page_index >= max_pages {
            break;
        }
        let frame = match page {
            Ok(frame) => frame,
            Err(error) => {
                return GraphCapture {
                    error: Some(error),
                    ..capture
                };
            }
        };
        let next_cursor = frame.next_cursor.clone();
        for node in frame.nodes {
            if !capture
                .nodes
                .iter()
                .any(|existing| existing.id == node.id && existing.kind == node.kind)
            {
                capture.nodes.push(node);
            }
        }
        for edge in frame.edges {
            if !capture.edges.iter().any(|existing| {
                existing.from_id == edge.from_id
                    && existing.to_id == edge.to_id
                    && existing.kind == edge.kind
                    && existing.label == edge.label
            }) {
                capture.edges.push(edge);
            }
        }
        if page_index + 1 == total_pages && next_cursor.is_empty() {
            capture.complete = true;
        }
    }
    capture
}

/// Project the node/edge export into the report's established display shape.
/// Fact and relation edges carry the useful predicate label; statement-node
/// plumbing edges are intentionally omitted because MemoryGraph has no raw
/// node/edge fields.
fn memory_graph_from_fetch(capture: &GraphCapture) -> MemoryGraph {
    let labels = capture
        .nodes
        .iter()
        .map(|node| ((node.kind, node.id), node.label.as_str()))
        .collect::<BTreeMap<_, _>>();
    let entities = capture
        .nodes
        .iter()
        .filter(|node| node.kind == 0)
        .map(|node| GraphEntityView {
            name: node.label.clone(),
            type_qname: node.type_qname.clone(),
        })
        .collect();
    let statements = capture
        .edges
        .iter()
        .filter(|edge| edge.kind == 1)
        .filter_map(|edge| {
            Some(GraphStatementView {
                subject: labels.get(&(0, edge.from_id))?.to_string(),
                predicate: edge.label.clone(),
                object: labels.get(&(0, edge.to_id))?.to_string(),
                confidence: 0.0,
            })
        })
        .collect();
    let relations = capture
        .edges
        .iter()
        .filter(|edge| edge.kind == 0)
        .filter_map(|edge| {
            Some(GraphRelationView {
                subject: labels.get(&(0, edge.from_id))?.to_string(),
                predicate: edge.label.clone(),
                object: labels.get(&(0, edge.to_id))?.to_string(),
            })
        })
        .collect();
    MemoryGraph {
        entities,
        statements,
        relations,
    }
}

/// Build the `QueryRequest` the `QUERY_TRACE` capture traces: Auto routing,
/// default fusion, no filters — the same shape a plain RECALL takes.
fn trace_query_request(text: &str, limit: u32) -> QueryRequest {
    QueryRequest {
        session_filter: None,
        text: text.to_string(),
        entity_anchor: None,
        kind_filter: Vec::new(),
        predicate_filter: Vec::new(),
        time_filter: None,
        as_of_record_time_unix_nanos: None,
        confidence_min: None,
        include_tombstoned: false,
        include_superseded: false,
        limit,
        retrievers: RetrieverSelectionWire::Auto,
        fusion_config: None,
        request_id: brain_db_sdk::new_id(),
    }
}

#[cfg(test)]
mod graph_capture_tests {
    use super::{
        collect_graph_pages, graph_fetch_request, GraphFetchResponseFrame, GraphNode,
        GRAPH_FETCH_MAX_PAGES,
    };

    fn page(next_cursor: Vec<u8>, label: &str) -> GraphFetchResponseFrame {
        GraphFetchResponseFrame {
            nodes: vec![GraphNode {
                id: [label.as_bytes()[0]; 16],
                kind: 0,
                label: label.to_owned(),
                type_qname: "brain:Thing".to_owned(),
            }],
            edges: Vec::new(),
            next_cursor,
            is_final: false,
        }
    }

    #[test]
    fn pagination_concatenates_pages_and_deduplicates_rows() {
        let capture = collect_graph_pages(
            vec![
                Ok(page(vec![1], "a")),
                Ok(page(Vec::new(), "b")),
                Ok(page(Vec::new(), "a")),
            ],
            GRAPH_FETCH_MAX_PAGES,
        );
        assert!(capture.complete);
        assert_eq!(capture.nodes.len(), 2);
    }

    #[test]
    fn page_bound_marks_capture_incomplete() {
        let capture = collect_graph_pages(vec![Ok(page(vec![1], "a")), Ok(page(vec![2], "b"))], 2);
        assert!(!capture.complete);
        assert_eq!(capture.nodes.len(), 2);
    }

    #[test]
    fn fetch_error_preserves_prior_pages_and_message_without_propagating() {
        let capture = collect_graph_pages(
            vec![Ok(page(vec![1], "a")), Err("later page failed".to_owned())],
            GRAPH_FETCH_MAX_PAGES,
        );
        assert!(!capture.complete);
        assert_eq!(capture.nodes.len(), 1);
        assert_eq!(capture.nodes[0].label, "a");
        assert!(capture.edges.is_empty());
        assert_eq!(capture.error.as_deref(), Some("later page failed"));
    }

    #[test]
    fn memory_edges_are_never_requested_without_memories() {
        let request = graph_fetch_request(Vec::new());
        assert!(!request.include_memories);
        assert!(!request.include_memory_edges);
    }

    #[test]
    fn graph_capture_transfer_preserves_complete_graph_evidence() {
        let capture = collect_graph_pages(vec![Ok(page(Vec::new(), "a"))], GRAPH_FETCH_MAX_PAGES);
        assert!(capture.is_complete());
        let (graph, error) = capture.into_graph_and_error();
        assert_eq!(graph.entities.len(), 1);
        assert_eq!(graph.entities[0].name, "a");
        assert!(error.is_none());
    }

    #[test]
    fn graph_capture_transfer_moves_partial_error_without_copying_diagnostic() {
        let capture = collect_graph_pages(
            vec![Ok(page(vec![1], "a")), Err("later page failed".into())],
            GRAPH_FETCH_MAX_PAGES,
        );
        assert!(!capture.is_complete());
        let diagnostic = capture.error.as_ref().unwrap().as_ptr();
        let (graph, error) = capture.into_graph_and_error();
        assert_eq!(graph.entities.len(), 1);
        assert_eq!(graph.entities[0].name, "a");
        let error = error.unwrap();
        assert_eq!(error, "later page failed");
        assert_eq!(error.as_ptr(), diagnostic);
    }
}
