//! Opt-in conversation-wide typed graph export.
//!
//! Every capture here costs extra server round-trips, so a failure warns and
//! yields an empty or incomplete capture — extraction observability never
//! turns an already-paid-for run into a failed one.

use std::collections::BTreeMap;

use tracing::warn;

use crate::client::harness::BrainEvalHarness;
use crate::report::run_report::{
    GraphEntityView, GraphRelationView, GraphStatementView, MemoryGraph,
};
use brain_db_sdk::wire::types::{
    permissions, ActAs, GraphEdge, GraphEdgeKindWire, GraphFetchRequest, GraphFetchResponseFrame,
    GraphNode, GraphNodeKindWire, ValidityFilterWire,
};
use brain_db_sdk::CallOptions;

/// GRAPH_FETCH is deliberately a conversation-level export. A 500-row page
/// keeps the request bounded, while this cap prevents a corrupt continuation
/// token or pathological space from turning an opt-in trace into an unbounded
/// benchmark run.
const GRAPH_FETCH_PAGE_SIZE: u32 = 500;
const GRAPH_FETCH_MAX_PAGES: usize = 64;
// Capture budgets count raw rows, including repeats, before deduplication.
// Relation fanout can exceed the request's row limit; such exports remain partial.
const GRAPH_CAPTURE_MAX_ROWS: usize = GRAPH_FETCH_PAGE_SIZE as usize * GRAPH_FETCH_MAX_PAGES;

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
/// preserves prior rows in an incomplete capture because observability must
/// never turn an already-paid-for ingest into a failed benchmark run.
pub async fn capture_conversation_graph(harness: &BrainEvalHarness) -> GraphCapture {
    let mut collector = GraphCollector::new(GRAPH_FETCH_MAX_PAGES);
    let mut cursor = Vec::new();

    for _ in 0..GRAPH_FETCH_MAX_PAGES {
        let request = graph_fetch_request(cursor, harness.act_as(permissions::RECALL));
        let frames = match harness
            .client()
            .graph_fetch_frames(&request, &CallOptions::default())
            .await
        {
            Ok(frames) => frames.value,
            Err(error) => {
                warn!(error = %error, "GRAPH_FETCH failed; extraction capture is incomplete");
                collector.push(Err(error.to_string()));
                return collector.finish();
            }
        };
        let next_cursor = frames
            .last()
            .map(|frame| frame.next_cursor.clone())
            .unwrap_or_default();
        for frame in frames {
            if !collector.push(Ok(frame)) {
                warn!("GRAPH_FETCH capture bound reached; extraction capture is incomplete");
                return collector.finish();
            }
        }
        if next_cursor.is_empty() {
            return collector.finish();
        }
        if collector.pages >= collector.max_pages {
            break;
        }
        cursor = next_cursor;
    }

    warn!(
        max_pages = GRAPH_FETCH_MAX_PAGES,
        "GRAPH_FETCH page bound reached; extraction capture is incomplete"
    );
    collector.finish()
}

fn graph_fetch_request(cursor: Vec<u8>, act_as: Option<ActAs>) -> GraphFetchRequest {
    GraphFetchRequest {
        limit: GRAPH_FETCH_PAGE_SIZE,
        cursor,
        include_statements: true,
        include_memories: false,
        // The SDK/server reject this flag unless memories are included.
        include_memory_edges: false,
        include_tombstoned: false,
        validity: ValidityFilterWire::Any,
        act_as,
    }
}

/// Bounded raw-row intake shared by live capture and offline frame collection.
/// Already-decoded SDK response allocations and label bytes are not bounded here.
struct GraphCollector {
    capture: GraphCapture,
    pages: usize,
    max_pages: usize,
    last_cursor_empty: bool,
    stopped: bool,
}

impl GraphCollector {
    fn new(max_pages: usize) -> Self {
        Self {
            capture: GraphCapture::default(),
            pages: 0,
            max_pages: max_pages.min(GRAPH_FETCH_MAX_PAGES),
            last_cursor_empty: false,
            stopped: false,
        }
    }

    /// False ends intake immediately, before another network request is allowed.
    fn push(&mut self, page: Result<GraphFetchResponseFrame, String>) -> bool {
        if self.stopped {
            return false;
        }
        if self.pages >= self.max_pages {
            self.stopped = true;
            return false;
        }
        let frame = match page {
            Ok(frame) => frame,
            Err(error) => {
                self.capture.error = Some(error);
                self.stopped = true;
                return false;
            }
        };
        self.pages += 1;
        self.last_cursor_empty = frame.next_cursor.is_empty();
        let node_room = GRAPH_CAPTURE_MAX_ROWS - self.capture.nodes.len();
        let edge_room = GRAPH_CAPTURE_MAX_ROWS - self.capture.edges.len();
        let overflow = frame.nodes.len() > node_room || frame.edges.len() > edge_room;
        self.capture
            .nodes
            .extend(frame.nodes.into_iter().take(node_room));
        self.capture
            .edges
            .extend(frame.edges.into_iter().take(edge_room));
        if overflow {
            self.capture.error = Some(format!(
                "GRAPH_FETCH raw-row budget exceeded: at most {GRAPH_CAPTURE_MAX_ROWS} nodes and {GRAPH_CAPTURE_MAX_ROWS} edges, including duplicates"
            ));
            self.stopped = true;
            return false;
        }
        true
    }

    fn finish(mut self) -> GraphCapture {
        dedup_first(&mut self.capture.nodes, |left, right| {
            (left.id, left.kind as u8).cmp(&(right.id, right.kind as u8))
        });
        dedup_first(&mut self.capture.edges, |left, right| {
            (
                left.from_id,
                left.to_id,
                left.kind as u8,
                left.label.as_str(),
                left.polarity.map(|value| value as u8),
                left.modality.map(|value| value as u8),
                left.recurrence.map(|value| value as u8),
            )
                .cmp(&(
                    right.from_id,
                    right.to_id,
                    right.kind as u8,
                    right.label.as_str(),
                    right.polarity.map(|value| value as u8),
                    right.modality.map(|value| value as u8),
                    right.recurrence.map(|value| value as u8),
                ))
        });
        self.capture.complete = self.pages != 0 && self.last_cursor_empty && !self.stopped;
        self.capture
    }
}

/// Compare full identities through bounded position indexes, then retain the
/// earliest payload in arrival order without copying labels or moving sort keys.
fn dedup_first<T>(rows: &mut Vec<T>, compare: impl Fn(&T, &T) -> std::cmp::Ordering) {
    let mut positions: Vec<usize> = (0..rows.len()).collect();
    positions.sort_unstable_by(|&left, &right| {
        compare(&rows[left], &rows[right]).then(left.cmp(&right))
    });
    let mut keep = vec![true; rows.len()];
    for pair in positions.windows(2) {
        if compare(&rows[pair[0]], &rows[pair[1]]).is_eq() {
            keep[pair[1]] = false;
        }
    }
    let mut position = 0;
    rows.retain(|_| {
        let retained = keep[position];
        position += 1;
        retained
    });
}

/// Completeness follows the cursor, never the number of unique rows.
#[cfg(test)]
fn collect_graph_pages(
    pages: Vec<Result<GraphFetchResponseFrame, String>>,
    max_pages: usize,
) -> GraphCapture {
    let mut collector = GraphCollector::new(max_pages);
    for page in pages {
        if !collector.push(page) {
            break;
        }
    }
    collector.finish()
}

/// Project the node/edge export into the report's established display shape.
/// Fact and relation edges carry the useful predicate label; statement-node
/// plumbing edges are intentionally omitted because MemoryGraph has no raw
/// node/edge fields.
fn memory_graph_from_fetch(capture: &GraphCapture) -> MemoryGraph {
    let labels = capture
        .nodes
        .iter()
        .map(|node| ((node.kind as u8, node.id), node.label.as_str()))
        .collect::<BTreeMap<_, _>>();
    let entities = capture
        .nodes
        .iter()
        .filter(|node| node.kind == GraphNodeKindWire::Entity)
        .map(|node| GraphEntityView {
            name: node.label.clone(),
            type_qname: node
                .type_qname
                .clone()
                .or_else(|| node.entity_kind.clone())
                .unwrap_or_default(),
        })
        .collect();
    let statements = capture
        .edges
        .iter()
        .filter(|edge| edge.kind == GraphEdgeKindWire::Fact)
        .filter_map(|edge| {
            Some(GraphStatementView {
                subject: labels
                    .get(&(GraphNodeKindWire::Entity as u8, edge.from_id))?
                    .to_string(),
                predicate: edge.label.clone(),
                object: labels
                    .get(&(GraphNodeKindWire::Entity as u8, edge.to_id))?
                    .to_string(),
                confidence: None,
            })
        })
        .collect();
    let relations = capture
        .edges
        .iter()
        .filter(|edge| edge.kind == GraphEdgeKindWire::Relation)
        .filter_map(|edge| {
            Some(GraphRelationView {
                subject: labels
                    .get(&(GraphNodeKindWire::Entity as u8, edge.from_id))?
                    .to_string(),
                predicate: edge.label.clone(),
                object: labels
                    .get(&(GraphNodeKindWire::Entity as u8, edge.to_id))?
                    .to_string(),
                polarity: edge.polarity?,
                modality: edge.modality?,
                recurrence: edge.recurrence?,
            })
        })
        .collect();
    MemoryGraph {
        entities,
        statements,
        relations,
    }
}

#[cfg(test)]
mod graph_capture_tests {
    use brain_db_sdk::wire::types::{
        Modality, Polarity, Recurrence, RelationEvidence, RelationIdentity,
    };

    use super::{
        collect_graph_pages, graph_fetch_request, GraphFetchResponseFrame, GraphNode,
        GRAPH_FETCH_MAX_PAGES,
    };

    use super::{
        GraphCollector, GraphEdge, GraphEdgeKindWire, GraphNodeKindWire, GRAPH_CAPTURE_MAX_ROWS,
    };

    fn node(id: u128, kind: GraphNodeKindWire, label: &str) -> GraphNode {
        GraphNode {
            id: id.to_le_bytes(),
            kind,
            label: label.to_owned(),
            type_qname: Some("brain:Thing".to_owned()),
            entity_kind: None,
            state: None,
        }
    }

    fn edge(from: u128, to: u128, kind: GraphEdgeKindWire, label: &str) -> GraphEdge {
        let is_relation = kind == GraphEdgeKindWire::Relation;
        GraphEdge {
            from_id: from.to_le_bytes(),
            to_id: to.to_le_bytes(),
            kind,
            label: label.to_owned(),
            statement: None,
            relation: is_relation.then(|| RelationIdentity {
                relation_id: [1; 16],
                relation_type: label.to_owned(),
                open_label: None,
                symmetric: false,
                evidence: RelationEvidence {
                    count: 0,
                    sources: Vec::new(),
                    assertion_times: Vec::new(),
                },
            }),
            polarity: is_relation.then_some(Polarity::Positive),
            modality: is_relation.then_some(Modality::Actual),
            recurrence: is_relation.then_some(Recurrence::Single),
        }
    }

    fn rows(nodes: Vec<GraphNode>, edges: Vec<GraphEdge>) -> GraphFetchResponseFrame {
        GraphFetchResponseFrame {
            nodes,
            edges,
            next_cursor: Vec::new(),
            is_final: true,
        }
    }

    #[test]
    fn first_seen_node_payload_and_kind_are_preserved() {
        let first = node(1, GraphNodeKindWire::Entity, "first");
        let allocation = first.label.as_ptr();
        let mut repeated = node(1, GraphNodeKindWire::Entity, "later");
        repeated.type_qname = Some("changed:Type".into());
        let capture = collect_graph_pages(
            vec![Ok(rows(
                vec![
                    first,
                    repeated,
                    node(1, GraphNodeKindWire::Statement, "statement"),
                ],
                vec![],
            ))],
            GRAPH_FETCH_MAX_PAGES,
        );
        assert_eq!(capture.nodes.len(), 2);
        assert_eq!(capture.nodes[0].label, "first");
        assert_eq!(capture.nodes[0].type_qname.as_deref(), Some("brain:Thing"));
        assert_eq!(capture.nodes[0].label.as_ptr(), allocation);
        assert_eq!(capture.nodes[1].kind, GraphNodeKindWire::Statement);
        assert!(capture.complete);
    }

    #[test]
    fn edge_identity_includes_endpoints_kind_and_full_label() {
        let labels = ["a", "a\0", "aé", "ab"];
        let mut edges: Vec<_> = labels
            .iter()
            .map(|label| edge(1, 2, GraphEdgeKindWire::Relation, label))
            .collect();
        edges.extend([
            edge(2, 2, GraphEdgeKindWire::Relation, "a"),
            edge(1, 3, GraphEdgeKindWire::Relation, "a"),
            edge(1, 2, GraphEdgeKindWire::Fact, "a"),
        ]);
        let first_label = edges[0].label.as_ptr();
        edges.push(edge(1, 2, GraphEdgeKindWire::Relation, "a"));
        let capture = collect_graph_pages(vec![Ok(rows(vec![], edges))], GRAPH_FETCH_MAX_PAGES);
        assert_eq!(capture.edges.len(), 7);
        assert_eq!(capture.edges[0].label.as_ptr(), first_label);
        assert_eq!(
            capture
                .edges
                .iter()
                .take(4)
                .map(|e| e.label.as_str())
                .collect::<Vec<_>>(),
            labels
        );
    }

    #[test]
    fn identity_dedup_keeps_original_interleaved_order() {
        let capture = collect_graph_pages(
            vec![
                Ok(rows(
                    vec![
                        node(3, GraphNodeKindWire::Entity, "three"),
                        node(1, GraphNodeKindWire::Entity, "one"),
                    ],
                    vec![
                        edge(3, 1, GraphEdgeKindWire::Relation, "z"),
                        edge(1, 3, GraphEdgeKindWire::Relation, "a"),
                    ],
                )),
                Ok(rows(
                    vec![
                        node(3, GraphNodeKindWire::Entity, "replacement"),
                        node(2, GraphNodeKindWire::Entity, "two"),
                    ],
                    vec![
                        edge(3, 1, GraphEdgeKindWire::Relation, "z"),
                        edge(2, 3, GraphEdgeKindWire::Relation, "b"),
                    ],
                )),
            ],
            GRAPH_FETCH_MAX_PAGES,
        );
        assert_eq!(
            capture
                .nodes
                .iter()
                .map(|n| n.label.as_str())
                .collect::<Vec<_>>(),
            ["three", "one", "two"]
        );
        assert_eq!(
            capture
                .edges
                .iter()
                .map(|e| e.label.as_str())
                .collect::<Vec<_>>(),
            ["z", "a", "b"]
        );
    }

    #[test]
    fn raw_row_budget_keeps_prefix_and_marks_terminal_cursor_incomplete() {
        for overflow_nodes in [true, false] {
            let mut collector = GraphCollector::new(GRAPH_FETCH_MAX_PAGES);
            assert!(collector.push(Ok(rows(
                vec![node(1, GraphNodeKindWire::Entity, "prior")],
                vec![edge(1, 2, GraphEdgeKindWire::Relation, "prior")]
            ))));
            let count = GRAPH_CAPTURE_MAX_ROWS;
            let frame = if overflow_nodes {
                rows(
                    (0..count)
                        .map(|i| node(i as u128 + 2, GraphNodeKindWire::Entity, "node"))
                        .collect(),
                    vec![],
                )
            } else {
                rows(
                    vec![],
                    (0..count)
                        .map(|i| edge(i as u128 + 2, 3, GraphEdgeKindWire::Relation, "edge"))
                        .collect(),
                )
            };
            assert!(!collector.push(Ok(frame)), "overflow must stop live intake");
            assert!(collector.capture.nodes.len() <= GRAPH_CAPTURE_MAX_ROWS);
            assert!(collector.capture.edges.len() <= GRAPH_CAPTURE_MAX_ROWS);
            assert!(!collector.push(Err("later error must not replace budget failure".into())));
            let capture = collector.finish();
            assert!(!capture.complete);
            assert_eq!(capture.nodes[0].label, "prior");
            assert_eq!(capture.edges[0].label, "prior");
            assert_eq!(
                if overflow_nodes {
                    capture.nodes.len()
                } else {
                    capture.edges.len()
                },
                GRAPH_CAPTURE_MAX_ROWS
            );
            let error = capture.error.unwrap();
            assert!(error.contains("raw-row budget exceeded"));
            assert!(error.contains("including duplicates"));
        }
    }

    #[test]
    fn duplicate_rows_count_toward_raw_row_budget() {
        let mut collector = GraphCollector::new(GRAPH_FETCH_MAX_PAGES);
        assert!(!collector.push(Ok(rows(
            (0..=GRAPH_CAPTURE_MAX_ROWS)
                .map(|_| node(1, GraphNodeKindWire::Entity, "same"))
                .collect(),
            (0..=GRAPH_CAPTURE_MAX_ROWS)
                .map(|_| edge(1, 2, GraphEdgeKindWire::Relation, "same"))
                .collect(),
        ))));
        assert_eq!(collector.capture.nodes.len(), GRAPH_CAPTURE_MAX_ROWS);
        assert_eq!(collector.capture.edges.len(), GRAPH_CAPTURE_MAX_ROWS);
        let capture = collector.finish();
        assert_eq!(capture.nodes.len(), 1);
        assert_eq!(capture.edges.len(), 1);
        assert!(!capture.complete);
        assert!(capture.error.unwrap().contains("including duplicates"));
    }

    #[test]
    fn exact_raw_row_budget_can_complete() {
        let capture = collect_graph_pages(
            vec![Ok(rows(
                (0..GRAPH_CAPTURE_MAX_ROWS)
                    .map(|i| node(i as u128, GraphNodeKindWire::Entity, "node"))
                    .collect(),
                (0..GRAPH_CAPTURE_MAX_ROWS)
                    .map(|i| edge(i as u128, 2, GraphEdgeKindWire::Relation, "edge"))
                    .collect(),
            ))],
            GRAPH_FETCH_MAX_PAGES,
        );
        assert!(capture.complete);
        assert!(capture.error.is_none());
        assert_eq!(capture.nodes.len(), GRAPH_CAPTURE_MAX_ROWS);
        assert_eq!(capture.edges.len(), GRAPH_CAPTURE_MAX_ROWS);
    }

    #[test]
    fn zero_page_budget_accepts_nothing() {
        let mut collector = GraphCollector::new(0);
        assert!(!collector.push(Ok(rows(
            vec![node(1, GraphNodeKindWire::Entity, "unused")],
            vec![]
        ))));
        let capture = collector.finish();
        assert!(!capture.complete);
        assert!(capture.nodes.is_empty());
        assert!(capture.edges.is_empty());
        assert!(capture.error.is_none());
    }

    #[test]
    fn late_error_preserves_deduplicated_prior_rows() {
        let mut collector = GraphCollector::new(GRAPH_FETCH_MAX_PAGES);
        assert!(collector.push(Ok(rows(
            vec![
                node(1, GraphNodeKindWire::Entity, "first"),
                node(1, GraphNodeKindWire::Entity, "later")
            ],
            vec![
                edge(1, 2, GraphEdgeKindWire::Relation, "same"),
                edge(1, 2, GraphEdgeKindWire::Relation, "same")
            ]
        ))));
        assert!(!collector.push(Err("original RPC failure".into())));
        assert!(!collector.push(Err("replacement".into())));
        let capture = collector.finish();
        assert!(!capture.complete);
        assert_eq!(capture.nodes.len(), 1);
        assert_eq!(capture.nodes[0].label, "first");
        assert_eq!(capture.edges.len(), 1);
        assert_eq!(capture.error.as_deref(), Some("original RPC failure"));
    }

    fn page(next_cursor: Vec<u8>, label: &str) -> GraphFetchResponseFrame {
        GraphFetchResponseFrame {
            nodes: vec![GraphNode {
                id: [label.as_bytes()[0]; 16],
                kind: GraphNodeKindWire::Entity,
                label: label.to_owned(),
                type_qname: Some("brain:Thing".to_owned()),
                entity_kind: None,
                state: None,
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
        let request = graph_fetch_request(Vec::new(), None);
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
