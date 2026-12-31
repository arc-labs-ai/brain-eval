//! The extracted typed-graph payload, as attached to a retrieved memory on
//! the read side and to a stored memory on the write side.

use serde::{Deserialize, Serialize};

use brain_db_sdk::wire::types::{GraphEnrichment, Modality, Polarity, Recurrence};

/// The extracted typed-graph for one memory, flattened to display strings.
///
/// Shared by the read side (attached per retrieved memory) and the write side
/// (attached per stored memory), so the two artifacts render the same shape.
/// The rendering mirrors the staged probe's `focus_read` exactly: entities as
/// `name :: type_qname`, statements as `subject --predicate--> object (conf)`,
/// relations as `subject --predicate--> object`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryGraph {
    /// Resolved typed entities.
    pub entities: Vec<GraphEntityView>,
    /// Typed statements (subject → predicate → object).
    pub statements: Vec<GraphStatementView>,
    /// Typed relations (subject → predicate → object).
    pub relations: Vec<GraphRelationView>,
}

impl MemoryGraph {
    /// Project the SDK's [`GraphEnrichment`], using empty display strings for absent names.
    #[must_use]
    pub fn from_wire(g: &GraphEnrichment) -> Self {
        Self {
            entities: g
                .entities
                .iter()
                .map(|e| GraphEntityView {
                    name: e.name.clone().unwrap_or_default(),
                    type_qname: e.type_qname.clone(),
                })
                .collect(),
            statements: g
                .statements
                .iter()
                .map(|s| GraphStatementView {
                    subject: s.subject_name.clone().unwrap_or_default(),
                    predicate: s.predicate.clone(),
                    object: s.object_label.clone().unwrap_or_default(),
                    confidence: Some(s.confidence),
                })
                .collect(),
            relations: g
                .relations
                .iter()
                .map(|r| {
                    let (modality, recurrence) = r.modality.qualification();
                    GraphRelationView {
                        subject: r.from_name.clone().unwrap_or_default(),
                        predicate: r.predicate.clone(),
                        object: r.to_name.clone().unwrap_or_default(),
                        polarity: r.polarity.into(),
                        modality,
                        recurrence,
                    }
                })
                .collect(),
        }
    }

    /// `true` when nothing was extracted for this memory.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty() && self.statements.is_empty() && self.relations.is_empty()
    }
}

/// A resolved typed entity: display name + schema type qname.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphEntityView {
    /// Entity display name.
    pub name: String,
    /// Schema type qname (e.g. `brain:Person`).
    pub type_qname: String,
}

/// A typed statement flattened to display strings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphStatementView {
    /// Subject entity display name.
    pub subject: String,
    /// Predicate qname.
    pub predicate: String,
    /// Rendered object label.
    pub object: String,
    /// The statement's stored confidence, when the source of the view
    /// reports one; a graph export carries none, and none is invented.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
}

/// A typed relation with its endpoint names, predicate and qualifiers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphRelationView {
    /// Source endpoint display name.
    pub subject: String,
    /// Predicate qname.
    pub predicate: String,
    /// Target endpoint display name.
    pub object: String,
    /// Whether the relation is affirmed or denied.
    pub polarity: Polarity,
    /// The relation's modality.
    pub modality: Modality,
    /// Whether the relation describes a single or recurring fact.
    pub recurrence: Recurrence,
}

/// The extracted graph for one stored memory, keyed by its id — the write-side
/// analogue of [`RetrievedMemory::graph`].
///
/// [`RetrievedMemory::graph`]: super::RetrievedMemory::graph
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryExtraction {
    /// Decimal `WireMemoryId` of the stored memory.
    pub memory_id: String,
    /// What the async extractor produced for this memory.
    pub graph: MemoryGraph,
}

#[cfg(test)]
mod tests {
    use brain_db_sdk::wire::types::{
        EnrichedEntity, EnrichedRelation, EnrichedStatement, TraceModality, TracePolarity,
    };

    use super::*;

    #[test]
    fn nullable_graph_labels_preserve_predicates_and_report_shape() {
        let graph = GraphEnrichment {
            entities: vec![
                EnrichedEntity {
                    id: [1; 16],
                    name: None,
                    type_qname: "brain:Person".into(),
                },
                EnrichedEntity {
                    id: [2; 16],
                    name: Some("Alice".into()),
                    type_qname: "brain:Person".into(),
                },
            ],
            statements: vec![EnrichedStatement {
                id: [3; 16],
                subject_name: None,
                predicate: "worksAt".into(),
                object_label: Some("Acme".into()),
                object_entity_id: Some([4; 16]),
                confidence: 0.5,
                event_at_unix_nanos: None,
                polarity: brain_db_sdk::wire::types::Polarity::Positive,
            }],
            relations: vec![EnrichedRelation {
                from_name: Some("Alice".into()),
                predicate: "employedBy".into(),
                to_name: None,
                polarity: TracePolarity::Denied,
                modality: TraceModality::Scheduled,
            }],
        };
        let projected = MemoryGraph::from_wire(&graph);
        let json = serde_json::to_value(&projected).unwrap();
        assert_eq!(json["entities"][0]["name"], "");
        assert_eq!(json["entities"][1]["name"], "Alice");
        assert_eq!(json["entities"][0]["type_qname"], "brain:Person");
        assert_eq!(json["statements"][0]["subject"], "");
        assert_eq!(json["statements"][0]["predicate"], "worksAt");
        assert_eq!(json["statements"][0]["object"], "Acme");
        assert_eq!(json["statements"][0]["confidence"], 0.5);
        assert_eq!(json["relations"][0]["subject"], "Alice");
        assert_eq!(json["relations"][0]["predicate"], "employedBy");
        assert_eq!(json["relations"][0]["object"], "");
        assert_eq!(json["relations"][0]["polarity"], "negative");
        assert_eq!(json["relations"][0]["modality"], "scheduled");
        assert_eq!(json["relations"][0]["recurrence"], "single");
        let restored: MemoryGraph = serde_json::from_value(json).unwrap();
        assert!(!restored.is_empty());
        assert_eq!(restored.entities.len(), 2);
    }

    #[test]
    fn a_statement_whose_source_reports_no_confidence_carries_none() {
        let view = GraphStatementView {
            subject: "Nate".to_owned(),
            predicate: "own".to_owned(),
            object: "turtles".to_owned(),
            confidence: None,
        };
        let json = serde_json::to_value(&view).unwrap();
        assert!(json.get("confidence").is_none(), "{json}");
        let restored: GraphStatementView = serde_json::from_value(json).unwrap();
        assert_eq!(restored.confidence, None);
    }
}
