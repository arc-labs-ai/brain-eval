//! The extracted typed-graph payload, as attached to a retrieved memory on
//! the read side and to a stored memory on the write side.

use serde::{Deserialize, Serialize};

use brain_db_sdk::wire::types::GraphEnrichment;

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
    #[serde(default)]
    pub entities: Vec<GraphEntityView>,
    /// Typed statements (subject → predicate → object).
    #[serde(default)]
    pub statements: Vec<GraphStatementView>,
    /// Typed relations (subject → predicate → object).
    #[serde(default)]
    pub relations: Vec<GraphRelationView>,
}

impl MemoryGraph {
    /// Project the SDK's [`GraphEnrichment`] into the report shape.
    #[must_use]
    pub fn from_wire(g: &GraphEnrichment) -> Self {
        Self {
            entities: g
                .entities
                .iter()
                .map(|e| GraphEntityView {
                    name: e.name.clone(),
                    type_qname: e.type_qname.clone(),
                })
                .collect(),
            statements: g
                .statements
                .iter()
                .map(|s| GraphStatementView {
                    subject: s.subject_name.clone(),
                    predicate: s.predicate.clone(),
                    object: s.object_label.clone(),
                    confidence: s.confidence,
                })
                .collect(),
            relations: g
                .relations
                .iter()
                .map(|r| GraphRelationView {
                    subject: r.from_name.clone(),
                    predicate: r.predicate.clone(),
                    object: r.to_name.clone(),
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
    /// Extraction confidence.
    pub confidence: f32,
}

/// A typed relation flattened to its two endpoint names + connecting predicate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphRelationView {
    /// Source endpoint display name.
    pub subject: String,
    /// Predicate qname.
    pub predicate: String,
    /// Target endpoint display name.
    pub object: String,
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
