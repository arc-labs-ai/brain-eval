//! Typed-graph functional acceptance suite ("E2").
//!
//! The core suite ([`super`]) covers the cognitive primitives
//! (ENCODE / RECALL / FORGET / TXN). This module covers the typed-graph
//! half of the v1.0 acceptance doc (`spec/19_benchmarks/06_complete_acceptance.md`):
//! schema, entity, statement, relation, and async extraction.
//!
//! Every scenario drives a live `brain-server` through the SDK with real
//! assertions and a meaningful failure `detail`. Two rules keep reruns
//! from colliding on persistent, additive typed-graph state:
//!
//! - Markers (entity / statement names) are suffixed with the hex of a
//!   fresh space id, like the cognitive scenarios.
//! - Schema namespaces are suffixed with that same hex, because
//!   `SCHEMA_UPLOAD` is additive and persists across the run.
//!
//! The seeded `brain:` system namespace is active from byte zero, so the
//! entity / statement / relation scenarios use the built-in types
//! (`Person = EntityTypeId(1)`) and predicates (`brain:works_at`) directly —
//! only the schema scenario uploads a fresh user namespace.

use brain_db_sdk::wire::types::EntityCreateRequest;
use brain_db_sdk::CallOptions;

use super::ScenarioOutcome;
use crate::client::harness::{BrainEvalHarness, HarnessError};
use crate::client::server::ServerHandle;

pub mod entity;
pub mod entity_merge;
pub mod extraction;
pub mod provenance;
pub mod read_introspect;
pub mod relation;
pub mod relation_traverse;
pub mod resolution_breadth;
pub mod scaffolds;
pub mod schema;
pub mod schema_drop;
pub mod statement;
pub mod statement_depth;

pub use entity::entity_lifecycle;
pub use entity_merge::entity_merge_unmerge;
pub use extraction::extraction_pipeline;
pub use provenance::provenance_versioning;
pub use read_introspect::read_introspection;
pub use relation::relation_lifecycle;
pub use relation_traverse::relation_traversal;
pub use resolution_breadth::resolution_breadth;
pub use scaffolds::run_typed_graph_scaffolds;
pub use schema::schema_lifecycle;
pub use schema_drop::schema_drop;
pub use statement::statement_lifecycle;
pub use statement_depth::statement_depth;

/// Built-in `Person` entity type id, seeded by the `brain:` system schema
/// at byte zero (see `crates/brain-metadata/src/system_schema/schema.brain`).
/// Source order in that file pins it: `Person = EntityTypeId(1)`.
const PERSON_TYPE_ID: u32 = 1;

/// Create a `Person` entity under `canonical`, returning its id.
///
/// The seed every scenario that needs a subject, a relation endpoint or a
/// resolution target starts from. `canonical` carries the run's marker
/// suffix, so the entity is this run's and no earlier run resolves to it.
async fn make_person(h: &BrainEvalHarness, canonical: &str) -> Result<[u8; 16], HarnessError> {
    Ok(h.client()
        .create_entity(
            &EntityCreateRequest {
                session_id: 0,
                entity_type_id: PERSON_TYPE_ID,
                canonical_name: canonical.to_string(),
                aliases: Vec::new(),
                attributes_blob: Vec::new(),
                act_as: None,
            },
            &CallOptions::default(),
        )
        .await?
        .value
        .entity_id)
}

/// Run the typed-graph ("E2") functional acceptance scenarios against
/// `server`. Mirrors [`super::run_core_scenarios`].
pub async fn run_typed_graph_scenarios(server: &ServerHandle) -> Vec<ScenarioOutcome> {
    vec![
        schema_lifecycle(server).await,
        schema_drop(server).await,
        entity_lifecycle(server).await,
        entity_merge_unmerge(server).await,
        resolution_breadth(server).await,
        statement_lifecycle(server).await,
        statement_depth(server).await,
        provenance_versioning(server).await,
        relation_lifecycle(server).await,
        relation_traversal(server).await,
        read_introspection(server).await,
        extraction_pipeline(server).await,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_person_type_id_matches_system_schema() {
        // Source order in schema.brain pins Person = EntityTypeId(1).
        assert_eq!(PERSON_TYPE_ID, 1);
    }
}
