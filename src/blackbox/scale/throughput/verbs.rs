//! The verbs the probe can drive: what each one costs the server, what it
//! needs set up before a worker can issue it, and the one request it
//! issues per op.

use brain_db_sdk::wire::types::{
    EntityCreateRequest, EntityResolveRequest, EvidenceRefWire, RelationCreateRequest,
    StatementCreateRequest, StatementKindWire, StatementObjectWire, StatementValueWire,
};
use brain_db_sdk::{new_id, BrainClient, BrainError, EncodeBuilder};

use super::ConcurrentConfig;
use crate::blackbox::scale::{Targets, VerbTarget};

/// Built-in `Person` entity type id (seeded `brain:` schema).
const PERSON_TYPE_ID: u32 = 1;
/// Local predicate name for the STATEMENT_CREATE load. Qualified at the use
/// site with the connection's own namespace (see [`run_one`]) rather than the
/// `brain:` system namespace: `brain:` is always schema'd and declares only
/// the five `behavior_*` predicates, so an explicit STATEMENT_CREATE naming
/// any other `brain:` predicate is (correctly) rejected `PredicateNotInSchema`.
/// The eval's own namespace is schemaless, so the predicate is coined on the
/// fly and a `Fact` with a `Value<text>` object is cumulative — concurrent
/// creates append rather than contending on one supersession chain (which a
/// stateful kind would do).
const STATEMENT_PREDICATE_NAME: &str = "has_name";
/// Seeded symmetric many-to-many relation type.
const RELATION_TYPE: &str = "brain:related_to";

/// The verbs the concurrent probe can drive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TputVerb {
    /// ENCODE — text → memory (WAL fsync bound; group-commit win lives here).
    Encode,
    /// STATEMENT_CREATE — a cumulative Fact on `brain:has_name`.
    StatementCreate,
    /// RELATION_CREATE — a `brain:related_to` edge between two entities.
    RelationCreate,
    /// ENTITY_RESOLVE — tier-1 exact resolve of a known entity.
    EntityResolve,
}

impl TputVerb {
    /// Stable label used in the report and gate names.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            TputVerb::Encode => "encode",
            TputVerb::StatementCreate => "statement_create",
            TputVerb::RelationCreate => "relation_create",
            TputVerb::EntityResolve => "entity_resolve",
        }
    }

    /// Per-shard sustained ops/s floor.
    ///
    /// ENCODE (≥ 5000) and STATEMENT_CREATE (≥ 10K/s per shard) are spec
    /// throughput floors — the §19/02 per-shard ENCODE target and the
    /// combined-acceptance `STATEMENT_CREATE throughput: ≥ 10K/s per shard`
    /// row respectively. RELATION_CREATE and ENTITY_RESOLVE carry no spec
    /// *throughput* floor (they are latency-gated, see
    /// [`TputVerb::latency_target`]), so the floors here are conservative
    /// informational values for the perf signal only. The perf gate is
    /// non-binding off reference hardware regardless.
    #[must_use]
    pub fn target_ops_per_sec(self) -> f64 {
        match self {
            TputVerb::Encode => 5_000.0,
            TputVerb::StatementCreate => 10_000.0,
            TputVerb::RelationCreate => 2_000.0,
            TputVerb::EntityResolve => 10_000.0,
        }
    }

    /// The spec per-verb latency budget this verb is gated against
    /// (`spec/19_benchmarks/06_complete_acceptance.md` §Latency, mirrored in
    /// [`Targets`]). The concurrent probe drives an exact tier-1 resolve, so
    /// ENTITY_RESOLVE maps to the tiers-1–2 budget.
    #[must_use]
    pub fn latency_target(self, targets: &Targets) -> VerbTarget {
        match self {
            TputVerb::Encode => targets.encode,
            TputVerb::StatementCreate => targets.statement_create,
            TputVerb::RelationCreate => targets.relation_create,
            TputVerb::EntityResolve => targets.entity_resolve_tier12,
        }
    }

    /// All four verbs, in a stable order.
    #[must_use]
    pub fn all() -> Vec<TputVerb> {
        vec![
            TputVerb::Encode,
            TputVerb::StatementCreate,
            TputVerb::RelationCreate,
            TputVerb::EntityResolve,
        ]
    }
}

/// What a worker needs to drive its verb. Cheap to clone (ids + a name).
#[derive(Clone)]
pub(super) enum WorkerPlan {
    Encode,
    Resolve(String),
    Statement([u8; 16]),
    Relation([u8; 16], [u8; 16]),
}

/// Shared per-verb setup, indexable per worker.
pub(super) enum Prepared {
    /// No per-worker state (ENCODE).
    Shared(WorkerPlan),
    /// One entity name every worker resolves (ENTITY_RESOLVE).
    Resolve(String),
    /// One subject entity per worker (STATEMENT_CREATE).
    Statement(Vec<[u8; 16]>),
    /// One (from, to) entity pair per worker (RELATION_CREATE).
    Relation(Vec<([u8; 16], [u8; 16])>),
}

impl Prepared {
    pub(super) fn for_worker(&self, w: usize) -> WorkerPlan {
        match self {
            Prepared::Shared(p) => p.clone(),
            Prepared::Resolve(name) => WorkerPlan::Resolve(name.clone()),
            Prepared::Statement(subjects) => WorkerPlan::Statement(subjects[w]),
            Prepared::Relation(pairs) => {
                let (f, t) = pairs[w];
                WorkerPlan::Relation(f, t)
            }
        }
    }
}

/// Verb-specific setup on a single connection before the workers fan out.
/// All-or-nothing: a partial failure returns `Err` so we never hand workers
/// a short per-worker plan.
pub(super) async fn prepare(
    client: &BrainClient,
    verb: TputVerb,
    cfg: &ConcurrentConfig,
) -> Result<Prepared, BrainError> {
    match verb {
        TputVerb::Encode => Ok(Prepared::Shared(WorkerPlan::Encode)),

        TputVerb::EntityResolve => {
            let name = format!("Resolve Target {}", short_hex(client.space_id()));
            create_entity(client, &name).await?;
            Ok(Prepared::Resolve(name))
        }

        TputVerb::StatementCreate => {
            let mut subjects = Vec::with_capacity(cfg.clients);
            for w in 0..cfg.clients {
                let name = format!("Stmt Subject {w} {}", short_hex(client.space_id()));
                subjects.push(create_entity(client, &name).await?);
            }
            Ok(Prepared::Statement(subjects))
        }

        TputVerb::RelationCreate => {
            let mut pairs = Vec::with_capacity(cfg.clients);
            for w in 0..cfg.clients {
                let from = create_entity(
                    client,
                    &format!("Rel From {w} {}", short_hex(client.space_id())),
                )
                .await?;
                let to = create_entity(
                    client,
                    &format!("Rel To {w} {}", short_hex(client.space_id())),
                )
                .await?;
                pairs.push((from, to));
            }
            Ok(Prepared::Relation(pairs))
        }
    }
}

/// Issue one op for the worker's verb.
pub(super) async fn run_one(
    client: &BrainClient,
    plan: &WorkerPlan,
    seq: u64,
) -> Result<(), BrainError> {
    match plan {
        WorkerPlan::Encode => {
            let text = format!("tput encode {} {seq}", short_hex(client.space_id()));
            let req = EncodeBuilder::new(text.as_str()).build();
            client.encode(&req).await?;
            Ok(())
        }
        WorkerPlan::Resolve(name) => {
            let req = EntityResolveRequest {
                candidate_name: name.clone(),
                resolution_context: String::new(),
                entity_type_hint: PERSON_TYPE_ID,
                allow_create: false,
                request_id: new_id(),
                act_as: None,
            };
            client.resolve_entity(&req).await?;
            Ok(())
        }
        WorkerPlan::Statement(subject) => {
            let req = StatementCreateRequest {
                session_id: 0,
                kind: StatementKindWire::Fact,
                subject: *subject,
                predicate: format!("{}:{STATEMENT_PREDICATE_NAME}", client.namespace()),
                object: StatementObjectWire::Value(StatementValueWire::Text(format!("name-{seq}"))),
                confidence: 0.9,
                evidence: EvidenceRefWire::Inline(Vec::new()),
                extractor_id: 0,
                // Distinct valid_from per op keeps cumulative rows distinct.
                valid_from_unix_nanos: unix_nanos_now().saturating_add(seq),
                valid_to_unix_nanos: 0,
                event_at_unix_nanos: 0,
                schema_version: 0,
                request_id: new_id(),
                act_as: None,
            };
            client.create_statement(&req).await?;
            Ok(())
        }
        WorkerPlan::Relation(from, to) => {
            let req = RelationCreateRequest {
                session_id: 0,
                relation_type: RELATION_TYPE.to_string(),
                from_entity: *from,
                to_entity: *to,
                properties_blob: Vec::new(),
                evidence: EvidenceRefWire::Inline(Vec::new()),
                extractor_id: 0,
                confidence: 0.9,
                valid_from_unix_nanos: unix_nanos_now().saturating_add(seq),
                valid_to_unix_nanos: 0,
                request_id: new_id(),
                act_as: None,
            };
            client.create_relation(&req).await?;
            Ok(())
        }
    }
}

/// Create a Person entity and return its id.
async fn create_entity(client: &BrainClient, name: &str) -> Result<[u8; 16], BrainError> {
    let resp = client
        .create_entity(&EntityCreateRequest {
            session_id: 0,
            entity_type_id: PERSON_TYPE_ID,
            canonical_name: name.to_string(),
            aliases: Vec::new(),
            attributes_blob: Vec::new(),
            request_id: new_id(),
            act_as: None,
        })
        .await?;
    Ok(resp.entity_id)
}

/// First 12 hex chars of a 16-byte id — a compact, collision-free marker.
fn short_hex(id: [u8; 16]) -> String {
    let mut s = String::with_capacity(12);
    for b in id.iter().take(6) {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn unix_nanos_now() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_verbs_have_distinct_labels() {
        let labels: Vec<&str> = TputVerb::all().iter().map(|v| v.label()).collect();
        let mut deduped = labels.clone();
        deduped.sort_unstable();
        deduped.dedup();
        assert_eq!(labels.len(), deduped.len(), "labels must be unique");
        assert_eq!(labels.len(), 4);
    }

    #[test]
    fn statement_create_throughput_floor_is_spec_10k() {
        // Combined-acceptance §Throughput: STATEMENT_CREATE ≥ 10K/s per shard.
        assert_eq!(TputVerb::StatementCreate.target_ops_per_sec(), 10_000.0);
        // ENCODE keeps its §19/02 per-shard floor.
        assert_eq!(TputVerb::Encode.target_ops_per_sec(), 5_000.0);
    }

    #[test]
    fn latency_target_maps_each_verb_to_its_spec_budget() {
        let t = Targets::default();
        // Typed-graph writes: 1 ms / 5 ms.
        assert_eq!(
            TputVerb::StatementCreate.latency_target(&t).p50_ms,
            t.statement_create.p50_ms
        );
        assert_eq!(
            TputVerb::RelationCreate.latency_target(&t).p99_ms,
            t.relation_create.p99_ms
        );
        // Exact tier-1 resolve is gated by the tiers-1–2 budget.
        assert_eq!(
            TputVerb::EntityResolve.latency_target(&t).p50_ms,
            t.entity_resolve_tier12.p50_ms
        );
        assert_eq!(TputVerb::Encode.latency_target(&t).p50_ms, t.encode.p50_ms);
    }
}
