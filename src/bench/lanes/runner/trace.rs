//! Projecting a RECALL trace into scored lists, lane outcomes and gold drops.

use std::collections::{BTreeMap, BTreeSet};

use brain_db_sdk::wire::types::{RecallCandidateKind, RecallTrace, RecallTraceRetrieverStatus};

use super::{
    lane_name, retriever_family_name, FusedCandidate, LaneCandidate, LaneTrace, ScoredList,
};
use crate::bench::lanes::metrics::{lane_metrics, LaneMetrics};

pub struct TraceLists {
    pub lists: BTreeMap<ScoredList, Vec<u128>>,
    pub lanes: BTreeMap<String, LaneTrace>,
    pub lane_candidates: BTreeMap<String, Vec<LaneCandidate>>,
    pub fused_candidates: Vec<FusedCandidate>,
}

pub fn project_trace(trace: &RecallTrace, returned: &[u128]) -> TraceLists {
    let mut lists: BTreeMap<ScoredList, Vec<u128>> = BTreeMap::new();
    let mut lanes = BTreeMap::new();
    let mut lane_candidates: BTreeMap<String, Vec<LaneCandidate>> = BTreeMap::new();
    for entry in &trace.retrievers {
        let lane = lane_name(entry.lane);
        let mut counts = [0_usize; 4];
        let ranked = entry
            .candidates
            .iter()
            .filter_map(|candidate| {
                let index = match candidate.kind {
                    RecallCandidateKind::Memory => 0,
                    RecallCandidateKind::Statement => 1,
                    RecallCandidateKind::Entity => 2,
                    RecallCandidateKind::Relation => 3,
                };
                counts[index] += 1;
                (candidate.kind == RecallCandidateKind::Memory).then_some(candidate.item_id)
            })
            .collect::<Vec<_>>();
        if let Some(list) = ScoredList::for_lane(entry.lane) {
            lists.insert(list, ranked);
        }
        lanes.insert(
            lane.to_owned(),
            LaneTrace {
                status: status_name(entry.status).to_owned(),
                status_detail: entry.status_detail.clone(),
                candidate_count: entry.candidate_count,
                memory_candidates: counts[0],
                statement_candidates: counts[1],
                entity_candidates: counts[2],
                relation_candidates: counts[3],
                latency_ms: entry.latency_ms,
            },
        );
        lane_candidates.insert(
            lane.to_owned(),
            entry
                .candidates
                .iter()
                .map(|c| LaneCandidate {
                    item_id: c.item_id,
                    kind: candidate_kind_name(c.kind).to_owned(),
                    score: c.score,
                })
                .collect(),
        );
    }
    let fused = trace.fusion.as_ref().map_or_else(Vec::new, |fusion| {
        fusion.items.iter().map(|item| item.memory_id).collect()
    });
    let fused_candidates = trace.fusion.as_ref().map_or_else(Vec::new, |fusion| {
        fusion
            .items
            .iter()
            .map(|item| FusedCandidate {
                memory_id: item.memory_id,
                lane_scores: item
                    .lane_scores
                    .iter()
                    .map(|(name, score)| (retriever_family_name(*name).to_owned(), *score))
                    .collect(),
            })
            .collect()
    });
    lists.insert(ScoredList::Fused, fused);
    lists.insert(ScoredList::Returned, returned.to_vec());
    TraceLists {
        lists,
        lanes,
        lane_candidates,
        fused_candidates,
    }
}

pub fn gold_in_some_lane(lists: &BTreeMap<ScoredList, Vec<u128>>, gold: &BTreeSet<u128>) -> bool {
    ScoredList::LANES
        .iter()
        .filter_map(|list| lists.get(list))
        .any(|ids| ids.iter().any(|id| gold.contains(id)))
}

pub fn score_lists(
    lists: &BTreeMap<ScoredList, Vec<u128>>,
    gold: &BTreeSet<u128>,
    depth: usize,
) -> Option<BTreeMap<String, LaneMetrics>> {
    let mut metrics = BTreeMap::new();
    for list in ScoredList::ALL {
        // An absent pre-fusion lane yields no figure. Fused and Returned are always scored.
        let values = match lists.get(&list) {
            Some(values) => values,
            None if matches!(list, ScoredList::Fused | ScoredList::Returned) => {
                unreachable!("trace projection always inserts fused and returned lists")
            }
            None => continue,
        };
        metrics.insert(list.id().to_owned(), lane_metrics(values, gold, depth)?);
    }
    Some(metrics)
}

fn status_name(status: RecallTraceRetrieverStatus) -> &'static str {
    match status {
        RecallTraceRetrieverStatus::Success => "success",
        RecallTraceRetrieverStatus::Skipped => "skipped",
        RecallTraceRetrieverStatus::Timeout => "timeout",
        RecallTraceRetrieverStatus::Failure => "failure",
    }
}

fn candidate_kind_name(kind: RecallCandidateKind) -> &'static str {
    match kind {
        RecallCandidateKind::Memory => "memory",
        RecallCandidateKind::Statement => "statement",
        RecallCandidateKind::Entity => "entity",
        RecallCandidateKind::Relation => "relation",
    }
}

pub fn dropped_gold(
    trace: &brain_db_sdk::wire::types::RecallTrace,
    gold: &BTreeSet<u128>,
) -> BTreeMap<String, Vec<u128>> {
    let fc = &trace.filter_chain;
    let raw: [(&str, Vec<u128>); 9] = [
        (
            "salience",
            fc.dropped_by_salience.iter().map(|item| item.id).collect(),
        ),
        ("type", fc.dropped_by_type.to_vec()),
        ("temporal", fc.dropped_by_temporal.to_vec()),
        ("confidence", fc.dropped_by_confidence.to_vec()),
        ("tombstone", fc.dropped_by_tombstone.to_vec()),
        (
            "supersession",
            fc.dropped_by_supersession
                .iter()
                .map(|item| item.id)
                .collect(),
        ),
        (
            "as_of",
            fc.dropped_by_as_of.iter().map(|item| item.id).collect(),
        ),
        (
            "summary",
            fc.dropped_by_summary.iter().map(|item| item.id).collect(),
        ),
        (
            "limit",
            fc.dropped_by_limit.iter().map(|item| item.id).collect(),
        ),
    ];
    raw.into_iter()
        .filter_map(|(name, ids)| {
            let ids = ids
                .into_iter()
                .filter(|id| gold.contains(id))
                .collect::<Vec<_>>();
            (!ids.is_empty()).then_some((name.to_owned(), ids))
        })
        .collect()
}
