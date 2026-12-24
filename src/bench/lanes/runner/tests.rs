use super::aggregate::list_noise_floor;
use super::trace::{dropped_gold, gold_in_some_lane, project_trace, score_lists};
use super::*;
use crate::bench::lanes::metrics::lane_metrics;
use brain_db_sdk::wire::types::{RecallCandidateKind, RecallTrace, RecallTraceRetrieverStatus};
use brain_db_sdk::wire::types::{
    RecallTraceAssembly, RecallTraceCandidate, RecallTraceEmbed, RecallTraceFilterChain,
    RecallTraceFusion, RecallTraceFusionItem, RecallTraceResolution, RecallTraceResolutionOutcome,
    RecallTraceRetriever,
};
use std::collections::BTreeSet;

fn trace_fixture(retrievers: Vec<RecallTraceRetriever>) -> RecallTrace {
    RecallTrace {
        occurrence: brain_db_sdk::wire::types::RecallTraceOccurrence::default(),
        retrievers,
        space_reads: vec![],
        filter_chain: RecallTraceFilterChain {
            before: 0,
            after_salience: 0,
            after_type: 0,
            after_temporal: 0,
            after_confidence: 0,
            after_tombstone: 0,
            after_supersession: 0,
            after_as_of: 0,
            after_summary: 0,
            after_limit: 0,
            dropped_by_salience: vec![],
            dropped_by_type: vec![],
            dropped_by_temporal: vec![],
            dropped_by_confidence: vec![],
            dropped_by_tombstone: vec![],
            dropped_by_supersession: vec![],
            dropped_by_as_of: vec![],
            dropped_by_summary: vec![],
            dropped_by_limit: vec![],
        },
        rerank: None,
        diagnostics: Default::default(),
        total_latency_ms: 0.0,
        plan_micros: None,
        plan_stats_micros: None,
        plan_bind_micros: None,
        fusion: None,
        assembly: RecallTraceAssembly {
            graph_only: vec![],
            statement_sourced: vec![],
            projector_dropped: vec![],
            order_into_resolution: vec![],
        },
        resolution: RecallTraceResolution {
            outcome: RecallTraceResolutionOutcome::NotDeclared,
            gaps: vec![],
        },
        embed: RecallTraceEmbed {
            cue_latency_ms: 0.0,
            query_latency_ms: 0.0,
            query_reused_cue: false,
            query_hedge_fired: false,
            query_hedge_won: false,
            semantic_unavailable: false,
        },
        walk: None,
    }
}

fn statement_lane(lane: RecallTraceLane, item_id: u128, score: f32) -> RecallTraceRetriever {
    RecallTraceRetriever {
        name: RetrieverNameWire::Statement,
        lane,
        status: RecallTraceRetrieverStatus::Success,
        status_detail: String::new(),
        latency_ms: 1.0,
        candidate_count: 1,
        candidates: vec![RecallTraceCandidate {
            item_id,
            kind: RecallCandidateKind::Memory,
            text: "evidence memory".into(),
            score,
        }],
    }
}

fn statement_trace() -> RecallTrace {
    let mut trace = trace_fixture(vec![statement_lane(
        RecallTraceLane::StatementLexical,
        42,
        0.75,
    )]);
    trace.retrievers.extend(empty_retrievers());
    trace.fusion = Some(RecallTraceFusion {
        items: vec![RecallTraceFusionItem {
            memory_id: 42,
            rrf_score: 0.015625,
            lane_scores: vec![(RetrieverNameWire::Statement, 0.75)],
        }],
    });

    trace
}

#[test]
fn run_report_projects_statement_lane_and_fusion_score() {
    let trace = statement_trace();
    let projected = project_trace(&trace, &[42]);

    assert_eq!(
        projected.lists.get(&ScoredList::StatementLexical),
        Some(&vec![42])
    );
    assert!(projected.lists[&ScoredList::TypedGraph].is_empty());
    let metrics =
        score_lists(&projected.lists, &BTreeSet::from([42]), 10).expect("fixture has gold");
    assert_eq!(metrics["statement_lexical"].recall_at_1, 1.0);
    for lane in ["semantic", "memory_lexical", "typed_graph"] {
        assert_eq!(metrics[lane].recall_at_1, 0.0);
    }
    assert_eq!(projected.lanes["statement_lexical"].memory_candidates, 1);
    let candidates = &projected.lane_candidates["statement_lexical"];
    assert_eq!(candidates.len(), 1);
    assert_eq!((candidates[0].item_id, candidates[0].score), (42, 0.75));
    assert!(projected.lane_candidates["typed_graph"].is_empty());
    assert_eq!(projected.fused_candidates.len(), 1);
    let fused = &projected.fused_candidates[0];
    assert_eq!(fused.memory_id, 42);
    assert_eq!(
        fused.lane_scores,
        BTreeMap::from([("statement".into(), 0.75)])
    );
}

fn empty_retrievers() -> Vec<RecallTraceRetriever> {
    [
        (RetrieverNameWire::Semantic, RecallTraceLane::Semantic),
        (RetrieverNameWire::Lexical, RecallTraceLane::MemoryLexical),
        (RetrieverNameWire::Graph, RecallTraceLane::TypedGraph),
    ]
    .into_iter()
    .map(|(name, lane)| RecallTraceRetriever {
        name,
        lane,
        status: RecallTraceRetrieverStatus::Success,
        status_detail: String::new(),
        latency_ms: 0.0,
        candidate_count: 0,
        candidates: vec![],
    })
    .collect()
}

#[test]
fn run_report_omits_untraced_statement_lane() {
    let trace = trace_fixture(empty_retrievers());
    let projected = project_trace(&trace, &[]);
    let metrics =
        score_lists(&projected.lists, &BTreeSet::from([42]), 10).expect("fixture has gold");

    for (list, id) in [
        (ScoredList::StatementLexical, "statement_lexical"),
        (ScoredList::StatementVector, "statement_vector"),
        (ScoredList::Hype, "hype"),
    ] {
        assert!(!projected.lists.contains_key(&list));
        assert!(!projected.lanes.contains_key(id));
        assert!(!projected.lane_candidates.contains_key(id));
        assert!(!metrics.contains_key(id));
    }
    assert_eq!(metrics.len(), 5);
}

#[test]
fn run_report_scores_each_statement_family_lane_on_its_own() {
    let mut trace = statement_trace();
    trace
        .retrievers
        .push(statement_lane(RecallTraceLane::StatementVector, 7, 0.5));
    trace
        .retrievers
        .push(statement_lane(RecallTraceLane::Hype, 42, 0.9));
    let projected = project_trace(&trace, &[42]);

    assert_eq!(projected.lists[&ScoredList::StatementLexical], vec![42]);
    assert_eq!(projected.lists[&ScoredList::StatementVector], vec![7]);
    assert_eq!(projected.lists[&ScoredList::Hype], vec![42]);
    let metrics =
        score_lists(&projected.lists, &BTreeSet::from([42]), 10).expect("fixture has gold");
    assert_eq!(metrics["hype"].recall_at_1, 1.0);
    assert_eq!(metrics["statement_vector"].recall_at_1, 0.0);
    assert_eq!(projected.lane_candidates["hype"][0].score, 0.9);
    assert_eq!(projected.lanes["statement_vector"].memory_candidates, 1);
}

#[test]
fn run_report_records_a_non_retriever_lane_without_scoring_it() {
    let mut trace = statement_trace();
    trace
        .retrievers
        .push(statement_lane(RecallTraceLane::StatementSubject, 42, 0.4));
    let projected = project_trace(&trace, &[42]);

    assert_eq!(projected.lanes["statement_subject"].memory_candidates, 1);
    assert_eq!(projected.lane_candidates["statement_subject"].len(), 1);
    let metrics =
        score_lists(&projected.lists, &BTreeSet::from([42]), 10).expect("fixture has gold");
    assert!(!metrics.contains_key("statement_subject"));
}

#[test]
fn run_report_attributes_gold_withheld_by_salience_and_summary() {
    use brain_db_sdk::wire::types::{RankedItemKindWire, RecallTraceDroppedId};
    let mut trace = statement_trace();
    let dropped = |id| RecallTraceDroppedId {
        kind: RankedItemKindWire::Memory,
        id,
    };
    trace.filter_chain.dropped_by_salience = vec![dropped(42), dropped(9)];
    trace.filter_chain.dropped_by_summary = vec![dropped(43)];
    let dropped = dropped_gold(&trace, &BTreeSet::from([42, 43]));

    assert_eq!(
        dropped,
        BTreeMap::from([
            ("salience".to_owned(), vec![42]),
            ("summary".to_owned(), vec![43]),
        ])
    );
}

#[test]
fn run_report_omits_untraced_graph_lane() {
    let mut trace = statement_trace();
    trace
        .retrievers
        .retain(|lane| lane.lane != RecallTraceLane::TypedGraph);
    let projected = project_trace(&trace, &[42]);
    let metrics =
        score_lists(&projected.lists, &BTreeSet::from([42]), 10).expect("fixture has gold");

    assert!(
        !metrics.contains_key("typed_graph"),
        "absent typed-graph lane has no metric"
    );
    for lane in [
        "semantic",
        "memory_lexical",
        "statement_lexical",
        "fused",
        "returned",
    ] {
        assert!(metrics.contains_key(lane), "missing {lane} metric");
    }
}

#[test]
fn run_report_noise_floor_uses_only_measured_repetitions() {
    let mut observations = [QuestionObservation {
        question_id: "sample-0001".into(),
        category: None,
        repetition: 0,
        gold_memory_ids: vec![42],
        metrics: BTreeMap::new(),
        lanes: BTreeMap::new(),
        returned: vec![],
        gold_dropped_by: BTreeMap::new(),
        gold_in_some_lane: false,
        fused_candidates: vec![],
        lane_candidates: BTreeMap::new(),
    }];
    assert!(
        list_noise_floor(ScoredList::Hype, 2, &observations).is_empty(),
        "unmeasured hype lane has no noise floor"
    );

    let metric = lane_metrics(&[7, 42], &BTreeSet::from([42]), 10).expect("fixture has gold");
    observations[0].metrics.insert("hype".into(), metric);
    let noise_floor = list_noise_floor(ScoredList::Hype, 2, &observations);
    assert_eq!(noise_floor["mrr"].mean, metric.mrr);
}

#[test]
fn run_report_gold_in_some_lane_counts_statement_before_fusion() {
    let mut trace = statement_trace();
    let gold = BTreeSet::from([42]);
    trace.fusion = None;
    let projected = project_trace(&trace, &[]);
    assert!(
        gold_in_some_lane(&projected.lists, &gold),
        "statement lane surfaced gold"
    );

    let mut trace = statement_trace();
    trace
        .retrievers
        .retain(|lane| lane.name != RetrieverNameWire::Statement);
    let projected = project_trace(&trace, &[42]);
    assert_eq!(projected.lists[&ScoredList::Fused], vec![42]);
    assert_eq!(projected.lists[&ScoredList::Returned], vec![42]);
    assert!(
        !gold_in_some_lane(&projected.lists, &gold),
        "gold appears only after fusion"
    );
}

#[test]
fn run_report_retriever_lists_are_named_for_their_lane() {
    for lane in [
        RecallTraceLane::Semantic,
        RecallTraceLane::MemoryLexical,
        RecallTraceLane::TypedGraph,
        RecallTraceLane::StatementLexical,
        RecallTraceLane::StatementVector,
        RecallTraceLane::Hype,
    ] {
        let list = ScoredList::for_lane(lane).expect("retriever lane is scored");
        assert_eq!(list.id(), lane_name(lane));
        assert!(ScoredList::LANES.contains(&list));
    }
}

#[test]
fn run_report_scored_lists_have_distinct_ids() {
    let ids = ScoredList::ALL
        .iter()
        .map(|list| list.id())
        .collect::<BTreeSet<_>>();
    assert_eq!(ids.len(), ScoredList::ALL.len());
}

#[test]
fn run_report_scored_list_ids_are_stable() {
    assert_eq!(ScoredList::Semantic.id(), "semantic");
    assert_eq!(ScoredList::MemoryLexical.id(), "memory_lexical");
    assert_eq!(ScoredList::TypedGraph.id(), "typed_graph");
    assert_eq!(ScoredList::StatementLexical.id(), "statement_lexical");
    assert_eq!(ScoredList::StatementVector.id(), "statement_vector");
    assert_eq!(ScoredList::Hype.id(), "hype");
    assert_eq!(ScoredList::Fused.id(), "fused");
    assert_eq!(ScoredList::Returned.id(), "returned");
}
