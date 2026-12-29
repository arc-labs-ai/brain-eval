//! Graph rendering, lane budget lines and answer-kind display.

use brain_db_sdk::wire::types::{
    AnswerShapeWire, EnrichedEntity, EnrichedRelation, EnrichedStatement, RecallTraceLane,
    RecallTraceStatementBucket, RecallTraceStop, RecallTraceWork, TraceModality, TracePolarity,
};

use brain_db_sdk::wire::types::RecallTraceLaneBudget;

use super::read::lane_budget_lines;
use super::render::answer_kind_name;
use super::write::{describe_graph_facts, employment_link};
use crate::client::harness::answer_kind;
use crate::client::harness::RecallOutcome;
use crate::report::run_report::MemoryGraph;

fn graph(from: Option<&str>, to: Option<&str>) -> MemoryGraph {
    MemoryGraph::from_wire(&brain_db_sdk::wire::types::GraphEnrichment {
        entities: vec![EnrichedEntity {
            id: [1; 16],
            name: from.map(str::to_owned),
            type_qname: "brain:Person".to_owned(),
        }],
        statements: vec![EnrichedStatement {
            id: [2; 16],
            subject_name: from.map(str::to_owned),
            predicate: "worksAt".to_owned(),
            object_label: to.map(str::to_owned),
            object_entity_id: Some([3; 16]),
            confidence: 0.5,
            event_at_unix_nanos: None,
            polarity: brain_db_sdk::wire::types::Polarity::Positive,
        }],
        relations: vec![EnrichedRelation {
            from_name: from.map(str::to_owned),
            predicate: "employedBy".to_owned(),
            to_name: to.map(str::to_owned),
            polarity: TracePolarity::Affirmed,
            modality: TraceModality::Actual,
        }],
    })
}

#[test]
fn sdk_optional_graph_absent_labels_render_without_inventing_an_employment_link() {
    for (from, to) in [(None, None), (Some("Alice"), None), (None, Some("Acme"))] {
        let graph = graph(from, to);
        assert!(!employment_link(&graph));
        let rendered = describe_graph_facts(&graph);
        assert!(rendered.contains("worksAt"));
        assert!(rendered.contains("employedBy"));
        assert!(!rendered.contains("None"));
        assert!(!rendered.contains("Some("));
    }
}

#[test]
fn sdk_optional_graph_readable_labels_still_prove_the_employment_link() {
    let graph = graph(Some("Alice Johnson"), Some("Acme Corporation"));
    assert!(employment_link(&graph));
    let rendered = describe_graph_facts(&graph);
    assert!(rendered.contains("Alice Johnson --worksAt--> Acme Corporation"));
    assert!(rendered.contains("Alice Johnson --employedBy--> Acme Corporation"));
}

#[test]
fn the_answered_question_lane_is_reported_under_its_own_name() {
    let row = |lane, bucket, consumed, first_stop| RecallTraceLaneBudget {
        lane,
        statement_bucket: bucket,
        backend: None,
        lexical_fallback: None,
        work: RecallTraceWork::Candidates,
        ceiling: 250,
        consumed,
        first_stop,
    };
    let lines = lane_budget_lines(&[
        row(
            RecallTraceLane::StatementVector,
            Some(RecallTraceStatementBucket::Facts),
            3,
            None,
        ),
        row(
            RecallTraceLane::Hype,
            Some(RecallTraceStatementBucket::GeneratedQuestions),
            250,
            Some(RecallTraceStop::CandidateLimit),
        ),
    ]);
    assert_eq!(
        lines,
        [
            "lane statement_vector [facts]: candidates 3/250",
            "lane hype [generated_questions]: candidates 250/250, stopped by candidate_limit",
        ]
    );
}

#[test]
fn sdk_optional_graph_answer_display_uses_the_harness_shape_owner() {
    for (shape, expected) in [
        (AnswerShapeWire::Singular, "Single"),
        (AnswerShapeWire::Scalar, "Single"),
        (AnswerShapeWire::Set, "Many"),
        (AnswerShapeWire::Contested, "Many"),
        (AnswerShapeWire::Empty, "None"),
        (AnswerShapeWire::Passages, "Passages"),
    ] {
        let outcome = RecallOutcome {
            shape,
            memories: Vec::new(),
            sets: Default::default(),
            paths: Default::default(),
            checked_answer: None,
            premise: None,
            denial: None,
            degraded: None,
            latency_ms: 0,
        };
        assert_eq!(answer_kind_name(outcome.answer_kind()), expected);
        assert_eq!(answer_kind_name(answer_kind(shape, 0)), expected);
    }
    for count in [1, 10] {
        assert_eq!(
            answer_kind_name(answer_kind(AnswerShapeWire::Passages, count)),
            "Passages"
        );
    }
    assert_eq!(
        answer_kind_name(answer_kind(AnswerShapeWire::Empty, 2)),
        "None"
    );
}
