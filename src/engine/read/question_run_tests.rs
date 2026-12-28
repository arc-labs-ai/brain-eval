use super::*;
use crate::bench::core::outcome::AnswerKind;
use crate::domain::QuestionType;
use crate::engine::ingest::failed_question_result;
use crate::report::run_report::ReadReport;
use brain_db_sdk::wire::types::{
    Capped, CheckedSourcesWire, CheckedStopWire, ClaimRelationWire, ClaimValueWire, EntityRefWire,
    OccurrenceQuote, PathAnchorWire, PathCompletionWire, PathDirectionWire, PathEdgeEvidenceWire,
    PathEdgeWire, PathMemoryWire, PathView, RelationClassWire,
};

fn outcome(judge_tokens: Option<u64>) -> QuestionRun {
    let instance = EvalInstance {
        asked_at: None,
        evidence: crate::bench::datasets::Evidence::Unknown,
        question_id: "q1".into(),
        question: "Where?".into(),
        answer: "Acme".into(),
        question_type: QuestionType::SingleHop,
        dataset_category: None,
        conversation_id: None,
        sessions: Vec::new().into(),
    };
    QuestionRun {
        result: failed_question_result(&instance, "read refused".into(), false),
        retrieved: vec![RetrievedMemory {
            attachments: Vec::new(),
            claims: Vec::new(),
            exchange: Vec::new(),
            memory_id: "42".into(),
            text: "evidence".into(),
            created_at: None,
            ingested_at: 1,
            assertion: None,
            similarity_score: 0.5,
            fused_score: 0.25,
            rerank_score: None,
            confidence: 0.75,
            contributing_retrievers: vec!["semantic".into()],
            graph: None,
        }],
        sets: Default::default(),
        paths: Default::default(),
        checked_answer: None,
        fail_stage: Some(FailStage::Unattributed),
        recall_trace: None,
        premise: Some(Premise::Contradicted),
        plan_trace: Some(PlanTrace {
            trace_text: "trace evidence".into(),
            total_latency_ms: 1.5,
        }),
        judge_tokens,
        heuristic_fallback: false,
        reader_context_tokens: 0,
    }
}

#[test]
fn question_run_transfer_preserves_error_and_evidence_without_copying_memories() {
    let run = outcome(None);
    let memories = run.retrieved.as_ptr();
    let mut spend = GradingSpend::default();
    spend.push(run.judge_tokens());
    let (record, result) = run.into_record_and_result();
    assert_eq!(spend.total(), None);
    assert_eq!(record.retrieved.as_ptr(), memories);
    assert_eq!(record.retrieved[0].memory_id, "42");
    assert!(matches!(record.fail_stage, Some(FailStage::Unattributed)));
    assert_eq!(record.premise, Some(Premise::Contradicted));
    let json = serde_json::to_value(&record).expect("serialize question record");
    assert_eq!(json["premise"], "contradicted");
    assert_eq!(record.plan_trace.unwrap().trace_text, "trace evidence");
    assert_eq!(result.question_id, "q1");
    assert_eq!(record.result.question_id, result.question_id);
    assert_eq!(record.result.judge_reasoning, "read refused");
    assert!(result.retrieval_failed);
}

#[test]
fn question_run_transfer_keeps_measured_zero_distinct_from_unknown() {
    for expected in [Some(0), Some(9), None] {
        let run = outcome(expected);
        let mut spend = GradingSpend::default();
        spend.push(run.judge_tokens());
        let (_record, result) = run.into_record_and_result();
        assert_eq!(spend.total(), expected);
        assert_eq!(result.answer_kind, AnswerKind::Error);
    }
}

#[test]
fn eval_report_paths_round_trip_through_the_completed_checkpoint_and_report() {
    let entity = |id| EntityRefWire {
        id: [id; 16],
        name: None,
        kind: None,
    };
    let relation = |label: &str| ClaimRelationWire {
        class: RelationClassWire::Declared,
        label: label.into(),
    };
    let source_id = (7_u128 << 96) | 42;
    let edges = Capped::new(vec![
        PathEdgeWire {
            evidence: PathEdgeEvidenceWire::Claim {
                statement_id: [3; 16],
            },
            relation: relation("p"),
            direction: PathDirectionWire::Backward,
            from: entity(1),
            to: ClaimValueWire::Entity {
                entity: entity(2),
                classes: Capped::default(),
            },
            memories: Capped::new(vec![PathMemoryWire {
                memory_id: source_id,
                quote: Some(OccurrenceQuote::new("evidence".into()).unwrap()),
            }])
            .unwrap(),
        },
        PathEdgeWire {
            evidence: PathEdgeEvidenceWire::Claim {
                statement_id: [4; 16],
            },
            relation: relation("q"),
            direction: PathDirectionWire::Forward,
            from: entity(2),
            to: ClaimValueWire::Quantity {
                value: "12".into(),
                high: None,
                unit: None,
            },
            memories: Capped::new(vec![PathMemoryWire {
                memory_id: source_id,
                quote: None,
            }])
            .unwrap(),
        },
    ])
    .unwrap();
    let path = PathView::new(
        PathAnchorWire {
            entity: entity(1),
            operand: 0,
            ambiguous: false,
        },
        edges,
        PathCompletionWire::Complete,
        0.0,
        0,
    )
    .unwrap();
    let expected = Paths::new(Capped::new(vec![path]).unwrap()).unwrap();
    let mut run = outcome(None);
    run.paths = expected.clone();
    run.retrieved[0].memory_id = source_id.to_string();

    let checkpoint = serde_json::to_vec(&run).expect("serialize completed checkpoint");
    let restored: QuestionRun = serde_json::from_slice(&checkpoint).expect("restore checkpoint");
    assert_eq!(restored.paths, expected);
    let paths = restored.paths.as_ptr();
    let (record, _) = restored.into_record_and_result();
    assert_eq!(record.paths.as_ptr(), paths);

    let report = ReadReport {
        per_question: vec![record],
        ..ReadReport::default()
    };
    let json = serde_json::to_value(&report).expect("serialize read report");
    assert_eq!(
        json["per_question"][0]["paths"],
        serde_json::to_value(&expected).unwrap()
    );
    let restored: ReadReport = serde_json::from_value(json).expect("deserialize read report");
    assert_eq!(restored.per_question[0].paths, expected);
    assert_eq!(
        restored.per_question[0].retrieved[0].memory_id,
        source_id.to_string()
    );
}

#[test]
fn eval_report_paths_default_to_empty_in_old_checkpoint_and_record() {
    let checkpoint = serde_json::to_value(outcome(None)).expect("serialize path-free checkpoint");
    assert!(checkpoint.get("paths").is_none());
    let restored: QuestionRun =
        serde_json::from_value(checkpoint).expect("restore older checkpoint");
    assert!(restored.paths.is_empty());

    let (record, _) = restored.into_record_and_result();
    let json = serde_json::to_value(record).expect("serialize path-free record");
    assert!(json.get("paths").is_none());
    let restored: QuestionRecord = serde_json::from_value(json).expect("restore older record");
    assert!(restored.paths.is_empty());
}

#[test]
fn checked_answer_report_preserves_complete_and_incomplete_dispositions() {
    let source = (3_u128 << 92) | 42;
    for answer in [
        CheckedAnswerWire::Count {
            count: 2,
            sources: CheckedSourcesWire::new(vec![source]).unwrap(),
        },
        CheckedAnswerWire::Incomplete {
            reason: CheckedStopWire::PageBudget,
        },
        CheckedAnswerWire::Ambiguous,
    ] {
        let mut run = outcome(None);
        run.checked_answer = Some(Box::new(answer.clone()));
        let bytes = serde_json::to_vec(&run).expect("serialize checked checkpoint");
        let resumed: QuestionRun = serde_json::from_slice(&bytes).expect("read checked checkpoint");
        let allocation = resumed.checked_answer.as_deref().unwrap() as *const CheckedAnswerWire;
        let (record, _) = resumed.into_record_and_result();
        assert_eq!(
            record.checked_answer.as_deref().unwrap() as *const CheckedAnswerWire,
            allocation
        );

        let report = ReadReport {
            per_question: vec![record],
            ..ReadReport::default()
        };
        let json = serde_json::to_value(&report).expect("serialize checked report");
        assert_eq!(
            json["per_question"][0]["checked_answer"],
            serde_json::to_value(&answer).unwrap()
        );
        let resumed: ReadReport = serde_json::from_value(json).expect("read checked report");
        assert_eq!(
            resumed.per_question[0].checked_answer.as_deref(),
            Some(&answer)
        );
    }
}

#[test]
fn checked_answer_report_omits_the_field_for_older_checkpoints_and_records() {
    let json = serde_json::to_value(outcome(None)).expect("serialize discovery checkpoint");
    assert!(json.get("checked_answer").is_none());
    let restored: QuestionRun = serde_json::from_value(json).expect("read older checkpoint");
    assert!(restored.checked_answer.is_none());

    let (record, _) = restored.into_record_and_result();
    let json = serde_json::to_value(&record).expect("serialize discovery report");
    assert!(json.get("checked_answer").is_none());
    let restored: QuestionRecord = serde_json::from_value(json).expect("read older report");
    assert!(restored.checked_answer.is_none());
}
