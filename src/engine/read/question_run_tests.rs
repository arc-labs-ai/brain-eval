use super::*;
use crate::bench::core::outcome::AnswerKind;
use crate::domain::QuestionType;
use crate::engine::ingest::failed_question_result;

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
        facets: Default::default(),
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
