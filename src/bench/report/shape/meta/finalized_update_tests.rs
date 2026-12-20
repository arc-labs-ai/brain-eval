use super::super::{
    repetition::blocked_test_report, AssemblyRefusal, AssemblyRefusalReason, BenchmarkReport,
};
use super::*;

#[test]
fn every_raw_metadata_update_preserves_finalized_evidence() {
    type Update = fn(BenchmarkMeta) -> Result<BenchmarkMeta, AssemblyRefusal<BenchmarkMeta>>;
    let updates: &[Update] = &[
        |m| m.with_concurrency(2),
        |m| m.with_full_instance_count(99),
        |m| m.with_max_questions(Some(1)),
        |m| m.with_server_version(Some("other".to_owned())),
        |m| m.with_repeat_and_top_k(99, 99),
        |m| m.with_ingest_wait(IngestWaitMode::Ack),
        |m| {
            m.with_corpus_provenance(
                PipelineCodeProvenance::default(),
                QuestionCounts::default(),
                Vec::new(),
            )
        },
        |m| m.with_corpus_caveats(Vec::new()),
        |m| m.with_grading_tokens(Some(0)),
        |m| m.with_execution_evidence(ContractEvidence::default(), TaskCompleteness::default()),
        |m| m.with_task_completeness(TaskCompleteness::default()),
        |m| m.with_repetition_count(99),
        |m| m.with_repeat_scope(RepeatScope::Read),
        |m| m.with_signal_metric(SignalMetric::SubstringRecall),
        |m| m.with_retrieval_only(true),
    ];
    for update in updates {
        let original = blocked_test_report().meta;
        let before = serde_json::to_value(&original).unwrap();
        let refusal = update(original).expect_err("finalized target");
        assert_eq!(refusal.reason(), AssemblyRefusalReason::FinalizedTarget);
        assert_eq!(serde_json::to_value(refusal.original()).unwrap(), before);
        assert!(!refusal.original().task_completeness.meets_publication_bar);
        assert!(refusal
            .original()
            .task_completeness
            .repetition_evidence()
            .unwrap()
            .refusal()
            .unwrap()
            .contains("run 2: 1 conversation(s) failed ingest: middle failed"));
    }
}

#[test]
fn raw_metadata_refuses_task_transplant_before_contract_assignment_and_retains_donor() {
    for execution in [false, true] {
        let raw = BenchmarkReport::measured_repetition_fixture();
        let contract = ContractEvidence::from_results(&raw.per_question, 0);
        assert_eq!(contract.total_errors, 1);
        let before = serde_json::to_value(&raw.meta).unwrap();
        let donor = blocked_test_report().meta.task_completeness;
        let result = if execution {
            raw.meta.with_execution_evidence(contract, donor)
        } else {
            raw.meta.with_task_completeness(donor)
        };
        let refusal = result.expect_err("proof-bearing input");
        assert_eq!(refusal.reason(), AssemblyRefusalReason::FinalizedInput);
        assert_eq!(serde_json::to_value(refusal.original()).unwrap(), before);
        assert!(refusal
            .rejected_task()
            .unwrap()
            .repetition_evidence()
            .unwrap()
            .refusal()
            .unwrap()
            .contains("middle failed"));
        let (original, donor) = refusal.into_parts();
        assert_eq!(original.contract_errors.total_errors, 0);
        assert!(!donor.unwrap().meets_publication_bar);
    }
}
