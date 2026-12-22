//! Measured and synthetic repetition fixtures for report regressions.

use std::iter::once;

use crate::bench::config::RepeatScope;
use crate::bench::score::stats::StabilityReport;

use super::super::{BenchmarkMeta, BenchmarkReport};
use super::{RepetitionEvidence, RunObservation};

#[cfg(test)]
pub fn observe(
    first: &BenchmarkReport,
    rest: &[BenchmarkReport],
    summary: &StabilityReport,
    scope: RepeatScope,
) -> RepetitionEvidence {
    let runs = once(first).chain(rest).map(RunObservation::from_report);
    RepetitionEvidence::observe(runs, rest.len() + 1, summary, scope)
}

/// Synthetic stability-only fixtures do not assert observations from real runs.
#[cfg(test)]
pub fn fixture_evidence(repetitions: usize) -> RepetitionEvidence {
    RepetitionEvidence {
        repetitions,
        blockers: Vec::new(),
        unstable_summary: false,
        unknown_summary: false,
    }
}

#[cfg(test)]
pub fn test_report() -> BenchmarkReport {
    test_report_with_signal(Some(true))
}

#[cfg(test)]
pub fn test_report_with_signal(context_supported: Option<bool>) -> BenchmarkReport {
    test_report_with_judge_temperature(context_supported, None)
}

#[cfg(test)]
pub fn test_report_with_judge_temperature(
    context_supported: Option<bool>,
    judge_temperature: Option<f64>,
) -> BenchmarkReport {
    use super::super::task_completeness;
    use crate::bench::core::outcome::{AnswerKind, QuestionResult, Verdict};
    use crate::bench::score::metrics::compute_full_metrics;
    use crate::domain::QuestionType;
    let result = QuestionResult {
        question_id: "q1".to_owned(),
        question_type: QuestionType::SingleHop,
        dataset_category: None,
        question: "fact?".to_owned(),
        ground_truth: "gold fact".to_owned(),
        system_answer: "gold fact".to_owned(),
        answer_kind: AnswerKind::Single,
        verdict: Verdict::Correct,
        score: 1.0,
        write_latency_ms: 0,
        read_latency_ms: 0,
        tokens_write: 0,
        tokens_read: 0,
        synth_tokens: None,
        memories_retrieved: 1,
        retrieved_memory_contents: vec!["gold fact".to_owned()],
        judge_reasoning: String::new(),
        context_supported,
        context_support_reasoning: String::new(),
        ingestion_failed: false,
        retrieval_failed: false,
        write_attempted: 0,
        write_stored: 0,
        write_deduplicated: 0,
        recall_degraded: None,
        evidence_ranks: None,
    };
    let results = vec![result];
    let meta = BenchmarkMeta::new_with_judge_temperature(
        "fixture",
        "Fixture",
        "",
        "llm:fixture",
        1,
        judge_temperature,
    )
    .repetition_fixture(RepeatScope::Full, 1)
    .with_server_version(Some("fixture-build".to_owned()))
    .expect("known fixture handshake")
    .with_task_completeness(task_completeness(&["q1".to_owned()], &results))
    .expect("raw fixture assembly");
    BenchmarkReport::build(
        meta,
        compute_full_metrics(&results, &[]),
        Vec::new(),
        results,
        Vec::new(),
    )
    .expect("raw fixture assembly")
}

/// A measured three-run fixture whose middle ingest failed.
#[cfg(test)]
pub fn blocked_test_report() -> BenchmarkReport {
    use super::super::{DerivationObservations, IngestObservations, TaskCompleteness};
    let failed = test_report()
        .with_task_completeness(TaskCompleteness::from_observations(
            &[],
            &[],
            IngestObservations::new(1, Some("middle failed".to_owned())),
            DerivationObservations::default(),
        ))
        .expect("raw failed-ingest fixture");
    BenchmarkReport::from_repetitions(
        vec![test_report(), failed, test_report()],
        0.0,
        RepeatScope::Full,
    )
    .expect("compatible measured series")
}
