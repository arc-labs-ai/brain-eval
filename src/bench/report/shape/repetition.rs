//! Validated observations that determine whether a repeated measurement can be published.

use serde::{Deserialize, Serialize};

use crate::bench::config::RepeatScope;
use crate::bench::score::metrics::SignalMetric;
use crate::bench::score::stats::StabilityReport;
use crate::client::drain::DrainVerdict;

use super::comparability::{protocol_blockers, repeated_protocol_inputs, ProtocolBlockReason};
use super::{BenchmarkMeta, BenchmarkReport};

/// Construction refuses an empty or incompatible measurement series.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RepeatedReportError {
    /// No raw run was supplied.
    #[error("repeated report requires at least one run")]
    Empty,
    /// The tolerance cannot describe a finite nonnegative spread.
    #[error("repeated report tolerance must be finite and nonnegative")]
    InvalidTolerance,
    /// A run declares a different corpus or measurement protocol.
    #[error("repetition {run_index} has incompatible {field}")]
    IncompatibleRun {
        /// One-based index in the supplied series.
        run_index: usize,
        /// Declared identity component that differs.
        field: &'static str,
    },
    /// A finalized series cannot count as one raw observation.
    #[error("repetition {run_index} is already a finalized series")]
    AlreadyRepeated {
        /// One-based index of the already finalized report.
        run_index: usize,
    },
}

/// Evidence from one raw run that prevents publication of the series.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RepetitionBlockReason {
    /// At least one task failed during execution.
    FailedTasks {
        /// Number of affected tasks.
        count: usize,
    },
    /// The fixed task set has missing result records.
    MissingTasks {
        /// Number of affected tasks.
        count: usize,
    },
    /// A task has more than one result record.
    DuplicatedTasks {
        /// Number of affected tasks.
        count: usize,
    },
    /// At least one conversation failed ENCODE.
    FailedIngest {
        /// Number of conversations whose ingest failed.
        conversations: usize,
        /// Original ingest failure detail, when recorded.
        cause: Option<String>,
    },
    /// Fresh memories lack successful HyPE derivation.
    IncompleteDerivation {
        /// Memories with an explicitly failed derivation.
        failed: usize,
        /// Memories whose successful derivation was never observed.
        unobserved: usize,
        /// Live timeouts recorded separately from blocking incomplete work.
        timed_out: usize,
    },
    /// Recorded observations do not prove task completeness.
    UnknownCompleteness,
    /// The write path was not observed settled.
    UnsettledDrain {
        /// Recorded drain conclusion; absence remains unrecorded.
        verdict: Option<DrainVerdict>,
    },
    /// A contributing run fails a protocol comparison condition.
    Protocol {
        /// Typed protocol condition that failed.
        reason: ProtocolBlockReason,
    },
    /// The declared signal has no measured population.
    MissingSignal {
        /// Signal metric declared by the benchmark.
        metric: SignalMetric,
    },
    /// The declared signal is not a finite measurement.
    NonfiniteSignal {
        /// Signal metric declared by the benchmark.
        metric: SignalMetric,
    },
}

impl std::fmt::Display for RepetitionBlockReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::FailedTasks { count } => write!(f, "{count} failed task(s)"),
            Self::MissingTasks { count } => write!(f, "{count} missing task(s)"),
            Self::DuplicatedTasks { count } => write!(f, "{count} duplicated task(s)"),
            Self::FailedIngest { conversations, cause } => {
                write!(f, "{conversations} conversation(s) failed ingest")?;
                if let Some(cause) = cause { write!(f, ": {cause}")?; }
                Ok(())
            }
            Self::IncompleteDerivation { failed, unobserved, timed_out } => write!(f,
                "incomplete HyPE derivation: {failed} failed, {unobserved} unobserved ({timed_out} live timeouts recorded separately)"),
            Self::UnknownCompleteness => f.write_str("task completeness not proven"),
            Self::UnsettledDrain { verdict } => write!(f, "write path not settled: {}",
                verdict.map_or("verdict not recorded", DrainVerdict::as_str)),
            Self::Protocol { reason } => f.write_str(reason.description()),
            Self::MissingSignal { .. } => f.write_str("declared measured signal missing"),
            Self::NonfiniteSignal { .. } => f.write_str("declared measured signal nonfinite"),
        }
    }
}

/// The input-relative, one-based run index and its original blocking reason.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunBlocker {
    run_index: usize,
    reason: RepetitionBlockReason,
}

impl RunBlocker {
    /// One-based index of the contributing raw run.
    pub const fn run_index(&self) -> usize {
        self.run_index
    }
    /// The original typed reason this run blocks publication.
    pub const fn reason(&self) -> &RepetitionBlockReason {
        &self.reason
    }
}

/// Whole-series evidence. Point-estimate counters remain on the first report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepetitionEvidence {
    repetitions: usize,
    blockers: Vec<RunBlocker>,
    unstable_summary: bool,
    unknown_summary: bool,
}

impl RepetitionEvidence {
    /// Number of raw runs contributing to this measurement.
    pub const fn repetitions(&self) -> usize {
        self.repetitions
    }
    /// Every indexed run-level refusal, in input order.
    pub fn blockers(&self) -> &[RunBlocker] {
        &self.blockers
    }
    /// True only when all runs and their measured stability permit publication.
    pub fn permits_publication(&self) -> bool {
        self.blockers.is_empty() && !self.unstable_summary && !self.unknown_summary
    }
    /// True only when every contributing run satisfies the comparison protocol.
    pub fn protocol_permits_comparison(&self) -> bool {
        !self
            .blockers
            .iter()
            .any(|b| matches!(b.reason, RepetitionBlockReason::Protocol { .. }))
    }
    /// Domain refusal narrative shared by every report representation.
    pub fn refusal(&self) -> Option<String> {
        if self.permits_publication() {
            return None;
        }
        let mut reasons: Vec<String> = self
            .blockers
            .iter()
            .map(|b| format!("run {}: {}", b.run_index, b.reason))
            .collect();
        if self.unstable_summary {
            reasons.push("series: unstable published figure".to_owned());
        }
        if self.unknown_summary {
            reasons.push("series: measured signal stability not proven".to_owned());
        }
        Some(format!("not publishable: {}", reasons.join("; ")))
    }

    /// Inspect all contributing raw runs using the effective series count.
    fn observe(
        first: &BenchmarkReport,
        rest: &[BenchmarkReport],
        summary: &StabilityReport,
        scope: RepeatScope,
    ) -> Self {
        let repetitions = rest.len() + 1;
        let mut blockers = Vec::new();
        for (index, report) in std::iter::once(first).chain(rest).enumerate() {
            let mut push = |reason| {
                blockers.push(RunBlocker {
                    run_index: index + 1,
                    reason,
                })
            };
            let task = &report.meta.task_completeness;
            if task.failed > 0 {
                push(RepetitionBlockReason::FailedTasks { count: task.failed });
            }
            if task.missing > 0 {
                push(RepetitionBlockReason::MissingTasks {
                    count: task.missing,
                });
            }
            if task.duplicated > 0 {
                push(RepetitionBlockReason::DuplicatedTasks {
                    count: task.duplicated,
                });
            }
            if task.ingest_failed_conversations > 0 {
                push(RepetitionBlockReason::FailedIngest {
                    conversations: task.ingest_failed_conversations,
                    cause: task.ingest_failure_cause.clone(),
                });
            }
            if task.incomplete_derivation > 0
                || task.incomplete_derivation_failed > 0
                || task.incomplete_derivation_unobserved > 0
            {
                push(RepetitionBlockReason::IncompleteDerivation {
                    failed: task.incomplete_derivation_failed,
                    unobserved: task.incomplete_derivation_unobserved,
                    timed_out: task.incomplete_derivation_timed_out,
                });
            }
            if task.incomplete_derivation
                != task
                    .incomplete_derivation_failed
                    .saturating_add(task.incomplete_derivation_unobserved)
            {
                push(RepetitionBlockReason::UnknownCompleteness);
            }
            if !task.meets_publication_bar
                && task.failed == 0
                && task.missing == 0
                && task.duplicated == 0
                && task.ingest_failed_conversations == 0
                && task.incomplete_derivation == 0
            {
                push(RepetitionBlockReason::UnknownCompleteness);
            }
            if let Some(drain) = &report.drain {
                if !drain.flushed {
                    push(RepetitionBlockReason::UnsettledDrain {
                        verdict: drain.verdict,
                    });
                }
            }
            for reason in
                protocol_blockers(repeated_protocol_inputs(&report.meta, repetitions, scope))
            {
                push(RepetitionBlockReason::Protocol { reason });
            }
            match measured_signal(report) {
                None => push(RepetitionBlockReason::MissingSignal {
                    metric: report.meta.signal_metric,
                }),
                Some(value) if !value.is_finite() => push(RepetitionBlockReason::NonfiniteSignal {
                    metric: report.meta.signal_metric,
                }),
                Some(_) => {}
            }
        }
        let unknown_summary = summary.repetition_count() != repetitions
            || summary
                .signal_figure
                .as_ref()
                .and_then(|key| summary.headline.get(key))
                .is_none_or(|metric| metric.missing > 0 || metric.repetitions.len() != repetitions);
        Self {
            repetitions,
            blockers,
            unstable_summary: summary.is_unstable(),
            unknown_summary,
        }
    }
}

/// Collect evidence only after the report owner validates the raw series.
pub fn observe(
    first: &BenchmarkReport,
    rest: &[BenchmarkReport],
    summary: &StabilityReport,
    scope: RepeatScope,
) -> RepetitionEvidence {
    RepetitionEvidence::observe(first, rest, summary, scope)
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

fn measured_signal(report: &BenchmarkReport) -> Option<f64> {
    match report.meta.signal_metric {
        SignalMetric::ContextRecall => report
            .metrics
            .context_recall
            .as_ref()
            .filter(|m| m.n_judged > 0)
            .map(|m| m.supported_rate),
        SignalMetric::SubstringRecall => report
            .metrics
            .retrieval
            .as_ref()
            .filter(|m| m.query_count > 0)
            .map(|m| m.recall_at_1),
        SignalMetric::NdcgAt5 => report
            .metrics
            .retrieval
            .as_ref()
            .filter(|m| m.ndcg_at_5_count > 0)
            .and_then(|m| m.ndcg_at_5),
    }
}

/// Validate declared identity, excluding per-run execution observations.
pub fn validate(
    first: &BenchmarkReport,
    rest: &[BenchmarkReport],
    tolerance: f64,
    scope: RepeatScope,
) -> Result<(), RepeatedReportError> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(RepeatedReportError::InvalidTolerance);
    }
    for (index, report) in std::iter::once(first).chain(rest).enumerate() {
        if report.stability.is_some()
            || report
                .meta
                .task_completeness
                .repetition_evidence()
                .is_some()
        {
            return Err(RepeatedReportError::AlreadyRepeated {
                run_index: index + 1,
            });
        }
        let mismatch = if report.meta.repeat_scope != scope {
            Some("repeat scope")
        } else {
            identity_mismatch(&first.meta, &report.meta)
        };
        if let Some(field) = mismatch {
            return Err(RepeatedReportError::IncompatibleRun {
                run_index: index + 1,
                field,
            });
        }
    }
    Ok(())
}

fn identity_mismatch(a: &BenchmarkMeta, b: &BenchmarkMeta) -> Option<&'static str> {
    if a.benchmark_id != b.benchmark_id || a.signal_metric != b.signal_metric {
        return Some("benchmark/signal identity");
    }
    if a.instance_count != b.instance_count
        || a.full_instance_count != b.full_instance_count
        || a.question_counts.total_instances != b.question_counts.total_instances
        || a.question_counts.by_question_type != b.question_counts.by_question_type
        || a.question_counts.by_dataset_category != b.question_counts.by_dataset_category
    {
        return Some("declared question composition");
    }
    fn bundles(meta: &BenchmarkMeta) -> Vec<(&str, u64, &str)> {
        let mut values: Vec<_> = meta
            .dataset_bundles
            .iter()
            .map(|v| (v.path.as_str(), v.size_bytes, v.sha256.as_str()))
            .collect();
        values.sort_unstable();
        values
    }
    if bundles(a) != bundles(b) {
        return Some("corpus provenance");
    }
    if a.judge_type != b.judge_type
        || a.judge_model != b.judge_model
        || a.judge_prompt_version != b.judge_prompt_version
        || a.judge_prompt_sha256 != b.judge_prompt_sha256
        || a.judge_temperature != b.judge_temperature
        || a.retrieval_only != b.retrieval_only
    {
        return Some("judge protocol");
    }
    if a.build_profile != b.build_profile
        || a.server_version != b.server_version
        || a.brain_eval_version != b.brain_eval_version
        || a.pipeline_code.git_commit != b.pipeline_code.git_commit
        || a.pipeline_code.dirty != b.pipeline_code.dirty
    {
        return Some("build provenance");
    }
    if a.ingest_wait != b.ingest_wait
        || a.top_k != b.top_k
        || a.concurrency != b.concurrency
        || a.max_questions != b.max_questions
        || a.repeat_scope != b.repeat_scope
        || a.context_budget.input_tokens != b.context_budget.input_tokens
        || a.context_budget.trimming_applied != b.context_budget.trimming_applied
    {
        return Some("execution protocol");
    }
    None
}

#[cfg(test)]
pub fn test_report() -> BenchmarkReport {
    test_report_with_signal(Some(true))
}

#[cfg(test)]
pub fn test_report_with_signal(context_supported: Option<bool>) -> BenchmarkReport {
    use super::task_completeness;
    use crate::bench::core::{
        instance::QuestionType,
        outcome::{AnswerKind, QuestionResult, Verdict},
    };
    use crate::bench::score::metrics::compute_full_metrics;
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
    };
    let results = vec![result];
    let meta = BenchmarkMeta::new("fixture", "Fixture", "", "llm:fixture", 1)
        .repetition_fixture(RepeatScope::Full, 1)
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
    use super::{DerivationObservations, IngestObservations, TaskCompleteness};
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

#[cfg(test)]
mod tests {
    use super::super::{DerivationObservations, IngestObservations, TaskCompleteness};
    use super::*;
    use crate::bench::report::build_stability_report;

    #[test]
    fn effective_count_does_not_refuse_raw_unrepeated_subruns() {
        let first = test_report();
        let second = test_report();
        let summary = build_stability_report(
            &first,
            std::slice::from_ref(&second),
            0.0,
            RepeatScope::Full,
        );
        assert!(
            RepetitionEvidence::observe(&first, &[second], &summary, RepeatScope::Full)
                .permits_publication()
        );
    }

    #[test]
    fn later_ingest_cause_survives_without_becoming_identity_mismatch() {
        let first = test_report();
        let second = test_report()
            .with_task_completeness(TaskCompleteness::from_observations(
                &[],
                &[],
                IngestObservations::new(1, Some("fixture ingest refused".to_owned())),
                DerivationObservations::default(),
            ))
            .expect("raw fixture assembly");
        assert!(validate(
            &first,
            std::slice::from_ref(&second),
            0.0,
            RepeatScope::Full
        )
        .is_ok());
        let summary = build_stability_report(
            &first,
            std::slice::from_ref(&second),
            0.0,
            RepeatScope::Full,
        );
        let evidence = RepetitionEvidence::observe(&first, &[second], &summary, RepeatScope::Full);
        assert!(!evidence.permits_publication());
        assert!(evidence.blockers().iter().any(|b| b.run_index() == 2 && matches!(b.reason(),
            RepetitionBlockReason::FailedIngest { cause: Some(cause), .. } if cause == "fixture ingest refused")));
    }

    #[test]
    fn scope_mismatch_and_invalid_tolerance_refuse_before_aggregation() {
        let first = test_report();
        assert!(matches!(
            validate(&first, &[], f64::NAN, RepeatScope::Full),
            Err(RepeatedReportError::InvalidTolerance)
        ));
        assert!(matches!(
            validate(&first, &[], 0.0, RepeatScope::Read),
            Err(RepeatedReportError::IncompatibleRun { run_index: 1, .. })
        ));
    }

    #[test]
    fn declared_identity_mismatch_is_typed() {
        let first = test_report();
        let different = BenchmarkReport::build(
            BenchmarkMeta::new("other", "Other", "", "llm:fixture", 1)
                .repetition_fixture(RepeatScope::Full, 1),
            crate::bench::score::metrics::compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly");
        assert!(matches!(
            validate(&first, &[different], 0.0, RepeatScope::Full),
            Err(RepeatedReportError::IncompatibleRun { run_index: 2, .. })
        ));
    }
}
