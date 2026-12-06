//! Validated observations that determine whether a repeated measurement can be published.

use std::collections::TryReserveError;
use std::iter::once;

use serde::{Deserialize, Serialize};

use crate::bench::config::{EvalArm, RepeatScope};
use crate::bench::report::run_report::DrainBarrierStats;
use crate::bench::report::stability::build_stability_from_metrics;
use crate::bench::score::metrics::{EvalMetrics, SignalMetric};
use crate::bench::score::stats::StabilityReport;
use crate::client::drain::DrainVerdict;

use super::comparability::{protocol_blockers, repeated_protocol_inputs, ProtocolBlockReason};
use super::{BenchmarkMeta, BenchmarkReport};

/// Accumulates one full report and the observations needed for repeatability.
#[derive(Default)]
pub struct BenchmarkSeries {
    first: Option<BenchmarkReport>,
    later: Vec<RepetitionSample>,
}

impl BenchmarkSeries {
    /// Reserve room for this many additional runs.
    pub fn try_reserve(&mut self, additional: usize) -> Result<(), TryReserveError> {
        self.later
            .try_reserve(additional.saturating_sub(usize::from(self.is_empty())))
    }

    /// Number of runs supplied so far.
    pub fn len(&self) -> usize {
        usize::from(!self.is_empty()) + self.later.len()
    }

    /// Whether a first report has been supplied.
    pub fn is_empty(&self) -> bool {
        self.first.is_none()
    }

    /// Retain the first report for publication and reduce later reports to
    /// their stability metrics and validation evidence before returning.
    pub fn push(&mut self, report: BenchmarkReport) {
        if self.is_empty() {
            self.first = Some(report);
        } else {
            let flags = RepetitionFlags::from_report(&report);
            self.later.push(RepetitionSample {
                meta: report.meta,
                metrics: report.metrics,
                drain: report.drain,
                flags,
            });
        }
    }

    /// Validate the runs and publish their stability alongside the first report.
    pub fn finish(
        self,
        tolerance: f64,
        scope: RepeatScope,
    ) -> Result<BenchmarkReport, RepeatedReportError> {
        let repetitions = self.len();
        let first = self.first.ok_or(RepeatedReportError::Empty)?;
        let first_run = RunObservation::from_report(&first);
        let later = self.later.iter().map(RepetitionSample::observation);
        validate_observations(first_run, later.clone(), tolerance, scope)?;
        let stability = build_stability_from_metrics(
            &first,
            later.clone().map(|run| run.metrics),
            tolerance,
            scope,
        );
        let evidence = RepetitionEvidence::observe(
            once(first_run).chain(later),
            repetitions,
            &stability,
            scope,
        );
        Ok(first.finalize_repetitions(evidence, stability))
    }
}

struct RepetitionSample {
    meta: BenchmarkMeta,
    metrics: EvalMetrics,
    drain: Option<DrainBarrierStats>,
    flags: RepetitionFlags,
}

impl RepetitionSample {
    fn observation(&self) -> RunObservation<'_> {
        RunObservation {
            meta: &self.meta,
            metrics: &self.metrics,
            drain: self.drain.as_ref(),
            flags: self.flags,
        }
    }
}

#[derive(Clone, Copy)]
struct RunObservation<'a> {
    meta: &'a BenchmarkMeta,
    metrics: &'a EvalMetrics,
    drain: Option<&'a DrainBarrierStats>,
    flags: RepetitionFlags,
}

impl<'a> RunObservation<'a> {
    fn from_report(report: &'a BenchmarkReport) -> Self {
        Self {
            meta: &report.meta,
            metrics: &report.metrics,
            drain: report.drain.as_ref(),
            flags: RepetitionFlags::from_report(report),
        }
    }
}

#[derive(Clone, Copy)]
struct RepetitionFlags {
    already_repeated: bool,
    headline_arm: Option<EvalArm>,
    population: PopulationEvidence,
}

impl RepetitionFlags {
    fn from_report(report: &BenchmarkReport) -> Self {
        Self {
            already_repeated: report.stability.is_some()
                || report
                    .meta
                    .task_completeness
                    .repetition_evidence()
                    .is_some(),
            headline_arm: report.headline_arm(),
            population: PopulationEvidence::from_report(report),
        }
    }
}

#[derive(Clone, Copy)]
enum PopulationEvidence {
    Unobserved,
    Matched,
    CompleteMismatch,
    IncompleteMismatch,
}

impl PopulationEvidence {
    fn from_report(report: &BenchmarkReport) -> Self {
        let task = &report.meta.task_completeness;
        let count = report.meta.instance_count;
        let Some(selected) = task.selected_question_population_id(count) else {
            return Self::Unobserved;
        };
        let actual = super::completeness::question_population(
            report
                .per_question
                .iter()
                .map(|row| row.question_id.as_str()),
        );
        if actual.as_ref().map(|identity| identity.digest()) == Some(selected) {
            Self::Matched
        } else if task.meets_publication_bar && report.per_question.len() == count {
            Self::CompleteMismatch
        } else {
            Self::IncompleteMismatch
        }
    }
}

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
    /// The declared selected-question identity was unavailable or invalid.
    UnobservedQuestionSelection,
    /// Available result rows do not establish the declared selected population.
    IncompleteQuestionPopulation,
    /// No contributing handshake supplied this run's server build identity.
    UnobservedBuild,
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
            Self::UnobservedQuestionSelection => f.write_str("selected question population was not observed"),
            Self::IncompleteQuestionPopulation => f.write_str("result question population is incomplete or inconsistent"),
            Self::UnobservedBuild => f.write_str("server build was not observed"),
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
    fn observe<'a>(
        runs: impl Iterator<Item = RunObservation<'a>>,
        repetitions: usize,
        summary: &StabilityReport,
        scope: RepeatScope,
    ) -> Self {
        let mut blockers = Vec::new();
        for (index, report) in runs.enumerate() {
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
            if match super::DerivationObservations::new(
                task.incomplete_derivation_failed,
                task.incomplete_derivation_timed_out,
                task.incomplete_derivation_unobserved,
            ) {
                Ok(observations) => observations.incomplete_count() != task.incomplete_derivation,
                Err(_) => true,
            } {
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
            if let Some(drain) = report.drain {
                if !drain.flushed {
                    push(RepetitionBlockReason::UnsettledDrain {
                        verdict: drain.verdict,
                    });
                }
            }
            for reason in
                protocol_blockers(repeated_protocol_inputs(report.meta, repetitions, scope))
            {
                push(RepetitionBlockReason::Protocol { reason });
            }
            match report.flags.population {
                PopulationEvidence::Unobserved => {
                    push(RepetitionBlockReason::UnobservedQuestionSelection);
                }
                PopulationEvidence::IncompleteMismatch => {
                    push(RepetitionBlockReason::IncompleteQuestionPopulation);
                }
                PopulationEvidence::Matched | PopulationEvidence::CompleteMismatch => {}
            }
            if report.meta.observed_server_version().is_none() {
                push(RepetitionBlockReason::UnobservedBuild);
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

fn measured_signal(report: RunObservation<'_>) -> Option<f64> {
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
fn validate_observations<'a>(
    first: RunObservation<'a>,
    rest: impl Iterator<Item = RunObservation<'a>> + Clone,
    tolerance: f64,
    scope: RepeatScope,
) -> Result<(), RepeatedReportError> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(RepeatedReportError::InvalidTolerance);
    }
    let runs = once(first).chain(rest);
    let known_server = runs
        .clone()
        .find_map(|report| report.meta.observed_server_version());
    let selected_population = runs.clone().find_map(|report| {
        report
            .meta
            .task_completeness
            .selected_question_population_id(report.meta.instance_count)
    });
    for (index, report) in runs.enumerate() {
        if report.flags.already_repeated {
            return Err(RepeatedReportError::AlreadyRepeated {
                run_index: index + 1,
            });
        }
        if let (Some(reference), Some(observed)) =
            (known_server, report.meta.observed_server_version())
        {
            if reference != observed {
                return Err(RepeatedReportError::IncompatibleRun {
                    run_index: index + 1,
                    field: "build provenance",
                });
            }
        }
        if let Some(selected) = report
            .meta
            .task_completeness
            .selected_question_population_id(report.meta.instance_count)
        {
            if selected_population.is_some_and(|reference| selected != reference) {
                return Err(RepeatedReportError::IncompatibleRun {
                    run_index: index + 1,
                    field: "selected question population",
                });
            }
            if matches!(
                report.flags.population,
                PopulationEvidence::CompleteMismatch
            ) {
                return Err(RepeatedReportError::IncompatibleRun {
                    run_index: index + 1,
                    field: "actual question population",
                });
            }
        }
        if report.flags.headline_arm != first.flags.headline_arm {
            return Err(RepeatedReportError::IncompatibleRun {
                run_index: index + 1,
                field: "headline arm",
            });
        }
        let mismatch = if report.meta.repeat_scope != scope {
            Some("repeat scope")
        } else {
            identity_mismatch(first.meta, report.meta)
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

#[cfg(test)]
fn validate(
    first: &BenchmarkReport,
    rest: &[BenchmarkReport],
    tolerance: f64,
    scope: RepeatScope,
) -> Result<(), RepeatedReportError> {
    validate_observations(
        RunObservation::from_report(first),
        rest.iter().map(RunObservation::from_report),
        tolerance,
        scope,
    )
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
    test_report_with_judge_temperature(context_supported, None)
}

#[cfg(test)]
fn test_report_with_judge_temperature(
    context_supported: Option<bool>,
    judge_temperature: Option<f64>,
) -> BenchmarkReport {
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
    fn accumulated_series_keeps_first_rows_and_later_metrics_in_order() {
        let first = test_report();
        let mut later = test_report();
        later.per_question[0].question = "later report".to_owned();
        later.per_question[0].score = 0.5;
        later.metrics =
            crate::bench::score::metrics::compute_full_metrics(&later.per_question, &[]);
        let expected =
            build_stability_report(&first, std::slice::from_ref(&later), 1.0, RepeatScope::Full);

        let mut series = BenchmarkSeries::default();
        series.try_reserve(2).unwrap();
        series.push(first);
        series.push(later);
        assert_eq!(series.len(), 2);
        let report = series.finish(1.0, RepeatScope::Full).unwrap();
        assert_eq!(report.per_question[0].question, "fact?");
        let stability = report.stability.unwrap();
        assert_eq!(stability.headline["accuracy"].repetitions, [1.0, 0.5]);
        assert_eq!(stability, expected);
    }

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
        assert!(observe(&first, &[second], &summary, RepeatScope::Full).permits_publication());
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
        let evidence = observe(&first, &[second], &summary, RepeatScope::Full);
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
    fn judge_temperature_is_part_of_repetition_identity() {
        let absent = test_report_with_judge_temperature(Some(true), None);
        let zero = test_report_with_judge_temperature(Some(true), Some(0.0));

        for (first, later) in [(&absent, &zero), (&zero, &absent)] {
            assert!(matches!(
                validate(first, std::slice::from_ref(later), 0.0, RepeatScope::Full),
                Err(RepeatedReportError::IncompatibleRun {
                    run_index: 2,
                    field: "judge protocol",
                })
            ));
        }

        for (first, temperature) in [(&absent, None), (&zero, Some(0.0))] {
            let later = test_report_with_judge_temperature(Some(true), temperature);
            assert!(validate(first, &[later], 0.0, RepeatScope::Full).is_ok());
        }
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

#[cfg(test)]
mod observed_build_tests {
    use super::super::{DerivationObservations, IngestObservations, TaskCompleteness};
    use super::*;

    fn raw(build: Option<&str>, failed: bool) -> BenchmarkReport {
        let report = test_report();
        let tasks = TaskCompleteness::from_observations(
            &["q1".to_owned()],
            &report.per_question,
            IngestObservations::new(
                usize::from(failed),
                failed.then(|| "connect to space failed".to_owned()),
            ),
            DerivationObservations::default(),
        );
        let meta = BenchmarkMeta::new("fixture", "Fixture", "", "llm:fixture", 1)
            .repetition_fixture(RepeatScope::Full, 1)
            .with_server_version(build.map(str::to_owned))
            .unwrap()
            .with_task_completeness(tasks)
            .unwrap();
        BenchmarkReport::build(
            meta,
            report.metrics,
            report.competitors,
            report.per_question,
            report.arms,
        )
        .unwrap()
    }

    #[test]
    fn unobserved_handshake_preserves_failure_at_every_input_index() {
        for failed_index in 0..3 {
            let runs = (0..3)
                .map(|i| {
                    if i == failed_index {
                        raw(None, true)
                    } else {
                        raw(Some("known-build"), false)
                    }
                })
                .collect();
            let report = BenchmarkReport::from_repetitions(runs, 0.0, RepeatScope::Full).unwrap();
            assert!(!report.meets_publication_bar());
            assert!(!report.meta.task_completeness.meets_publication_bar);
            assert!(report.comparability.verdict.contains(&format!(
                "run {}: 1 conversation(s) failed ingest: connect to space failed",
                failed_index + 1
            )));
            assert!(report
                .meta
                .task_completeness
                .repetition_evidence()
                .unwrap()
                .blockers()
                .iter()
                .any(|b| b.run_index() == failed_index + 1
                    && matches!(b.reason(), RepetitionBlockReason::UnobservedBuild)));
        }
    }

    #[test]
    fn distinct_known_builds_refuse_both_orders_using_first_known_reference() {
        for (a, b) in [("build-a", "build-b"), ("build-b", "build-a")] {
            assert!(matches!(
                BenchmarkReport::from_repetitions(
                    vec![raw(Some(a), false), raw(Some(b), false)],
                    0.0,
                    RepeatScope::Full
                ),
                Err(RepeatedReportError::IncompatibleRun {
                    run_index: 2,
                    field: "build provenance"
                })
            ));
        }
        assert!(matches!(
            BenchmarkReport::from_repetitions(
                vec![
                    raw(None, true),
                    raw(Some("build-a"), false),
                    raw(Some("build-b"), false)
                ],
                0.0,
                RepeatScope::Full
            ),
            Err(RepeatedReportError::IncompatibleRun {
                run_index: 3,
                field: "build provenance"
            })
        ));
    }

    #[test]
    fn known_clean_control_passes_but_unknown_clean_evidence_cannot_publish() {
        assert!(BenchmarkReport::from_repetitions(
            vec![raw(Some("known"), false), raw(Some("known"), false)],
            0.0,
            RepeatScope::Full
        )
        .unwrap()
        .meets_publication_bar());
        let report = BenchmarkReport::from_repetitions(
            vec![raw(None, false), raw(None, false)],
            0.0,
            RepeatScope::Full,
        )
        .unwrap();
        assert!(!report.meets_publication_bar());
        assert!(report
            .comparability
            .verdict
            .contains("server build was not observed"));
    }
}

#[cfg(test)]
mod selected_population_tests {
    use super::super::{DerivationObservations, IngestObservations, TaskCompleteness};
    use super::*;
    use crate::bench::core::outcome::QuestionResult;
    use crate::bench::score::metrics::compute_full_metrics;

    fn raw(actual: &[&str], selected: &[&str], failed: bool) -> BenchmarkReport {
        let prototype = test_report().per_question.into_iter().next().unwrap();
        let results: Vec<_> = actual
            .iter()
            .map(|id| QuestionResult {
                question_id: (*id).to_owned(),
                ..prototype.clone()
            })
            .collect();
        let expected: Vec<_> = selected.iter().map(|id| (*id).to_owned()).collect();
        let tasks = TaskCompleteness::from_observations(
            &expected,
            &results,
            IngestObservations::new(
                usize::from(failed),
                failed.then(|| "original ingest cause".to_owned()),
            ),
            DerivationObservations::default(),
        );
        let meta = BenchmarkMeta::new("fixture", "Fixture", "", "llm:fixture", selected.len())
            .repetition_fixture(RepeatScope::Full, 1)
            .with_server_version(Some("fixture-build".to_owned()))
            .unwrap()
            .with_task_completeness(tasks)
            .unwrap();
        BenchmarkReport::build(
            meta,
            compute_full_metrics(&results, &[]),
            Vec::new(),
            results,
            Vec::new(),
        )
        .unwrap()
    }

    #[test]
    fn equal_counts_with_distinct_selected_ids_refuse_both_orders() {
        for (a, b) in [("left", "right"), ("right", "left")] {
            assert!(matches!(
                BenchmarkReport::from_repetitions(
                    vec![raw(&[a], &[a], false), raw(&[b], &[b], false)],
                    0.0,
                    RepeatScope::Full
                ),
                Err(RepeatedReportError::IncompatibleRun {
                    run_index: 2,
                    field: "selected question population"
                })
            ));
        }
    }

    #[test]
    fn reordered_matching_population_remains_publishable() {
        let report = BenchmarkReport::from_repetitions(
            vec![
                raw(&["a", "b"], &["a", "b"], false),
                raw(&["b", "a"], &["b", "a"], false),
            ],
            0.0,
            RepeatScope::Full,
        )
        .unwrap();
        assert!(report.meets_publication_bar());
        assert_eq!(report.per_question[0].question_id, "a");
    }

    #[test]
    fn available_actual_rows_must_match_their_declared_clean_identity_both_orders() {
        for bad_first in [false, true] {
            let selected = raw(&["left"], &["left"], false);
            let actual = raw(&["right"], &["right"], false);
            let inconsistent = BenchmarkReport::build(
                selected.meta,
                actual.metrics,
                actual.competitors,
                actual.per_question,
                actual.arms,
            )
            .unwrap();
            let runs = if bad_first {
                vec![inconsistent, raw(&["left"], &["left"], false)]
            } else {
                vec![raw(&["left"], &["left"], false), inconsistent]
            };
            assert!(
                matches!(BenchmarkReport::from_repetitions(runs, 0.0, RepeatScope::Full),
                Err(RepeatedReportError::IncompatibleRun {run_index, field: "actual question population"}) if run_index == if bad_first {1} else {2})
            );
        }
    }

    #[test]
    fn missing_or_duplicate_actual_rows_keep_indexed_failure_instead_of_becoming_new_selection() {
        for actual in [vec!["a"], vec!["a", "a"]] {
            let report = BenchmarkReport::from_repetitions(
                vec![
                    raw(&["a", "b"], &["a", "b"], false),
                    raw(&actual, &["a", "b"], true),
                ],
                0.0,
                RepeatScope::Full,
            )
            .unwrap();
            assert!(!report.meets_publication_bar());
            assert!(report
                .comparability
                .verdict
                .contains("run 2: 1 conversation(s) failed ingest: original ingest cause"));
            assert!(report
                .comparability
                .verdict
                .contains("result question population is incomplete"));
        }
    }

    #[test]
    fn duplicate_selected_ids_are_unknown_and_never_publish() {
        let report = BenchmarkReport::from_repetitions(
            vec![
                raw(&["a", "b"], &["a", "b"], false),
                raw(&["a", "b"], &["a", "a"], false),
            ],
            0.0,
            RepeatScope::Full,
        )
        .unwrap();
        assert!(!report.meets_publication_bar());
        assert!(report
            .comparability
            .verdict
            .contains("run 2: selected question population was not observed"));
    }
}

#[cfg(test)]
mod headline_population_tests {
    use super::super::ArmReport;
    use super::*;
    use crate::bench::config::EvalArm;

    fn raw(arm: Option<EvalArm>) -> BenchmarkReport {
        let report = test_report();
        let arms = arm
            .into_iter()
            .map(|arm| ArmReport {
                arm,
                metrics: report.metrics.clone(),
                brackets: Vec::new(),
            })
            .collect();
        BenchmarkReport::build(
            report.meta,
            report.metrics,
            report.competitors,
            report.per_question,
            arms,
        )
        .unwrap()
    }

    #[test]
    fn incompatible_headline_sources_refuse_in_both_orders() {
        for (a, b) in [
            (Some(EvalArm::Measured), Some(EvalArm::Oracle)),
            (Some(EvalArm::Oracle), Some(EvalArm::Measured)),
            (None, Some(EvalArm::Measured)),
            (Some(EvalArm::Measured), None),
        ] {
            assert!(matches!(
                BenchmarkReport::from_repetitions(vec![raw(a), raw(b)], 0.0, RepeatScope::Full),
                Err(RepeatedReportError::IncompatibleRun {
                    run_index: 2,
                    field: "headline arm"
                })
            ));
        }
    }

    #[test]
    fn matching_direct_measured_and_control_sources_keep_first_points() {
        for arm in [None, Some(EvalArm::Measured), Some(EvalArm::Oracle)] {
            let first = raw(arm);
            let accuracy = first.metrics.accuracy;
            let report =
                BenchmarkReport::from_repetitions(vec![first, raw(arm)], 0.0, RepeatScope::Full)
                    .unwrap();
            assert_eq!(report.headline_arm(), arm);
            assert_eq!(report.metrics.accuracy, accuracy);
            assert!(report.meets_publication_bar());
        }
    }
}
