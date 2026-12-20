//! Validated observations that determine whether a repeated measurement can be published.

use serde::{Deserialize, Serialize};

use crate::bench::config::{EvalArm, RepeatScope};
use crate::bench::report::run_report::DrainBarrierStats;
use crate::bench::score::metrics::EvalMetrics;
use crate::bench::score::stats::StabilityReport;

use super::comparability::{protocol_blockers, repeated_protocol_inputs};
use super::{BenchmarkMeta, BenchmarkReport};

#[cfg(test)]
mod fixtures;
mod reasons;
mod series;
mod validation;

#[cfg(test)]
pub use fixtures::{
    blocked_test_report, fixture_evidence, observe, test_report, test_report_with_signal,
};
pub use reasons::{RepeatedReportError, RepetitionBlockReason};
pub use series::BenchmarkSeries;
use validation::measured_signal;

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
mod headline_population_tests;
#[cfg(test)]
mod observed_build_tests;
#[cfg(test)]
mod selected_population_tests;
#[cfg(test)]
mod tests;
