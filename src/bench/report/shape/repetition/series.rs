//! Accumulation of repeated runs into one finalized report.

use std::collections::TryReserveError;
use std::iter::once;

use crate::bench::config::RepeatScope;
use crate::bench::report::stability::build_stability_from_metrics;

use super::super::BenchmarkReport;
use super::validation::validate_observations;
use super::{
    RepeatedReportError, RepetitionEvidence, RepetitionFlags, RepetitionSample, RunObservation,
};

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
