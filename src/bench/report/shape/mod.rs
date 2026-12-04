//! `BenchmarkReport` — the assembled output of a single benchmark run.
//!
//! `EvalRunner::run` returns one of these and hands it to the configured
//! reporters. The shape is deliberately stable and `serde`-able so the
//! JSON sidecar is easy for CI to consume.

use serde::{Deserialize, Serialize};

use crate::bench::core::outcome::QuestionResult;
use crate::bench::report::category::{aggregate_categories, CategoryMetrics};
use crate::bench::report::run_report::{DrainBarrierStats, ExtractionHealth};
use crate::bench::score::metrics::EvalMetrics;
use crate::bench::score::stats::{StabilityReport, StageLatencyStats};

mod arms;
mod comparability;
mod completeness;
mod meta;
mod repetition;

pub use arms::{measured_at_or_below_floor, ArmReport, CapabilityBracket, CapabilityBracketMetric};
pub use comparability::{Comparability, ProtocolBlockReason};
pub use completeness::{
    task_completeness, top_k_violation, ContractEvidence, DerivationObservations,
    IngestObservations, TaskCompleteness,
};
pub use meta::{BenchmarkMeta, ContextBudget, DatasetBundle, QuestionCounts};
pub use repetition::{RepeatedReportError, RepetitionBlockReason, RepetitionEvidence, RunBlocker};

use comparability::{is_cross_comparable, ComparabilityInputs};

/// Full report — metadata + metrics + competitor table + per-question
/// results.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    /// Metadata about the run itself (date, benchmark id, judge type).
    pub meta: BenchmarkMeta,
    /// Aggregated metrics.
    pub metrics: EvalMetrics,
    /// Accuracy and coverage grouped by the dataset's native category.
    /// `None` means the benchmark does not tag questions with categories.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_category: Option<Vec<CategoryMetrics>>,
    /// Questions whose dataset row had no native category tag.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub uncategorized_count: usize,
    /// Optional comparison table of published competitor scores.
    /// Empty when we don't have public numbers for the benchmark.
    pub competitors: Vec<CompetitorRow>,
    /// One row per question — the full per-question detail for the
    /// JSON sidecar.
    pub per_question: Vec<QuestionResult>,
    /// Aggregate results for the retrieval control arms that ran.
    #[serde(default)]
    pub arms: Vec<ArmReport>,
    /// Repeat-and-agree details for every published figure.
    #[serde(default)]
    pub stability: Option<StabilityReport>,
    /// Per-encode server stage timing and terminal health.
    #[serde(default)]
    pub write_stage_latency: Vec<StageLatencyStats>,
    /// The protocol fields needed to judge whether this run is comparable.
    pub comparability: Comparability,
    /// Whether the write path was proven settled before any read ran.
    ///
    /// Promoted here from [`crate::bench::report::run_report::WriteReport`]
    /// because it bounds what every accuracy figure in this struct means: a
    /// read issued while extraction was still draining saw part of the
    /// corpus, so the accuracy is a floor rather than a measurement. A
    /// summary that omits it leaves the one caveat that matters in a sidecar
    /// file nobody opens.
    ///
    /// `None` means no wait was attempted: a run that did no ingest, or one
    /// configured with no metrics address to scrape.
    ///
    /// `Some` does not imply the counters inside were observed — but the type
    /// now says which. The two counters are `Option`, `None` until a scrape
    /// succeeds, and `verdict` names the reason the wait ended, so a
    /// configured-but-unreachable endpoint reads as `NeverScraped` with no
    /// counters rather than as `flushed: false` beside two zeros. Read the
    /// verdict, not the numbers: an absent count and a count of zero were
    /// indistinguishable until that field existed, and prose in the text
    /// report was the only thing separating them.
    ///
    /// `verdict` is itself `Option` for one reason: artifacts written before
    /// it existed deserialise with it absent, and that must read as "not
    /// recorded" rather than fail the parse.
    pub drain: Option<DrainBarrierStats>,
    /// What the extractor tiers did with the ingested corpus.
    ///
    /// Promoted for the same reason as [`Self::drain`]: `dropped` and
    /// `tier_failed` say how much of the corpus never became retrievable
    /// graph, which caps recall independently of the read path. `None` on a
    /// read-only run.
    pub extraction: Option<ExtractionHealth>,
}

impl BenchmarkReport {
    /// Bundle the pieces into a report. No I/O.
    #[must_use]
    pub fn build(
        meta: BenchmarkMeta,
        metrics: EvalMetrics,
        competitors: Vec<CompetitorRow>,
        per_question: Vec<QuestionResult>,
        arms: Vec<ArmReport>,
    ) -> Self {
        let comparability = Comparability::from_meta(&meta);
        let per_category =
            aggregate_categories(&per_question, &meta.question_counts.by_dataset_category);
        let uncategorized_count = if per_category.is_some() {
            per_question
                .iter()
                .filter(|result| result.dataset_category.is_none())
                .count()
        } else {
            0
        };
        Self {
            meta,
            metrics,
            per_category,
            uncategorized_count,
            competitors,
            per_question,
            arms,
            stability: None,
            write_stage_latency: Vec::new(),
            comparability,
            // Both are filled by the runner after `build`, from the values it
            // already collected for the run-report sidecar.
            drain: None,
            extraction: None,
        }
    }

    /// Record observed write-stage timing without inventing missing stages.
    #[must_use]
    pub fn with_write_stage_latency(mut self, stages: Vec<StageLatencyStats>) -> Self {
        self.write_stage_latency = stages;
        self
    }

    /// Record the write-path drain observation, preserving absence as absence.
    #[must_use]
    pub fn with_drain(mut self, drain: Option<DrainBarrierStats>) -> Self {
        self.drain = drain;
        self
    }

    /// Record extractor health without treating an unobserved extractor as zero.
    #[must_use]
    pub fn with_extraction(mut self, extraction: Option<ExtractionHealth>) -> Self {
        self.extraction = extraction;
        self
    }

    /// Retain owner-derived task evidence and refresh the protocol narrative.
    #[must_use]
    pub fn with_task_completeness(mut self, completeness: TaskCompleteness) -> Self {
        self.meta = self.meta.with_task_completeness(completeness);
        self.comparability = self.comparability.with_finalized_meta(&self.meta);
        self
    }

    /// Finalize a nonempty, compatible series while retaining the first point estimate.
    ///
    /// Every contributing run supplies publication evidence. Empty input is a typed refusal.
    ///
    /// ```
    /// use brain_eval::bench::config::RepeatScope;
    /// use brain_eval::bench::report::{BenchmarkReport, RepeatedReportError};
    /// assert!(matches!(
    ///     BenchmarkReport::from_repetitions(Vec::new(), 0.0, RepeatScope::Full),
    ///     Err(RepeatedReportError::Empty)
    /// ));
    /// ```
    pub fn from_repetitions(
        reports: Vec<Self>,
        tolerance: f64,
        scope: crate::bench::config::RepeatScope,
    ) -> Result<Self, RepeatedReportError> {
        let (first, rest) = reports.split_first().ok_or(RepeatedReportError::Empty)?;
        repetition::validate(first, rest, tolerance, scope)?;
        let stability = super::stability::build_stability_report(first, rest, tolerance, scope);
        let evidence = repetition::observe(first, rest, &stability, scope);
        let mut first = reports
            .into_iter()
            .next()
            .ok_or(RepeatedReportError::Empty)?;
        first.meta = first.meta.with_repetition_evidence(evidence);
        first.comparability = first.comparability.with_finalized_meta(&first.meta);
        first.stability = Some(stability);
        Ok(first)
    }

    /// Attach synthetic statistics for renderer fixtures without asserting raw observations.
    #[cfg(test)]
    #[must_use]
    pub fn with_stability_fixture(mut self, stability: StabilityReport) -> Self {
        self.meta = self
            .meta
            .with_repetition_evidence(repetition::fixture_evidence(stability.repetition_count()));
        self.comparability = self.comparability.with_finalized_meta(&self.meta);
        self.stability = Some(stability);
        self
    }

    /// One measured raw run for owner and presentation regressions.
    #[cfg(test)]
    pub fn measured_repetition_fixture() -> Self {
        repetition::test_report()
    }

    /// Whether the report contains a figure that must not be quoted.
    #[must_use]
    pub fn is_unstable(&self) -> bool {
        self.stability
            .as_ref()
            .is_some_and(StabilityReport::is_unstable)
    }

    /// Whether this run's protocol permits its figures being set beside
    /// another run's.
    ///
    /// The decision form of [`Comparability::verdict`], which states the same
    /// conditions as prose for a reader. A renderer deciding whether to warn
    /// reads this; what it prints is the verdict.
    ///
    /// Answered from [`Self::meta`] rather than from [`Self::comparability`]:
    /// two of the conditions — the question cap and the count of answers that
    /// fell back to the heuristic judge — are recorded only on the metadata,
    /// so the comparability block cannot reach the same verdict it carries.
    #[must_use]
    pub fn is_cross_comparable(&self) -> bool {
        is_cross_comparable(ComparabilityInputs::from_meta(&self.meta))
    }

    /// Whether this run may be published and set beside another.
    ///
    /// Raw-run [`TaskCompleteness::meets_publication_bar`] records task and
    /// ingest completion. A finalized repeated report records every contributing
    /// run's evidence there; missing series evidence cannot prove publication.
    /// An unsettled drain also refuses a raw run. A barrier that found the
    /// write-path queues non-empty for its whole cap is evidence about the
    /// reads even though it ran after them — queue depth only falls once
    /// writing stops, so the queues were non-empty while the questions were
    /// being answered, and every accuracy figure is a floor. A floor is not
    /// comparable with a measurement.
    ///
    /// Both July 2026 ingest runs were in that state and cleared the old
    /// bar, while the read-only runs taken off that corpus carry no drain at
    /// all — which is why the unsettled ingest left no trace in the figures
    /// people quoted.
    #[must_use]
    pub fn meets_publication_bar(&self) -> bool {
        self.meta.task_completeness.meets_publication_bar
            && self.drain_settled()
            && (self.stability.is_none()
                || self
                    .meta
                    .task_completeness
                    .repetition_evidence()
                    .is_some_and(RepetitionEvidence::permits_publication))
    }

    /// `false` only when a drain verdict exists and says the write path was
    /// not settled.
    ///
    /// A run that did no ingest carries `None` and is not charged for a write
    /// it never made; what bounds such a run is the corpus manifest's own
    /// caveats ([`BenchmarkMeta::corpus_caveats`]), not this flag.
    #[must_use]
    pub fn drain_settled(&self) -> bool {
        self.drain.as_ref().is_none_or(|drain| drain.flushed)
    }
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

/// One published competitor row. Honest field: cite where the number
/// came from so anyone reading the report can verify (and we can call
/// out misleading methodology on the spot).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompetitorRow {
    /// Competitor system name (e.g. `"mem0"`, `"Zep"`, `"OpenAI Memory"`).
    pub system: String,
    /// Reported accuracy on this benchmark.
    pub accuracy: f64,
    /// Source — paper, blog, repo URL.
    pub source: String,
    /// Free-text note. Use this to flag methodology issues (e.g.
    /// "excluded adversarial questions from the denominator").
    pub note: String,
}

#[cfg(test)]
mod repetition_finalize_tests {
    use super::{BenchmarkMeta, BenchmarkReport};
    use crate::bench::config::RepeatScope;
    use crate::bench::score::metrics::compute_full_metrics;
    use crate::bench::score::stats::StabilityReport;

    #[test]
    fn repetition_finalize_uses_actual_summary_count() {
        let meta =
            BenchmarkMeta::new("test", "Test", "", "heuristic", 0).with_repeat_and_top_k(1, 25);
        let report = BenchmarkReport::build(
            meta,
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let report = report.with_stability_fixture(StabilityReport {
            scope: RepeatScope::Full,
            repetitions: 3,
            ..StabilityReport::default()
        });
        assert_eq!(report.meta.repetitions, 3);
        assert_eq!(report.comparability.repetitions, 3);
        assert_eq!(report.stability.as_ref().unwrap().repetition_count(), 3);
        assert_eq!(report.meta.top_k, 25);
    }
    #[test]
    fn repeated_full_scope_verdict_tracks_observed_count() {
        let base = || {
            BenchmarkReport::build(
                BenchmarkMeta::new("test", "Test", "", "llm:openai:model@v1", 0)
                    .repetition_fixture(RepeatScope::Full, 1),
                compute_full_metrics(&[], &[]),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };
        let initial = base();
        assert!(initial.comparability.verdict.contains("unrepeated"));
        let notes = initial.comparability.compliance_notes.clone();
        let limit = initial.comparability.leaderboard_limit.clone();
        let repeated = initial.with_stability_fixture(StabilityReport {
            scope: RepeatScope::Full,
            repetitions: 3,
            ..StabilityReport::default()
        });
        assert!(repeated.is_cross_comparable());
        assert!(repeated
            .comparability
            .verdict
            .starts_with("cross-comparable"));
        assert!(!repeated.comparability.verdict.contains("unrepeated"));
        assert_eq!(repeated.comparability.repetitions, 3);
        assert_eq!(repeated.comparability.compliance_notes, notes);
        assert_eq!(repeated.comparability.leaderboard_limit, limit);
        let unrepeated = base().with_stability_fixture(StabilityReport {
            scope: RepeatScope::Full,
            repetitions: 1,
            ..StabilityReport::default()
        });
        assert!(!unrepeated.is_cross_comparable());
        assert!(unrepeated.comparability.verdict.contains("unrepeated"));
    }
}

#[cfg(test)]
mod publication_finalize_tests {
    use super::{
        task_completeness, BenchmarkMeta, BenchmarkReport, DerivationObservations,
        IngestObservations, TaskCompleteness,
    };
    use crate::bench::score::metrics::compute_full_metrics;

    fn base() -> BenchmarkReport {
        BenchmarkReport::build(
            BenchmarkMeta::new("test", "Test", "", "heuristic", 0),
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
    }

    #[test]
    fn finalized_publication_refuses_ingest_and_derivation_failures() {
        let clean = base().with_task_completeness(task_completeness(&[], &[]));
        assert!(clean.meets_publication_bar());
        let ingest = TaskCompleteness::from_observations(
            &[],
            &[],
            IngestObservations::new(1, Some("original ingest cause".to_owned())),
            DerivationObservations::default(),
        );
        let report = base().with_task_completeness(ingest);
        assert!(!report.meets_publication_bar());
        assert_eq!(
            report
                .meta
                .task_completeness
                .ingest_failure_cause
                .as_deref(),
            Some("original ingest cause")
        );
        assert!(report.comparability.verdict.contains("failed ingest"));
        let derivation = TaskCompleteness::from_observations(
            &[],
            &[],
            IngestObservations::default(),
            DerivationObservations::new(0, 0, 1),
        );
        let report = base().with_task_completeness(derivation);
        assert!(!report.meets_publication_bar());
        assert_eq!(
            report
                .meta
                .task_completeness
                .incomplete_derivation_unobserved,
            1
        );
        assert!(report
            .comparability
            .verdict
            .contains("lack successful HyPE derivation"));
    }
}

#[cfg(test)]
mod repeated_series_tests {
    use super::*;
    use crate::bench::config::RepeatScope;
    use crate::bench::report::run_report::DrainBarrierStats;
    use crate::client::drain::DrainVerdict;

    fn clean() -> BenchmarkReport {
        BenchmarkReport::measured_repetition_fixture()
    }
    fn finalized(reports: Vec<BenchmarkReport>) -> BenchmarkReport {
        BenchmarkReport::from_repetitions(reports, 0.0, RepeatScope::Full)
            .expect("compatible raw runs")
    }
    fn ingest_failure() -> BenchmarkReport {
        clean().with_task_completeness(TaskCompleteness::from_observations(
            &[],
            &[],
            IngestObservations::new(1, Some("fixture ingest refused".to_owned())),
            DerivationObservations::default(),
        ))
    }

    #[test]
    fn all_clean_series_uses_observed_count_and_first_owned_estimate() {
        let first = clean();
        let first_start = first.meta.run_started_unix_nanos;
        let first_results = first.per_question.as_ptr();
        let first_accuracy = first.metrics.accuracy;
        let report = finalized(vec![first, clean(), clean()]);
        assert!(report.meets_publication_bar());
        assert!(report.meta.task_completeness.meets_publication_bar);
        assert!(report.is_cross_comparable());
        assert_eq!(report.meta.repetitions, 3);
        assert_eq!(report.comparability.repetitions, 3);
        assert_eq!(report.stability.as_ref().unwrap().repetition_count(), 3);
        assert_eq!(report.meta.run_started_unix_nanos, first_start);
        assert_eq!(report.metrics.accuracy, first_accuracy);
        assert_eq!(
            report.per_question.as_ptr(),
            first_results,
            "first answers are moved, not cloned"
        );
        assert!(!report.comparability.verdict.contains("unrepeated"));
    }

    #[test]
    fn ingest_failure_middle_final_and_reversed_always_refuse_with_index_and_cause() {
        for failed_index in 0..3 {
            let inputs = (0..3)
                .map(|i| {
                    if i == failed_index {
                        ingest_failure()
                    } else {
                        clean()
                    }
                })
                .collect();
            let report = finalized(inputs);
            assert!(!report.meets_publication_bar());
            assert!(!report.meta.task_completeness.meets_publication_bar);
            let evidence = report.meta.task_completeness.repetition_evidence().unwrap();
            assert!(evidence.blockers().iter().any(|blocker| blocker.run_index() == failed_index + 1
                && matches!(blocker.reason(), RepetitionBlockReason::FailedIngest {cause: Some(cause), ..} if cause == "fixture ingest refused")));
            let value = serde_json::to_value(&report).unwrap();
            assert_eq!(
                value["meta"]["task_completeness"]["meets_publication_bar"],
                false
            );
            assert!(report
                .comparability
                .verdict
                .contains(&format!("run {}:", failed_index + 1)));
            assert!(report
                .comparability
                .verdict
                .contains("fixture ingest refused"));
            assert_eq!(
                report.meta.task_completeness.ingest_failed_conversations,
                usize::from(failed_index == 0)
            );
            assert!(
                value["meta"]["task_completeness"]["repetition_evidence"]["blockers"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v["run_index"] == failed_index + 1
                        && v["reason"]["cause"] == "fixture ingest refused")
            );
        }
    }

    #[test]
    fn later_derivation_and_all_unsettled_drain_reasons_refuse() {
        for derivation in [
            DerivationObservations::new(1, 0, 0),
            DerivationObservations::new(0, 0, 1),
        ] {
            let failed = clean().with_task_completeness(TaskCompleteness::from_observations(
                &[],
                &[],
                IngestObservations::default(),
                derivation,
            ));
            let report = finalized(vec![clean(), clean(), failed]);
            assert!(!report.meta.task_completeness.meets_publication_bar);
            assert!(report
                .comparability
                .verdict
                .contains("run 3: incomplete HyPE derivation"));
        }
        for verdict in [
            Some(DrainVerdict::QueuesNotEmpty),
            Some(DrainVerdict::NeverScraped),
            None,
        ] {
            let failed = clean().with_drain(Some(DrainBarrierStats {
                flushed: false,
                verdict,
                ..DrainBarrierStats::default()
            }));
            let report = finalized(vec![clean(), failed, clean()]);
            assert!(!report.meets_publication_bar());
            assert!(!report.meta.task_completeness.meets_publication_bar);
            assert!(report
                .comparability
                .verdict
                .contains("run 2: write path not settled"));
            assert!(report
                .comparability
                .verdict
                .contains(verdict.map_or("verdict not recorded", DrainVerdict::as_str)));
        }
    }

    #[test]
    fn pure_live_timeout_is_not_counted_twice_as_incomplete() {
        let timeout = clean().with_task_completeness(TaskCompleteness::from_observations(
            &[],
            &[],
            IngestObservations::default(),
            DerivationObservations::new(0, 1, 0),
        ));
        assert!(finalized(vec![clean(), timeout, clean()]).meets_publication_bar());
    }

    #[test]
    fn later_protocol_observation_missing_signal_and_unknown_tasks_fail_closed() {
        let raw = clean();
        let fallback = BenchmarkReport::build(
            raw.meta.with_judge_fallback_fixture(1),
            raw.metrics,
            raw.competitors,
            raw.per_question,
            raw.arms,
        );
        let protocol = finalized(vec![clean(), fallback]);
        assert!(!protocol.is_cross_comparable());
        assert!(!protocol.meta.task_completeness.meets_publication_bar);
        assert!(protocol
            .comparability
            .verdict
            .contains("run 2: heuristic judge"));
        let missing = finalized(vec![clean(), repetition::test_report_with_signal(None)]);
        assert!(!missing.meets_publication_bar());
        assert!(missing
            .comparability
            .verdict
            .contains("run 2: declared measured signal missing"));
        let unknown = finalized(vec![
            clean(),
            clean().with_task_completeness(TaskCompleteness::default()),
        ]);
        assert!(!unknown.meets_publication_bar());
        assert!(unknown
            .comparability
            .verdict
            .contains("run 2: task completeness not proven"));
    }

    #[test]
    fn empty_mixed_intent_and_nested_series_refuse_without_a_report() {
        assert!(matches!(
            BenchmarkReport::from_repetitions(Vec::new(), 0.0, RepeatScope::Full),
            Err(RepeatedReportError::Empty)
        ));
        assert!(matches!(
            BenchmarkReport::from_repetitions(vec![clean()], 0.0, RepeatScope::Read),
            Err(RepeatedReportError::IncompatibleRun { run_index: 1, .. })
        ));
        assert!(matches!(
            BenchmarkReport::from_repetitions(
                vec![finalized(vec![clean(), clean()])],
                0.0,
                RepeatScope::Full
            ),
            Err(RepeatedReportError::AlreadyRepeated { run_index: 1 })
        ));
        let one = finalized(vec![clean()]);
        assert!(!one.meets_publication_bar());
        assert!(one.comparability.verdict.contains("unrepeated"));
    }
}
