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

pub use arms::{measured_at_or_below_floor, ArmReport, CapabilityBracket, CapabilityBracketMetric};
pub use comparability::Comparability;
pub use completeness::{
    task_completeness, top_k_violation, ContractEvidence, DerivationObservations,
    IngestObservations, TaskCompleteness,
};
pub use meta::{BenchmarkMeta, ContextBudget, DatasetBundle, QuestionCounts};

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

    /// Attach a completed summary using its actual observation count everywhere.
    #[must_use]
    pub fn with_repetition_summary(mut self, stability: StabilityReport) -> Self {
        let repetitions = stability.repetition_count();
        self.meta = self.meta.with_repetition_count(repetitions);
        self.comparability = self.comparability.with_finalized_meta(&self.meta);
        self.stability = Some(stability);
        self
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
    /// [`TaskCompleteness::meets_publication_bar`] answers only "did every
    /// task run": it is derived from the question ids, before the runner
    /// assigns [`Self::drain`], so it cannot see the write path. An unsettled
    /// drain is the other half of the bar. A barrier that found the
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
        self.meta.task_completeness.meets_publication_bar && self.drain_settled()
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
        let report = report.with_repetition_summary(StabilityReport {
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
        let repeated = initial.with_repetition_summary(StabilityReport {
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
        let unrepeated = base().with_repetition_summary(StabilityReport {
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
