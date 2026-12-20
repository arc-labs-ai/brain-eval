//! `BenchmarkReport` — the assembled output of a single benchmark run.
//!
//! `EvalRunner::run` returns one of these and hands it to the configured
//! reporters. The shape is deliberately stable and `serde`-able so the
//! JSON sidecar is easy for CI to consume.

use serde::{Deserialize, Serialize};

use crate::bench::core::outcome::QuestionResult;
use crate::bench::report::category::CategoryMetrics;
use crate::bench::report::run_report::{DrainBarrierStats, ExtractionHealth};
use crate::bench::score::metrics::EvalMetrics;
use crate::bench::score::stats::{StabilityReport, StageLatencyStats};

mod arms;
mod assembly;
mod comparability;
mod completeness;
mod construction;
mod meta;
mod repetition;

pub use arms::{measured_at_or_below_floor, ArmReport, CapabilityBracket, CapabilityBracketMetric};
pub use assembly::{AssemblyRefusal, AssemblyRefusalReason};
pub use comparability::{Comparability, ProtocolBlockReason};
pub use completeness::{
    task_completeness, top_k_violation, ContractEvidence, DerivationCountError,
    DerivationObservations, IngestObservations, TaskCompleteness,
};
pub use meta::{BenchmarkMeta, ContextBudget, DatasetBundle, QuestionCounts};
pub use repetition::{
    BenchmarkSeries, RepeatedReportError, RepetitionBlockReason, RepetitionEvidence, RunBlocker,
};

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
    /// Whether every fresh ingest space observed exact-space terminal lifecycle events.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminal_lifecycle_observed: Option<bool>,
    /// The protocol fields needed to judge whether this run is comparable.
    pub comparability: Comparability,
    /// RECALL admission limit during accuracy scoring.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accuracy_read_concurrency: Option<usize>,
    /// Separate serial RECALL measurement over settled, scored spaces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_pass: Option<crate::engine::LatencyPass>,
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
    fn finalize_repetitions(
        mut self,
        evidence: RepetitionEvidence,
        stability: StabilityReport,
    ) -> Self {
        self.meta = meta::finalize_repetitions(self.meta, evidence);
        self.comparability = comparability::finalize_repetitions(self.comparability, &self.meta);
        self.stability = Some(stability);
        self
    }

    /// Attach synthetic statistics for renderer fixtures without asserting raw observations.
    #[cfg(test)]
    #[must_use]
    pub fn with_stability_fixture(self, stability: StabilityReport) -> Self {
        let evidence = repetition::fixture_evidence(stability.repetition_count());
        self.finalize_repetitions(evidence, stability)
    }

    /// One measured raw run for owner and presentation regressions.
    #[cfg(test)]
    pub fn measured_repetition_fixture() -> Self {
        repetition::test_report()
    }

    /// The arm supplying headline metrics, or direct question metrics when absent.
    pub fn headline_arm(&self) -> Option<crate::bench::config::EvalArm> {
        ArmReport::headline(&self.arms).map(|arm| arm.arm)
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
mod finalized_evidence_tests;
#[cfg(test)]
mod publication_finalize_tests;
#[cfg(test)]
mod repeated_series_tests;
#[cfg(test)]
mod repetition_finalize_tests;
