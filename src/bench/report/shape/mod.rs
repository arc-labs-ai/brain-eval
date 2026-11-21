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
pub use completeness::{task_completeness, top_k_violation, ContractEvidence, TaskCompleteness};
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
        let mut comparability = Comparability::from_meta(&meta);
        if meta.task_completeness.ingest_failed_conversations > 0 {
            comparability.verdict = format!(
                "{}; not publishable: {} conversation(s) failed ingest",
                comparability.verdict, meta.task_completeness.ingest_failed_conversations
            );
        }
        if meta.task_completeness.incomplete_derivation > 0 {
            comparability.verdict = format!(
                "{}; not clean: {} fresh memor{} lack successful HyPE derivation",
                comparability.verdict,
                meta.task_completeness.incomplete_derivation,
                if meta.task_completeness.incomplete_derivation == 1 {
                    "y"
                } else {
                    "ies"
                }
            );
        }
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
