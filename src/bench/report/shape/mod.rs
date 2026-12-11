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
mod assembly;
mod comparability;
mod completeness;
mod meta;
mod repetition;

pub use arms::{measured_at_or_below_floor, ArmReport, CapabilityBracket, CapabilityBracketMetric};
pub use assembly::{AssemblyRefusal, AssemblyRefusalReason};
pub use comparability::{Comparability, ProtocolBlockReason};
pub use completeness::{
    task_completeness, top_k_violation, ContractEvidence, IngestObservations, TaskCompleteness,
};
pub use meta::{BenchmarkMeta, ContextBudget, DatasetBundle, QuestionCounts};
pub use repetition::{
    BenchmarkSeries, RepeatedReportError, RepetitionBlockReason, RepetitionEvidence, RunBlocker,
};

use comparability::{is_cross_comparable, ComparabilityInputs, IngestSettlement};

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
    /// Bundle raw pieces into a report. No I/O.
    ///
    /// Finalized metadata is refused intact and recoverable from the error.
    /// Other supplied pieces are consumed; a refused constructor never returns a report.
    pub fn build(
        meta: BenchmarkMeta,
        metrics: EvalMetrics,
        competitors: Vec<CompetitorRow>,
        per_question: Vec<QuestionResult>,
        arms: Vec<ArmReport>,
    ) -> Result<Self, AssemblyRefusal<BenchmarkMeta>> {
        let finalized_input = meta.task_completeness.repetition_evidence().is_some();
        let meta = assembly::raw(meta, |_| false, finalized_input)?;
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
        Ok(Self {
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
        })
    }

    /// Record observed write-stage timing without inventing missing stages.
    pub fn with_write_stage_latency(
        mut self,
        stages: Vec<StageLatencyStats>,
    ) -> Result<Self, AssemblyRefusal<Self>> {
        self = assembly::raw(
            self,
            |report| {
                report.stability.is_some()
                    || report
                        .meta
                        .task_completeness
                        .repetition_evidence()
                        .is_some()
            },
            false,
        )?;
        self.write_stage_latency = stages;
        Ok(self)
    }

    /// Record the write-path drain observation, preserving absence as absence.
    pub fn with_drain(
        mut self,
        drain: Option<DrainBarrierStats>,
    ) -> Result<Self, AssemblyRefusal<Self>> {
        self = assembly::raw(
            self,
            |report| {
                report.stability.is_some()
                    || report
                        .meta
                        .task_completeness
                        .repetition_evidence()
                        .is_some()
            },
            false,
        )?;
        self.drain = drain;
        self.refresh_comparability();
        Ok(self)
    }

    /// Record extractor health without treating an unobserved extractor as zero.
    pub fn with_extraction(
        mut self,
        extraction: Option<ExtractionHealth>,
    ) -> Result<Self, AssemblyRefusal<Self>> {
        self = assembly::raw(
            self,
            |report| {
                report.stability.is_some()
                    || report
                        .meta
                        .task_completeness
                        .repetition_evidence()
                        .is_some()
            },
            false,
        )?;
        self.extraction = extraction;
        Ok(self)
    }

    /// Retain raw task evidence and refresh the protocol narrative.
    ///
    /// A finalized target or donor is refused before mutation. The error retains
    /// the unchanged report and rejected donor for inspection or recovery.
    pub fn with_task_completeness(
        mut self,
        completeness: TaskCompleteness,
    ) -> Result<Self, AssemblyRefusal<Self>> {
        let (raw, completeness) = assembly::raw_with_task(
            self,
            |report| {
                report.stability.is_some()
                    || report
                        .meta
                        .task_completeness
                        .repetition_evidence()
                        .is_some()
            },
            completeness,
        )?;
        self = raw;
        self.meta = meta::record_task_completeness(self.meta, completeness);
        self.refresh_comparability();
        Ok(self)
    }

    /// Finalize a nonempty, compatible series while retaining the first point estimate.
    ///
    /// Public raw reports can construct a series without claiming missing evidence:
    ///
    /// ```
    /// use brain_eval::bench::config::RepeatScope;
    /// use brain_eval::bench::report::{BenchmarkMeta, BenchmarkReport};
    /// use brain_eval::bench::score::metrics::compute_full_metrics;
    /// fn raw_report() -> BenchmarkReport {
    ///     BenchmarkReport::build(
    ///         BenchmarkMeta::new("example", "Example", "", "heuristic", 0)
    ///             .with_repeat_scope(RepeatScope::Full).expect("raw fixture assembly"),
    ///         compute_full_metrics(&[], &[]),
    ///         Vec::new(), Vec::new(), Vec::new(),
    ///     ).expect("raw fixture assembly")
    /// }
    /// let report = BenchmarkReport::from_repetitions(
    ///     vec![raw_report(), raw_report()], 0.0, RepeatScope::Full,
    /// ).expect("compatible nonempty series");
    /// assert_eq!(report.meta.repetitions, 2);
    /// assert_eq!(report.stability.as_ref().expect("series statistics").repetitions, 2);
    /// assert!(!report.meets_publication_bar());
    /// ```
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
    ///
    /// Finalized evidence cannot be replaced with evidence from a clean series:
    ///
    /// ```
    /// use brain_eval::bench::{
    ///     config::RepeatScope,
    ///     core::{instance::QuestionType, outcome::{AnswerKind, QuestionResult, Verdict}},
    ///     report::{AssemblyRefusalReason, BenchmarkMeta, BenchmarkReport},
    ///     report::shape::{TaskCompleteness, IngestObservations},
    ///     score::metrics::compute_full_metrics,
    /// };
    /// # fn raw(failed_ingest: bool) -> BenchmarkReport {
    /// # let question = QuestionResult {
    /// #     question_id: "q1".into(), question_type: QuestionType::SingleHop,
    /// #     dataset_category: None, question: "fact?".into(), ground_truth: "gold fact".into(),
    /// #     system_answer: "gold fact".into(), answer_kind: AnswerKind::Single,
    /// #     verdict: Verdict::Correct, score: 1.0, write_latency_ms: 0, read_latency_ms: 0,
    /// #     tokens_write: 0, tokens_read: 0, synth_tokens: None, memories_retrieved: 1,
    /// #     retrieved_memory_contents: vec!["gold fact".into()], judge_reasoning: String::new(),
    /// #     context_supported: Some(true), context_support_reasoning: String::new(),
    /// #     ingestion_failed: false, retrieval_failed: false, write_attempted: 0,
    /// #     write_stored: 0, write_deduplicated: 0,
    /// # };
    /// # let results = vec![question];
    /// # let mut meta = BenchmarkMeta::new("fixture", "Fixture", "", "llm:fixture", 1);
    /// # meta.build_profile = "release".into();
    /// # let meta = meta.with_repeat_scope(RepeatScope::Full).expect("raw protocol")
    /// # .with_server_version(Some("fixture-build".into())).expect("known fixture handshake")
    /// # .with_task_completeness(TaskCompleteness::from_observations(
    /// #     &["q1".into()], &results,
    /// #     IngestObservations::new(usize::from(failed_ingest), failed_ingest.then(|| "middle failed".into())),
    /// # )).expect("raw task observations");
    /// # BenchmarkReport::build(meta, compute_full_metrics(&results, &[]), Vec::new(), results, Vec::new())
    /// #     .expect("raw report")
    /// #     .with_drain(Some(brain_eval::client::drain::DrainBarrierStats {
    /// #         flushed: true, ..Default::default()
    /// #     })).expect("fixture drain")
    /// # }
    /// let clean = BenchmarkReport::from_repetitions(
    ///     vec![raw(false), raw(false), raw(false)], 0.0, RepeatScope::Full,
    /// ).expect("compatible clean series");
    /// assert!(clean.meets_publication_bar());
    /// let blocked = BenchmarkReport::from_repetitions(
    ///     vec![raw(false), raw(true), raw(false)], 0.0, RepeatScope::Full,
    /// ).expect("compatible series retains its failure");
    /// let before = serde_json::to_value(&blocked).unwrap();
    /// let first_answers = blocked.per_question.as_ptr();
    /// let refusal = blocked.with_task_completeness(clean.meta.task_completeness)
    ///     .expect_err("a finalized report is immutable");
    /// assert_eq!(refusal.reason(), AssemblyRefusalReason::FinalizedTarget);
    /// let original = refusal.into_original();
    /// assert_eq!(serde_json::to_value(&original).unwrap(), before);
    /// assert_eq!(original.per_question.as_ptr(), first_answers);
    /// assert_eq!(original.meta.repetitions, 3);
    /// assert!(!original.meta.task_completeness.meets_publication_bar);
    /// assert!(!original.meets_publication_bar());
    /// assert!(original.comparability.verdict.contains("run 2: 1 conversation(s) failed ingest: middle failed"));
    /// ```
    ///
    /// Evidence attachment is not a public task operation:
    ///
    /// ```compile_fail,E0599
    /// use brain_eval::bench::report::shape::{TaskCompleteness, RepetitionEvidence};
    /// fn attach(task: TaskCompleteness, evidence: RepetitionEvidence) {
    ///     let _ = task.with_repetition_evidence(evidence);
    /// }
    /// ```
    ///
    /// Metadata cannot publicly attach a different series proof:
    ///
    /// ```compile_fail,E0599
    /// use brain_eval::bench::report::shape::{BenchmarkMeta, RepetitionEvidence};
    /// fn attach(meta: BenchmarkMeta, evidence: RepetitionEvidence) {
    ///     let _ = meta.with_repetition_evidence(evidence);
    /// }
    /// ```
    ///
    /// Verdict refresh is owned by finalization, not an external replacement operation:
    ///
    /// ```compile_fail,E0599
    /// use brain_eval::bench::report::shape::{BenchmarkMeta, Comparability};
    /// fn replace(comparison: Comparability, clean: &BenchmarkMeta) {
    ///     let _ = comparison.with_finalized_meta(clean);
    /// }
    /// ```
    pub fn from_repetitions(
        reports: Vec<Self>,
        tolerance: f64,
        scope: crate::bench::config::RepeatScope,
    ) -> Result<Self, RepeatedReportError> {
        let mut series = BenchmarkSeries::default();
        for report in reports {
            series.push(report);
        }
        series.finish(tolerance, scope)
    }

    fn finalize_repetitions(
        mut self,
        evidence: RepetitionEvidence,
        stability: StabilityReport,
    ) -> Self {
        self.meta = meta::finalize_repetitions(self.meta, evidence);
        self.comparability.repetitions = self.meta.repetitions;
        self.refresh_comparability();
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
    #[must_use]
    pub fn is_cross_comparable(&self) -> bool {
        is_cross_comparable(
            ComparabilityInputs::from_meta(&self.meta),
            self.ingest_settlement(),
        )
    }

    fn ingest_settlement(&self) -> IngestSettlement {
        IngestSettlement::observe(&self.meta, self.drain.as_ref())
    }

    fn refresh_comparability(&mut self) {
        self.comparability.verdict =
            comparability::verdict_for(&self.meta, self.ingest_settlement());
    }

    /// Whether this run may be published and set beside another.
    ///
    /// Raw-run [`TaskCompleteness::meets_publication_bar`] records task and
    /// ingest completion. A finalized repeated report records every contributing
    /// run's evidence there; missing series evidence cannot prove publication.
    /// Runs that ingest require observed write-path settlement.
    #[must_use]
    pub fn meets_publication_bar(&self) -> bool {
        self.meta.task_completeness.meets_publication_bar
            && self.ingest_settlement_blocker().is_none()
            && (self.stability.is_none()
                || self
                    .meta
                    .task_completeness
                    .repetition_evidence()
                    .is_some_and(RepetitionEvidence::permits_publication))
    }

    /// The settlement reason that prevents publication or comparison.
    #[must_use]
    pub fn ingest_settlement_blocker(&self) -> Option<RepetitionBlockReason> {
        self.ingest_settlement().blocker()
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
    use super::{repetition, BenchmarkMeta, BenchmarkReport};
    use crate::bench::config::RepeatScope;
    use crate::bench::score::metrics::compute_full_metrics;
    use crate::bench::score::stats::StabilityReport;

    #[test]
    fn repetition_finalize_uses_actual_summary_count() {
        let meta = BenchmarkMeta::new("test", "Test", "", "heuristic", 0)
            .with_repeat_and_top_k(1, 25)
            .expect("raw fixture assembly");
        let report = BenchmarkReport::build(
            meta,
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly");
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
            .expect("raw fixture assembly")
            .with_drain(Some(repetition::settled_drain_fixture()))
            .expect("raw fixture drain")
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
        task_completeness, BenchmarkMeta, BenchmarkReport, IngestObservations, TaskCompleteness,
    };
    use crate::bench::score::metrics::compute_full_metrics;

    fn base(meta: BenchmarkMeta) -> BenchmarkReport {
        BenchmarkReport::build(
            meta,
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly")
    }

    #[test]
    fn reused_corpus_run_publishes_without_drain() {
        let meta = BenchmarkMeta::new("test", "Test", "", "heuristic", 0)
            .with_corpus_caveats(Vec::new())
            .expect("raw fixture replay");
        let report = base(meta)
            .with_task_completeness(task_completeness(&[], &[]))
            .expect("raw fixture assembly");
        assert!(report.drain.is_none());
        assert!(report.meets_publication_bar());
    }

    #[test]
    fn finalized_publication_refuses_ingest_failures() {
        let fixture = || {
            base(BenchmarkMeta::new("test", "Test", "", "heuristic", 0))
                .with_drain(Some(super::repetition::settled_drain_fixture()))
                .expect("raw fixture drain")
        };
        let clean = fixture()
            .with_task_completeness(task_completeness(&[], &[]))
            .expect("raw fixture assembly");
        assert!(clean.meets_publication_bar());
        let ingest = TaskCompleteness::from_observations(
            &[],
            &[],
            IngestObservations::new(1, Some("original ingest cause".to_owned())),
        );
        let report = fixture()
            .with_task_completeness(ingest)
            .expect("raw fixture assembly");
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
        clean()
            .with_task_completeness(TaskCompleteness::from_observations(
                &[],
                &[],
                IngestObservations::new(1, Some("fixture ingest refused".to_owned())),
            ))
            .expect("raw fixture assembly")
    }

    fn ack_run() -> BenchmarkReport {
        let raw = clean();
        BenchmarkReport::build(
            raw.meta
                .with_ingest_wait(crate::bench::config::IngestWaitMode::Ack)
                .expect("raw fixture wait")
                .with_repetition_count(2)
                .expect("raw fixture count"),
            raw.metrics,
            raw.competitors,
            raw.per_question,
            raw.arms,
        )
        .expect("raw fixture assembly")
    }

    #[test]
    fn ack_ingest_with_settled_drain_is_comparable() {
        let settled = || {
            let raw = ack_run();
            assert!(!raw.is_cross_comparable());
            assert!(raw
                .comparability
                .verdict
                .contains(DrainVerdict::Unobserved.as_str()));
            let raw = raw
                .with_drain(Some(repetition::settled_drain_fixture()))
                .expect("raw fixture drain");
            assert!(raw.is_cross_comparable());
            assert!(raw.comparability.verdict.starts_with("cross-comparable"));
            raw
        };

        let report = finalized(vec![settled(), settled()]);
        assert!(report.is_cross_comparable());
        assert!(report.comparability.verdict.starts_with("cross-comparable"));
        assert!(report.meets_publication_bar());
    }

    #[test]
    fn unsettled_or_unobserved_drain_is_not_comparable() {
        for (drain, verdict) in [
            (None, DrainVerdict::Unobserved),
            (
                Some(DrainBarrierStats {
                    verdict: Some(DrainVerdict::Unobserved),
                    ..DrainBarrierStats::default()
                }),
                DrainVerdict::Unobserved,
            ),
            (
                Some(DrainBarrierStats {
                    verdict: Some(DrainVerdict::QueuesNotEmpty),
                    ..DrainBarrierStats::default()
                }),
                DrainVerdict::QueuesNotEmpty,
            ),
        ] {
            let settled = ack_run()
                .with_drain(Some(repetition::settled_drain_fixture()))
                .expect("raw fixture drain");
            let blocked = settled
                .clone()
                .with_drain(drain)
                .expect("raw fixture drain");
            assert!(!blocked.is_cross_comparable());
            assert!(blocked.comparability.verdict.contains(verdict.as_str()));

            let report = finalized(vec![settled, blocked]);
            assert!(!report.is_cross_comparable());
            assert!(!report.meets_publication_bar());
            assert!(report
                .comparability
                .verdict
                .contains("run 2: write path not settled"));
            assert!(report.comparability.verdict.contains(verdict.as_str()));
        }
    }

    #[test]
    fn read_only_run_is_not_charged_for_ingest() {
        let replay = || {
            let raw = ack_run();
            BenchmarkReport::build(
                raw.meta
                    .with_repeat_scope(RepeatScope::Read)
                    .expect("raw fixture scope")
                    .with_corpus_caveats(Vec::new())
                    .expect("raw fixture replay"),
                raw.metrics,
                raw.competitors,
                raw.per_question,
                raw.arms,
            )
            .expect("raw fixture assembly")
            .with_drain(None)
            .expect("raw fixture drain")
        };

        let report =
            BenchmarkReport::from_repetitions(vec![replay(), replay()], 0.0, RepeatScope::Read)
                .expect("compatible replay");
        assert!(!report.is_cross_comparable());
        assert!(report.comparability.verdict.contains("read-scope"));
        assert!(!report.comparability.verdict.contains("write path"));
        assert!(report
            .meta
            .task_completeness
            .repetition_evidence()
            .unwrap()
            .blockers()
            .iter()
            .all(|blocker| !matches!(
                blocker.reason(),
                RepetitionBlockReason::UnsettledDrain { .. }
            )));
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
    fn all_unsettled_drain_reasons_refuse() {
        for verdict in [
            Some(DrainVerdict::QueuesNotEmpty),
            Some(DrainVerdict::NeverScraped),
            None,
        ] {
            let failed = clean()
                .with_drain(Some(DrainBarrierStats {
                    flushed: false,
                    verdict,
                    ..DrainBarrierStats::default()
                }))
                .expect("raw fixture assembly");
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
    fn later_protocol_observation_missing_signal_and_unknown_tasks_fail_closed() {
        let raw = clean();
        let fallback = BenchmarkReport::build(
            raw.meta.with_judge_fallback_fixture(1),
            raw.metrics,
            raw.competitors,
            raw.per_question,
            raw.arms,
        )
        .expect("raw fixture assembly");
        let fallback = fallback.with_drain(raw.drain).expect("raw fixture drain");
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
            clean()
                .with_task_completeness(TaskCompleteness::default())
                .expect("raw fixture assembly"),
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

#[cfg(test)]
mod finalized_evidence_tests {
    use super::*;
    use crate::bench::config::RepeatScope;

    fn blocked() -> BenchmarkReport {
        repetition::blocked_test_report()
    }

    #[test]
    fn public_clean_donor_cannot_erase_middle_failure_and_original_is_identical() {
        let clean = BenchmarkReport::from_repetitions(
            (0..3)
                .map(|_| BenchmarkReport::measured_repetition_fixture())
                .collect(),
            0.0,
            RepeatScope::Full,
        )
        .unwrap();
        assert!(clean.meets_publication_bar());
        let blocked = blocked();
        let before = serde_json::to_value(&blocked).unwrap();
        let first_answers = blocked.per_question.as_ptr();
        let refusal = blocked
            .with_task_completeness(clean.meta.task_completeness)
            .expect_err("finalized target");
        assert_eq!(refusal.reason(), AssemblyRefusalReason::FinalizedTarget);
        assert!(
            !format!("{refusal:?} {refusal}").contains("middle failed"),
            "errors must not dump original DTOs"
        );
        assert!(refusal.rejected_task().unwrap().meets_publication_bar);
        let original = refusal.into_original();
        assert_eq!(serde_json::to_value(&original).unwrap(), before);
        assert_eq!(original.per_question.as_ptr(), first_answers);
        assert_eq!(original.meta.repetitions, 3);
        assert!(!original.meta.task_completeness.meets_publication_bar);
        assert!(!original.meets_publication_bar());
        assert!(original
            .comparability
            .verdict
            .contains("run 2: 1 conversation(s) failed ingest: middle failed"));
    }

    #[test]
    fn all_raw_report_updates_reject_finalized_target_without_changes() {
        type Update =
            fn(BenchmarkReport) -> Result<BenchmarkReport, AssemblyRefusal<BenchmarkReport>>;
        let updates: &[Update] = &[
            |report| report.with_task_completeness(TaskCompleteness::default()),
            |report| report.with_drain(None),
            |report| report.with_extraction(None),
            |report| report.with_write_stage_latency(Vec::new()),
        ];
        for update in updates {
            let original = blocked();
            let before = serde_json::to_value(&original).unwrap();
            let refusal = update(original).expect_err("finalized target");
            assert_eq!(refusal.reason(), AssemblyRefusalReason::FinalizedTarget);
            assert_eq!(serde_json::to_value(refusal.original()).unwrap(), before);
        }
    }

    #[test]
    fn raw_report_cannot_accept_finalized_donor_and_both_inputs_survive() {
        let raw = BenchmarkReport::measured_repetition_fixture();
        let before = serde_json::to_value(&raw).unwrap();
        let refusal = raw
            .with_task_completeness(blocked().meta.task_completeness)
            .expect_err("finalized donor");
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
    }

    #[test]
    fn raw_constructor_returns_finalized_metadata_not_an_invalid_report() {
        let metadata = blocked().meta;
        let before = serde_json::to_value(&metadata).unwrap();
        let raw = BenchmarkReport::measured_repetition_fixture();
        let refusal = BenchmarkReport::build(
            metadata,
            raw.metrics,
            raw.competitors,
            raw.per_question,
            raw.arms,
        )
        .expect_err("finalized metadata");
        assert_eq!(refusal.reason(), AssemblyRefusalReason::FinalizedInput);
        let original_metadata: BenchmarkMeta = refusal.into_original();
        assert_eq!(serde_json::to_value(&original_metadata).unwrap(), before);
        assert!(original_metadata
            .task_completeness
            .repetition_evidence()
            .unwrap()
            .refusal()
            .unwrap()
            .contains("middle failed"));
    }
}
