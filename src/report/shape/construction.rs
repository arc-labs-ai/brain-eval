//! Constructors and raw-run recorders of the benchmark report.

use crate::bench::core::outcome::QuestionResult;
use crate::bench::score::metrics::EvalMetrics;
use crate::bench::score::stats::StageLatencyStats;
use crate::report::category::aggregate_categories;
use crate::report::run_report::{DrainBarrierStats, ExtractionHealth};

use super::{
    assembly, comparability, meta, ArmReport, AssemblyRefusal, BenchmarkMeta, BenchmarkReport,
    BenchmarkSeries, Comparability, CompetitorRow, RepeatedReportError, TaskCompleteness,
};

impl BenchmarkReport {
    /// Record the concurrency used for accuracy reads and the serial sample.
    pub fn with_recall_measurement(
        mut self,
        concurrency: Option<usize>,
        latency: Option<crate::engine::LatencyPass>,
    ) -> Self {
        self.accuracy_read_concurrency = concurrency;
        self.latency_pass = latency;
        self
    }

    /// Carry the kind of settlement evidence available for fresh writes.
    pub fn with_lifecycle_attestation(mut self, observed: Option<bool>) -> Self {
        self.terminal_lifecycle_observed = observed;
        self
    }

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
            accuracy_read_concurrency: None,
            latency_pass: None,
            terminal_lifecycle_observed: None,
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
        self.comparability = comparability::finalize_repetitions(self.comparability, &self.meta);
        Ok(self)
    }

    /// Finalize a nonempty, compatible series while retaining the first point estimate.
    ///
    /// Public raw reports can construct a series without claiming missing evidence:
    ///
    /// ```
    /// use brain_eval::bench::config::RepeatScope;
    /// use brain_eval::report::{BenchmarkMeta, BenchmarkReport};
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
    /// use brain_eval::report::{BenchmarkReport, RepeatedReportError};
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
    ///     core::outcome::{AnswerKind, QuestionResult, Verdict},
    ///     score::metrics::compute_full_metrics,
    /// };
    /// use brain_eval::report::{AssemblyRefusalReason, BenchmarkMeta, BenchmarkReport};
    /// use brain_eval::report::shape::{TaskCompleteness, IngestObservations, DerivationObservations};
    /// use brain_eval::domain::QuestionType;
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
    /// #     write_stored: 0, write_deduplicated: 0, recall_degraded: None,
    /// #     evidence_ranks: None,
    /// # };
    /// # let results = vec![question];
    /// # let meta = BenchmarkMeta {
    /// #     build_profile: "release".into(),
    /// #     ..BenchmarkMeta::new("fixture", "Fixture", "", "llm:fixture", 1)
    /// # }.with_repeat_scope(RepeatScope::Full).expect("raw protocol")
    /// # .with_server_version(Some("fixture-build".into())).expect("known fixture handshake")
    /// # .with_task_completeness(TaskCompleteness::from_observations(
    /// #     &["q1".into()], &results,
    /// #     IngestObservations::new(usize::from(failed_ingest), failed_ingest.then(|| "middle failed".into())),
    /// #     DerivationObservations::default(),
    /// # )).expect("raw task observations");
    /// # BenchmarkReport::build(meta, compute_full_metrics(&results, &[]), Vec::new(), results, Vec::new())
    /// #     .expect("raw report")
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
    /// use brain_eval::report::shape::{TaskCompleteness, RepetitionEvidence};
    /// fn attach(task: TaskCompleteness, evidence: RepetitionEvidence) {
    ///     let _ = task.with_repetition_evidence(evidence);
    /// }
    /// ```
    ///
    /// Metadata cannot publicly attach a different series proof:
    ///
    /// ```compile_fail,E0599
    /// use brain_eval::report::shape::{BenchmarkMeta, RepetitionEvidence};
    /// fn attach(meta: BenchmarkMeta, evidence: RepetitionEvidence) {
    ///     let _ = meta.with_repetition_evidence(evidence);
    /// }
    /// ```
    ///
    /// Verdict refresh is owned by finalization, not an external replacement operation:
    ///
    /// ```compile_fail,E0599
    /// use brain_eval::report::shape::{BenchmarkMeta, Comparability};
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
}
