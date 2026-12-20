//! A run's passes: one, or a repeated series whose scope decides whether
//! each pass ingests its own corpus or reads one corpus again.

use super::assemble::publish_reports;
use super::guards::guard_repetitions;
use super::{EvalRunner, PreparedDataset, RunAccess};
use crate::bench::config::{IngestWaitMode, RepeatScope};
use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::report::run_report::RunReport;
use crate::bench::report::shape::{BenchmarkReport, BenchmarkSeries};
use crate::client::harness::HarnessError;
use crate::run::{Journal, Phase};

impl EvalRunner {
    /// Run `benchmark` end-to-end. The report is written to
    /// `config.output_dir/<benchmark_id>-<ts>.{json,txt}` and also
    /// returned.
    ///
    /// # Errors
    ///
    /// - [`EvalError::ScoringConfiguration`] for invalid live scoring configuration.
    /// - [`EvalError::Io`] if report publication fails.
    /// - [`EvalError::DatasetsDirNotSet`] when `BRAIN_EVAL_DATASETS_DIR`
    ///   is not set and no absolute home directory exists to default from.
    /// - [`EvalError::DatasetNotFound`] / [`EvalError::ParseError`]
    ///   from the benchmark's `load`.
    /// - [`EvalError::Harness`] for SDK / network errors that prevent
    ///   the run from making progress at all.
    pub async fn run(&self, benchmark: &dyn Benchmark) -> Result<BenchmarkReport, EvalError> {
        self.scoring()?;
        if matches!(&self.access, RunAccess::Direct) {
            guard_repetitions(&self.config)?;
        }
        if self.access.delegated()
            && benchmark.requires_datasets_dir()
            && self.config.datasets_dir_override().is_none()
        {
            return Err(EvalError::Pipeline(
                "delegated run requires a resolved datasets directory".into(),
            ));
        }
        let dataset = PreparedDataset::load(benchmark, &self.config)?;
        self.run_prepared(benchmark, &dataset).await
    }

    /// Run the section resolved during preflight.
    /// Returns [`EvalError::ScoringConfiguration`] before inspecting the section if scoring setup fails.
    /// Report publication failures are returned as [`EvalError::Io`].
    pub async fn run_prepared(
        &self,
        benchmark: &dyn Benchmark,
        dataset: &PreparedDataset,
    ) -> Result<BenchmarkReport, EvalError> {
        let scoring = self.scoring()?;
        if matches!(&self.access, RunAccess::Direct) {
            guard_repetitions(&self.config)?;
        }
        if !dataset.answers(benchmark, &self.config) {
            return Err(EvalError::Pipeline(
                "prepared dataset does not match the requested benchmark and selection".into(),
            ));
        }
        let ingest_wait = self.config.ingest_wait;
        if ingest_wait != IngestWaitMode::Ack && self.config.read_only_spaces.is_none() {
            return Err(EvalError::Harness(HarnessError::UnsupportedIngestWait));
        }
        if self.config.repetitions <= 1 {
            let (report, run_report) = self
                .run_once(benchmark, dataset, ingest_wait, 1, self.config.repetitions)
                .await?;
            self.phase(Phase::Publishing).await?;
            return publish_reports(
                &self.config,
                report,
                run_report,
                self.journal
                    .as_ref()
                    .map(|journal| (journal, dataset.instances())),
            )
            .await;
        }

        let mut reports = BenchmarkSeries::default();
        reports
            .try_reserve(self.config.repetitions)
            .map_err(|error| {
                EvalError::Pipeline(format!("cannot reserve repetition reports: {error}"))
            })?;
        let run_report = match self.config.repeat_scope {
            RepeatScope::Read => {
                // Read scope bounds only reads over one corpus; ingest-induced
                // variance is outside this figure and is not reproducibility.
                //
                // Which corpus, in precedence order:
                //  1. `read_only_spaces` — the caller already has one. No
                //     ingest pass runs at all; all N repetitions read it.
                //     This is the measurement the guard used to make
                //     unreachable.
                //  2. `persist_spaces` — one ingest pass fills it, at the
                //     caller's path rather than one minted behind their back.
                //  3. neither — one ingest pass into a private path, as
                //     before.
                let reuse = self.config.read_only_spaces.clone();
                let manifest_path = reuse.clone().or_else(|| self.config.persist_spaces.clone());
                let manifest_path = manifest_path
                    .or_else(|| self.journal.as_ref().map(Journal::repetition_manifest))
                    .unwrap_or_else(|| {
                        self.config.output_dir.join(format!(
                            ".{}-stability-spaces-{}.json",
                            benchmark.id(),
                            uuid::Uuid::now_v7(),
                        ))
                    });

                // The published report and `*.run.json` come from the first
                // sub-run, whichever kind that is: with a caller-supplied
                // corpus there is no ingest pass to take them from.
                let mut first: Option<RunReport> = None;

                let corpus_wait = if reuse.is_none() {
                    let ingest_config = self.config.for_ingest_subrun(&manifest_path);
                    let ingest_runner =
                        self.for_pass(ingest_config, scoring, self.recording(&manifest_path));
                    let (report, run_report) = ingest_runner
                        .run_once(benchmark, dataset, ingest_wait, 1, self.config.repetitions)
                        .await?;
                    reports.push(report);
                    first = Some(run_report);
                    Some(ingest_wait)
                } else {
                    None
                };

                while reports.len() < self.config.repetitions {
                    let read_config = self.config.for_read_subrun(&manifest_path, corpus_wait);
                    let read_runner =
                        self.for_pass(read_config, scoring, self.replaying(&manifest_path));
                    let (read_report, read_run_report) = read_runner
                        .run_once(
                            benchmark,
                            dataset,
                            read_runner.config.ingest_wait,
                            reports.len() + 1,
                            self.config.repetitions,
                        )
                        .await?;
                    reports.push(read_report);
                    if first.is_none() {
                        first = Some(read_run_report);
                    }
                }

                first.expect("read scope runs at least one repetition above repetitions = 1")
            }
            RepeatScope::Full => {
                // Full scope bounds the complete benchmark, including ingest.
                let mut run_report = None;
                for repetition in 1..=self.config.repetitions {
                    let full_config = self.config.for_full_subrun();
                    let full_runner = self.for_pass(full_config, scoring, None);
                    let (full_report, full_run_report) = full_runner
                        .run_once(
                            benchmark,
                            dataset,
                            ingest_wait,
                            repetition,
                            self.config.repetitions,
                        )
                        .await?;
                    if run_report.is_none() {
                        run_report = Some(full_run_report);
                    }
                    reports.push(full_report);
                }
                run_report.expect("full scope has at least one repetition")
            }
        };

        let report = reports
            .finish(self.config.stability_tolerance, self.config.repeat_scope)
            .map_err(|error| EvalError::Pipeline(format!("repeated report refused: {error}")))?;
        self.phase(Phase::Publishing).await?;
        publish_reports(
            &self.config,
            report,
            run_report,
            self.journal
                .as_ref()
                .map(|journal| (journal, dataset.instances())),
        )
        .await
    }
}
