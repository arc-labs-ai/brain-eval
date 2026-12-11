//! `EvalRunner` — drive a benchmark end-to-end.
//!
//! For each `EvalInstance`:
//! 1. Spin up a fresh harness (= fresh `SpaceId` = guaranteed isolation
//!    from other questions per spec §12/02).
//! 2. Ingest every session via [`crate::client::harness::BrainEvalHarness::ingest`].
//! 3. Run a RECALL with the question as the cue.
//! 4. Synthesize an answer from the top-K hits.
//! 5. Judge against ground truth.
//! 6. Record a [`QuestionResult`].
//!
//! Instances sharing a non-empty `conversation_id` are ingested once
//! per conversation and queried multiple times — this is the
//! LongMemEval / LoCoMo shape.

mod assemble;
mod capture;
mod guards;
mod ingest;
mod manifest_publication;
mod measured;
mod progress;
mod provision;
mod selection;

use manifest_publication::ManifestPublisher;
mod read;

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use tracing::warn;

use self::assemble::{
    bracket_metric, bracket_value, file_bundles, generated_bundle, memory_lifecycle_report,
    metrics_for_arm, publish_reports, question_counts, restore_instance_order,
};
use self::capture::capture_conversation_graph;
use self::guards::guard_repetitions;
use self::ingest::{failed_question_result, failed_record, ingest_sessions, ConvWrite};
use self::measured::MeasuredRows;
use self::progress::{LiveProgress, ProgressState};
use self::provision::{
    create_delegated_space, delegated_credential_refusal, ensure_namespace_credential,
    load_delegated_manifest, load_space_manifest, mint_or_cached, missing_llm_credential_message,
    save_space_manifest,
};
use self::read::{shuffled_index, verify_memory_list, GradingSpend};
use self::selection::SelectedInstances;
use crate::bench::config::{
    pipeline_code_provenance, DelegatedRunConfig, EvalArm, IngestWaitMode, RepeatScope, RunConfig,
};
use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::{EvalInstance, QuestionType};
use crate::bench::core::outcome::{JudgeResult, QuestionResult, SupportGrade};
use crate::bench::lanes::load_conversations;
use crate::bench::report::baselines::CompetitorBaselines;
use crate::bench::report::run_report::{
    ConversationWrite, ExtractionHealth, FailureAttribution, MemoryExtraction, QuestionRecord,
    ReadReport, RunMetadata, RunMode, RunReport, WriteReport,
};
use crate::bench::report::shape::{
    measured_at_or_below_floor, ArmReport, BenchmarkMeta, BenchmarkReport, BenchmarkSeries,
    CapabilityBracket, ContractEvidence, DatasetBundle, IngestObservations, TaskCompleteness,
};
use crate::bench::score::metrics::{compute_evidence_metrics, ConversationWriteCounts};
use crate::bench::score::retrieval::EvidenceTurns;
use crate::bench::score::stats::{aggregate_stage_latency, StageLatencySample};
use crate::bench::space_manifest::{
    ConversationIngest, CorpusFingerprint, CorpusSelector, SpaceManifest,
};
use crate::bench::synthesize::{synthesize_answer, SynthOutput};
use crate::client::drain::{
    drain_write_path_with_stage_source, merge_declared_stages,
    observe_write_path_with_stage_source, DeclaredStageLedger, DrainBarrierStats, DrainLimits,
    DrainVerdict,
};
use crate::client::harness::{
    stage_replay_anchor, BrainEvalHarness, CheckedService, HarnessError, MemoryWriteLifecycle,
    RecallOutcome,
};
use crate::client::metrics::PrometheusMetrics;
use crate::client::new_id;
use brain_db_sdk::wire::types::WaitMode;

use crate::bench::Judge;
use crate::llm::{LlmClientConfigError, ProviderBinding};

/// Holds a conversation's ingest connection open until the run-wide drain barrier returns,
/// along with its declared stage ledger and replay anchor for unresolved stage completions.
struct HeldIngest {
    harness: BrainEvalHarness,
    stages: Option<DeclaredStageLedger>,
    replay_anchor: Option<NonZeroU64>,
}

impl HeldIngest {
    fn new(harness: BrainEvalHarness, cw: &mut ConvWrite) -> Self {
        Self {
            harness,
            stages: cw.take_declared_stages(),
            replay_anchor: stage_replay_anchor(cw.memory_lifecycles()),
        }
    }

    async fn replay_into(
        &mut self,
        cw: &mut ConvWrite,
        deadline: tokio::time::Instant,
    ) -> Option<DeclaredStageLedger> {
        if let Some(previous) = self.stages {
            self.stages = Some(
                cw.record_stage_replay(&self.harness, previous, deadline)
                    .await,
            );
        }
        self.stages
    }

    fn stages(&self) -> Option<DeclaredStageLedger> {
        self.stages
    }

    fn replay_anchor(&self) -> Option<NonZeroU64> {
        self.replay_anchor
    }

    async fn close(self) -> Result<(), HarnessError> {
        self.harness.close().await
    }
}

/// Validated dataset section shared by preflight and every repetition.
pub struct PreparedDataset {
    benchmark_id: &'static str,
    selection_identity: String,
    datasets_path: Option<PathBuf>,
    selected: SelectedInstances,
    bundles: Vec<DatasetBundle>,
    evidence: Option<EvidenceTurns>,
}

impl PreparedDataset {
    /// Prepare a section without contacting a server. File-backed datasets
    /// validate every source row, retaining only the selected questions.
    pub fn load(benchmark: &dyn Benchmark, config: &RunConfig) -> Result<Self, EvalError> {
        let datasets_path = if let Some(path) = config.datasets_dir_override() {
            Some(path.to_path_buf())
        } else if benchmark.requires_datasets_dir() {
            Some(datasets_dir()?.path().to_path_buf())
        } else {
            None
        };
        let selection = CorpusSelector::from_config(config);
        let path = datasets_path.as_deref().unwrap_or_else(|| Path::new("."));
        let (selected, mut bundles) = SelectedInstances::load(benchmark, path, selection)?;
        if bundles.is_empty() {
            let files = benchmark.dataset_files(path);
            bundles = if files.is_empty() {
                vec![generated_bundle(benchmark.id(), &selected.instances)]
            } else {
                file_bundles(files)?
            };
        }
        let evidence = if benchmark.id() == "locomo" {
            let source = path.join("locomo").join("locomo10.json");
            let conversations =
                load_conversations(&source).map_err(|reason| EvalError::ParseError {
                    path: source.display().to_string(),
                    reason,
                })?;
            Some(EvidenceTurns::for_questions(
                conversations,
                selected
                    .instances
                    .iter()
                    .map(|instance| instance.question_id.as_str()),
            ))
        } else {
            None
        };
        Ok(Self {
            benchmark_id: benchmark.id(),
            selection_identity: selection.section_identity(),
            datasets_path,
            selected,
            bundles,
            evidence,
        })
    }

    /// Resolved directory for file-backed datasets.
    pub fn datasets_path(&self) -> Option<&Path> {
        self.datasets_path.as_deref()
    }

    /// Total questions in the complete dataset.
    pub fn full_count(&self) -> usize {
        self.selected.full_count
    }

    /// Questions that passed filters before offset and limit.
    pub fn matched_count(&self) -> usize {
        self.selected.matched_count
    }

    /// Questions in the selected window, in source order.
    pub fn instances(&self) -> &[EvalInstance] {
        &self.selected.instances
    }

    /// Maximum number of selected conversations that can run concurrently.
    pub fn concurrency(&self, requested: usize) -> usize {
        self.selected.concurrency(requested)
    }
}

/// Wraps the optional `live-llm` answer synthesizer — the synthesis-side
/// sibling of [`Judge`] (runner-local; only this module synthesizes).
#[derive(Default)]
struct SynthSlot {
    #[cfg(feature = "live-llm")]
    synth: Option<crate::bench::synthesize::LlmSynthesizer>,
}

impl SynthSlot {
    fn from_env() -> Result<Self, LlmClientConfigError> {
        #[cfg(not(feature = "live-llm"))]
        crate::llm::model_from_env("BRAIN_EVAL_SYNTH_MODEL")?;
        Ok(Self {
            #[cfg(feature = "live-llm")]
            synth: crate::bench::synthesize::LlmSynthesizer::from_env()?,
        })
    }

    fn for_pass(&self) -> Self {
        Self {
            #[cfg(feature = "live-llm")]
            synth: self.synth.as_ref().map(|synth| synth.for_pass()),
        }
    }

    /// Compose an answer from a RECALL outcome: the LLM synthesizer when
    /// configured, else the heuristic. Both branch on the answer shape
    /// (grounded value / honest abstention / episodic snippets).
    async fn synthesize(
        &self,
        question: &str,
        outcome: &RecallOutcome,
        qtype: QuestionType,
        episodic_cap: usize,
    ) -> SynthOutput {
        #[cfg(feature = "live-llm")]
        if let Some(synth) = &self.synth {
            return synth
                .synthesize(question, outcome, qtype, episodic_cap)
                .await;
        }
        SynthOutput {
            answer: synthesize_answer(question, outcome, qtype, episodic_cap),
            // The heuristic path spends no provider tokens — unmeasured
            // rather than zero, so the report cannot read a heuristic run as
            // a metered run that happened to cost nothing.
            tokens: None,
        }
    }
}

struct Scoring {
    judge: Judge,
    synth: SynthSlot,
}

impl Scoring {
    fn benchmark_meta(
        &self,
        benchmark_id: &str,
        benchmark_name: &str,
        benchmark_url: &str,
        instance_count: usize,
    ) -> BenchmarkMeta {
        BenchmarkMeta::new_with_judge_temperature(
            benchmark_id,
            benchmark_name,
            benchmark_url,
            &self.judge.describe(),
            instance_count,
            self.judge.request_temperature(),
        )
    }

    fn from_env() -> Result<Self, LlmClientConfigError> {
        Ok(Self {
            judge: Judge::from_env()?,
            synth: SynthSlot::from_env()?,
        })
    }

    fn from_bindings(
        _judge: Option<&ProviderBinding>,
        _synth: Option<&ProviderBinding>,
    ) -> Result<Self, LlmClientConfigError> {
        #[cfg(not(feature = "live-llm"))]
        if _judge.is_some() || _synth.is_some() {
            return Err(LlmClientConfigError::LiveScoringUnavailable);
        }
        let judge = Judge::Heuristic;
        #[cfg(feature = "live-llm")]
        let judge = crate::bench::score::llm_judge::LlmJudge::from_binding(_judge)?
            .map_or(judge, Judge::Llm);
        Ok(Self {
            judge,
            synth: SynthSlot {
                #[cfg(feature = "live-llm")]
                synth: crate::bench::synthesize::LlmSynthesizer::from_binding(_synth)?,
            },
        })
    }

    fn for_pass(&self) -> Self {
        Self {
            judge: self.judge.for_pass(),
            synth: self.synth.for_pass(),
        }
    }
}

#[cfg(test)]
mod judge_temperature_tests {
    use super::*;
    use crate::bench::config::DelegatedRunSettings;
    use crate::bench::report::format::{
        html::HtmlReporter, json::JsonReporter, run_json::JsonRunReporter, text::TextReporter,
        Reporter,
    };
    use crate::bench::score::metrics::compute_full_metrics;
    #[cfg(feature = "live-llm")]
    use crate::llm::{ValidatedModel, DEFAULT_OPENAI_MODEL};

    #[test]
    fn report_temperature_follows_the_configured_judge() {
        assert_report_temperature(None, "heuristic", None, "not set");

        #[cfg(feature = "live-llm")]
        for (model, judge_model, expected, display) in [
            (DEFAULT_OPENAI_MODEL, "openai:gpt-6.2-sol", None, "not set"),
            (
                "claude-sonnet-4-6",
                "anthropic:claude-sonnet-4-6",
                Some(0.0),
                "0",
            ),
        ] {
            let binding = ProviderBinding::new(
                ValidatedModel::parse(model).unwrap(),
                "http://127.0.0.1:1/v1",
                "synthetic-provider-key",
            )
            .unwrap();
            assert_report_temperature(Some(&binding), judge_model, expected, display);
        }
    }

    fn assert_report_temperature(
        binding: Option<&ProviderBinding>,
        judge_model: &str,
        expected: Option<f64>,
        display: &str,
    ) {
        let scoring = Scoring::from_bindings(binding, None).unwrap();
        let meta = scoring.benchmark_meta("synthetic", "Synthetic", "", 0);
        assert_eq!(meta.judge_model, judge_model);
        let summary = BenchmarkReport::build(
            meta,
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        let settings = DelegatedRunSettings::new(None, None, 1, RepeatScope::Read, 0.0).unwrap();
        let config = DelegatedRunConfig::new(
            "127.0.0.1:1".parse().unwrap(),
            "synthetic".to_owned(),
            settings,
        );
        let run = RunReport::new(
            RunMetadata::from_parts(&summary.meta, config.as_run_config(), RunMode::Ingest, 0),
            WriteReport::default(),
            ReadReport::default(),
            summary.metrics.clone(),
            Vec::new(),
        );
        let path = std::env::temp_dir().join(format!(
            "brain-eval-judge-temperature-{}",
            std::process::id()
        ));
        JsonReporter.write(&summary, &path).unwrap();
        let summary_bytes = std::fs::read(&path).unwrap();
        let loaded_summary: BenchmarkReport = serde_json::from_slice(&summary_bytes).unwrap();
        assert_eq!(loaded_summary.meta.judge_temperature, expected);

        JsonRunReporter.write(&run, &path).unwrap();
        let run_bytes = std::fs::read(&path).unwrap();
        let loaded_run: RunReport = serde_json::from_slice(&run_bytes).unwrap();
        assert_eq!(loaded_run.run.judge_temperature, expected);

        let mut summary_json: serde_json::Value = serde_json::from_slice(&summary_bytes).unwrap();
        let mut run_json: serde_json::Value = serde_json::from_slice(&run_bytes).unwrap();
        let expected_json = serde_json::json!(expected);
        assert_eq!(run_json["schema_version"], 3);
        assert_eq!(
            summary_json["meta"]
                .as_object_mut()
                .unwrap()
                .remove("judge_temperature"),
            Some(expected_json.clone())
        );
        assert_eq!(
            run_json["run"]
                .as_object_mut()
                .unwrap()
                .remove("judge_temperature"),
            Some(expected_json)
        );
        let summary_without_temperature: BenchmarkReport =
            serde_json::from_value(summary_json).unwrap();
        let run_without_temperature: RunReport = serde_json::from_value(run_json).unwrap();
        assert_eq!(summary_without_temperature.meta.judge_temperature, None);
        assert_eq!(run_without_temperature.run.judge_temperature, None);

        TextReporter.write(&summary, &path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        HtmlReporter.write(&summary, &path).unwrap();
        let html = std::fs::read_to_string(&path).unwrap();
        HtmlReporter.write_complete(&summary, &run, &path).unwrap();
        let complete = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(path).unwrap();

        let text_temperature = format!(", temp {display})");
        assert!(text
            .lines()
            .any(|line| line.starts_with("judge prompt:") && line.ends_with(&text_temperature)));
        let html_temperature = format!(", temp {display})</span>");
        assert!(html.contains(&html_temperature));
        assert!(complete.contains(&html_temperature));
        assert!(complete.contains(&format!("<dt>Judge temperature</dt><dd>{display}</dd>")));
    }
}

#[cfg(all(test, not(feature = "live-llm")))]
mod delegated_scoring_tests {
    use super::*;
    use crate::llm::{ValidatedModel, DEFAULT_OPENAI_MODEL};

    #[test]
    fn refuses_either_live_binding_and_accepts_heuristic_scoring() {
        let binding = ProviderBinding::new(
            ValidatedModel::parse(DEFAULT_OPENAI_MODEL).unwrap(),
            "http://127.0.0.1:1/v1",
            "synthetic-provider-key",
        )
        .unwrap();
        for (judge, synth) in [(Some(&binding), None), (None, Some(&binding))] {
            let error = Scoring::from_bindings(judge, synth).err().unwrap();
            assert!(matches!(
                error,
                LlmClientConfigError::LiveScoringUnavailable
            ));
            assert_eq!(
                error.to_string(),
                "configured scoring requires the live-llm build feature"
            );
        }
        let scoring = Scoring::from_bindings(None, None).unwrap();
        assert!(matches!(scoring.judge, Judge::Heuristic));
    }
}

#[derive(Clone)]
enum RunAccess {
    Direct,
    Delegated {
        service: CheckedService,
        metrics_url: Option<reqwest::Url>,
    },
}

enum ConversationAccess<'a> {
    Direct {
        space_id: [u8; 16],
        token: String,
    },
    Delegated {
        service: &'a CheckedService,
        selector: String,
    },
}

impl ConversationAccess<'_> {
    async fn connect(
        &self,
        endpoint: std::net::SocketAddr,
    ) -> Result<BrainEvalHarness, HarnessError> {
        match self {
            Self::Direct { space_id, token } => {
                BrainEvalHarness::connect_with_token(endpoint, *space_id, token.clone()).await
            }
            Self::Delegated { service, selector } => {
                service.connect_conversation(selector.clone()).await
            }
        }
    }
}

/// Drives a benchmark to completion and produces a [`BenchmarkReport`].
pub struct EvalRunner {
    config: RunConfig,
    competitor_fn: CompetitorBaselines,
    scoring: Result<Scoring, Arc<LlmClientConfigError>>,
    manifest_publisher: ManifestPublisher,
    access: RunAccess,
}

impl EvalRunner {
    /// New runner with explicit config and competitor table.
    #[must_use]
    pub fn new(config: RunConfig, competitor_fn: CompetitorBaselines) -> Self {
        let scoring = if config.retrieval_only || config.verify_memory_list {
            Ok(Scoring {
                judge: Judge::Heuristic,
                synth: SynthSlot::default(),
            })
        } else {
            Scoring::from_env().map_err(Arc::new)
        };
        Self {
            config,
            competitor_fn,
            scoring,
            access: RunAccess::Direct,
            manifest_publisher: ManifestPublisher::new(),
        }
    }

    /// Bind a run to its checked service and resolved evaluator settings.
    pub fn new_delegated(
        config: DelegatedRunConfig,
        competitor_fn: CompetitorBaselines,
        service: CheckedService,
        judge: Option<&ProviderBinding>,
        synth: Option<&ProviderBinding>,
        metrics_url: Option<reqwest::Url>,
    ) -> Result<Self, EvalError> {
        let config = config.into_run_config();
        if config.namespace != service.namespace() {
            return Err(EvalError::Pipeline(
                "configured namespace differs from checked service namespace".into(),
            ));
        }
        let scoring = Scoring::from_bindings(judge, synth)
            .map_err(|error| EvalError::ScoringConfiguration(Arc::new(error)))?;
        Ok(Self {
            config,
            competitor_fn,
            scoring: Ok(scoring),
            manifest_publisher: ManifestPublisher::new(),
            access: RunAccess::Delegated {
                service,
                metrics_url,
            },
        })
    }

    fn for_pass(&self, config: RunConfig, scoring: &Scoring) -> Self {
        Self {
            config,
            competitor_fn: self.competitor_fn,
            scoring: Ok(scoring.for_pass()),
            manifest_publisher: self.manifest_publisher.clone(),
            access: self.access.clone(),
        }
    }

    fn scoring(&self) -> Result<&Scoring, EvalError> {
        self.scoring
            .as_ref()
            .map_err(|error| EvalError::ScoringConfiguration(Arc::clone(error)))
    }

    /// Check the stored scoring setup result before preparing a dataset.
    pub fn check_scoring_configuration(&self) -> Result<(), EvalError> {
        self.scoring().map(|_| ())
    }

    /// Read helpers run only after `run_once` has checked scoring.
    fn active_scoring(&self) -> &Scoring {
        self.scoring
            .as_ref()
            .expect("run_once requires configured scoring")
    }

    /// Compose an answer from a RECALL outcome.
    async fn synth_answer(&self, instance: &EvalInstance, outcome: &RecallOutcome) -> SynthOutput {
        let cap = self.config.max_results as usize;
        self.active_scoring()
            .synth
            .synthesize(&instance.question, outcome, instance.question_type, cap)
            .await
    }

    /// Score one answer.
    async fn judge_answer(&self, instance: &EvalInstance, system_answer: &str) -> JudgeResult {
        self.active_scoring()
            .judge
            .grade(
                &instance.question_id,
                instance.question_type,
                &instance.question,
                &instance.answer,
                system_answer,
            )
            .await
    }

    /// Answer-supporting context recall — see [`Judge::grade_support`].
    async fn judge_support(&self, instance: &EvalInstance, retrieved: &[String]) -> SupportGrade {
        self.active_scoring()
            .judge
            .grade_support(&instance.question, &instance.answer, retrieved)
            .await
    }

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
        if matches!(&self.access, RunAccess::Delegated { .. })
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
        if benchmark.id() != dataset.benchmark_id
            || CorpusSelector::from_config(&self.config).section_identity()
                != dataset.selection_identity
            || self
                .config
                .datasets_dir_override()
                .is_some_and(|path| dataset.datasets_path() != Some(path))
        {
            return Err(EvalError::Pipeline(
                "prepared dataset does not match the requested benchmark and selection".into(),
            ));
        }
        let ingest_wait = if self.config.read_only_spaces.is_some() {
            self.config.ingest_wait
        } else {
            IngestWaitMode::Ack
        };
        if self.config.repetitions <= 1 {
            let (report, run_report) = self
                .run_once(benchmark, dataset, ingest_wait, 1, self.config.repetitions)
                .await?;
            return publish_reports(&self.config, report, run_report).await;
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
                let manifest_path = manifest_path.unwrap_or_else(|| {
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
                    let ingest_runner = self.for_pass(ingest_config, scoring);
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
                    let read_runner = self.for_pass(read_config, scoring);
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
                    let full_runner = self.for_pass(full_config, scoring);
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
        publish_reports(&self.config, report, run_report).await
    }

    async fn run_once(
        &self,
        benchmark: &dyn Benchmark,
        dataset: &PreparedDataset,
        ingest_wait: IngestWaitMode,
        repetition: usize,
        repetitions: usize,
    ) -> Result<(BenchmarkReport, RunReport), EvalError> {
        let scoring = self.scoring()?;
        let instances = dataset.instances();
        let groups = &dataset.selected.groups;
        let concurrency = dataset.concurrency(self.config.concurrency);

        let meta = scoring.benchmark_meta(
            benchmark.id(),
            benchmark.display_name(),
            benchmark.url(),
            instances.len(),
        );
        let mut meta = meta
            .with_signal_metric(benchmark.signal_metric())
            .map_err(|error| EvalError::Pipeline(format!("raw report assembly refused: {error}")))?
            .with_concurrency(concurrency)
            .map_err(|error| EvalError::Pipeline(format!("raw report assembly refused: {error}")))?
            .with_full_instance_count(dataset.full_count())
            .map_err(|error| EvalError::Pipeline(format!("raw report assembly refused: {error}")))?
            .with_max_questions(self.config.max_questions)
            .map_err(|error| EvalError::Pipeline(format!("raw report assembly refused: {error}")))?
            .with_repeat_and_top_k(self.config.repetitions, self.config.max_results)
            .map_err(|error| EvalError::Pipeline(format!("raw report assembly refused: {error}")))?
            .with_retrieval_only(self.config.retrieval_only)
            .map_err(|error| EvalError::Pipeline(format!("raw report assembly refused: {error}")))?
            .with_repeat_scope(self.config.repeat_scope)
            .map_err(|error| EvalError::Pipeline(format!("raw report assembly refused: {error}")))?
            .with_ingest_wait(ingest_wait)
            .map_err(|error| EvalError::Pipeline(format!("raw report assembly refused: {error}")))?
            .with_corpus_provenance(
                pipeline_code_provenance(),
                question_counts(instances, benchmark),
                dataset.bundles.clone(),
            )
            .map_err(|error| {
                EvalError::Pipeline(format!("raw report assembly refused: {error}"))
            })?;

        // Identity of the corpus THIS run's inputs describe. Computed from
        // the same `DatasetBundle` values the report publishes, so the
        // manifest's notion of "this corpus" and the report's
        // comparability block can never disagree. An ingesting run records
        // it; a read-only run checks the manifest against it, because
        // reused space ids resolve whether or not the bytes behind them are
        // the ones these questions were written against.
        let corpus = CorpusFingerprint::for_run(
            benchmark.id(),
            &self.config,
            &meta.dataset_bundles,
            instances.len(),
        );

        let mut question_results: Vec<QuestionResult> = Vec::with_capacity(instances.len());
        // Exhaustive run-report accumulators, filled alongside the summary
        // results and assembled into the `*.run.json` artifact at the end.
        let mut conversation_writes: Vec<ConversationWrite> = Vec::new();
        let mut conversation_write_counts: Vec<ConversationWriteCounts> = Vec::new();
        let mut ingest_failed_conversations = 0usize;
        let mut ingest_failure_cause: Option<String> = None;
        let mut question_records: Vec<QuestionRecord> = Vec::with_capacity(instances.len());
        // What this run's writes declared outstanding at ENCODE and how much
        // of it the completion stream reported, accumulated over every
        // conversation. This is the only evidence keyed to the memories this
        // run wrote; the drain barrier's other inputs are server-wide.
        let mut declared_stages = Some(DeclaredStageLedger::default());
        let mut stages_without_held_connection = Some(DeclaredStageLedger::default());

        // Successful ingest connections stay open until the barrier returns.
        // Phase 2 reconnects with the conversation's access.
        struct Prepared<'a> {
            conv_key: String,
            idxs: Vec<usize>,
            access: ConversationAccess<'a>,
            cw: ConvWrite,
            held: Option<HeldIngest>,
        }
        let mut prepared: Vec<Prepared<'_>> = Vec::with_capacity(groups.len());
        // Whether any conversation actually wrote. A read-only run ingests
        // nothing, so it has no write-side extraction health to scrape.
        let mut ingested_any = false;

        let delegated = matches!(&self.access, RunAccess::Delegated { .. });
        if delegated
            && self.config.read_only_spaces.is_some()
            && self.config.persist_spaces.is_some()
        {
            return Err(EvalError::Pipeline(
                "delegated replay cannot also publish an ingest manifest".into(),
            ));
        }

        // Read-only mode: reconnect to the spaces a prior `--persist-spaces`
        // run recorded and SKIP ingest entirely, so the read path can be
        // re-measured against the already-populated store with no write cost.
        let (read_only, persist_corpus) = match (
            &self.config.read_only_spaces,
            &self.config.persist_spaces,
        ) {
            (Some(path), persist_path) => {
                let persist_corpus = persist_path.as_ref().map(|_| corpus.clone());
                let m = if delegated {
                    load_delegated_manifest(path.clone(), corpus).await?
                } else {
                    let m =
                        load_space_manifest(&self.manifest_publisher, path.clone(), corpus).await?;
                    if groups.keys().any(|key| m.selector_for(key).is_some()) {
                        return Err(EvalError::Pipeline(
                            "read-only: delegated spaces require a delegated service connection"
                                .into(),
                        ));
                    }
                    m
                };
                println!(
                    "eval: read-only mode — reusing {} spaces from {} (no ingest)",
                    m.len(),
                    path.display()
                );
                // A read-only run has no write phase, so its own report
                // records `write.drain = null` and `write` counts of zero.
                // Whatever bounds the ingesting run observed can only reach
                // this run's reader through the manifest.
                let caveats = m.reuse_caveats();
                for caveat in &caveats {
                    println!("eval: reused-corpus caveat — {caveat}");
                    if !delegated {
                        warn!(manifest = %path.display(), caveat = %caveat, "reused corpus caveat");
                    }
                }
                // Into the report as well as onto stdout: a reader of the
                // saved artifact never saw this run's console, and a read-only
                // report that says nothing about the ingest behind its numbers
                // is how runs get published with no provenance at all.
                meta = meta.with_corpus_caveats(caveats).map_err(|error| {
                    EvalError::Pipeline(format!("raw report assembly refused: {error}"))
                })?;
                (Some(m), persist_corpus)
            }
            (None, Some(_)) => (None, Some(corpus)),
            (None, None) => (None, None),
        };
        // Persist mode: record each conversation's space id so a later
        // read-only run can reuse it. Only meaningful on an ingesting run.
        let mut persist = match persist_corpus {
            Some(corpus) if delegated => Some(
                SpaceManifest::new_delegated(self.config.endpoint.to_string(), corpus)
                    .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?,
            ),
            Some(corpus) => Some(SpaceManifest::new(self.config.endpoint.to_string(), corpus)),
            None => None,
        };

        let is_read_only = read_only.is_some();
        let progress_arm = self
            .config
            .arms
            .iter()
            .copied()
            .find(|&arm| arm == EvalArm::Measured)
            .or_else(|| self.config.arms.first().copied());
        let progress = LiveProgress::start(
            &self.config.output_dir,
            &meta,
            (repetition, repetitions),
            is_read_only,
            self.config.verify_memory_list,
            progress_arm,
            instances
                .iter()
                .map(|instance| instance.question_id.clone())
                .collect(),
        )
        .await;

        let full_trace = if delegated {
            self.config.full_trace()
        } else {
            full_trace_enabled()
        };
        let drain_metrics_addr = (!delegated
            && (self.config.requires_write_drain() || !env_truthy("BRAIN_EVAL_NO_DRAIN")))
        .then(|| self.config.drain_metrics());

        struct Planned<'a> {
            conv_key: String,
            idxs: Vec<usize>,
            access: Result<ConversationAccess<'a>, &'static str>,
        }
        let mut planned = Vec::with_capacity(groups.len());
        match &self.access {
            RunAccess::Delegated { service, .. } => {
                let corpus_id = uuid::Uuid::from_bytes(new_id());
                for (ordinal, (conv_key, idxs)) in groups.iter().enumerate() {
                    let selector = if let Some(manifest) = &read_only {
                        manifest
                            .selector_for(conv_key)
                            .ok_or_else(|| {
                                EvalError::Pipeline(format!(
                                "read-only manifest has no selector for conversation '{conv_key}'"
                            ))
                            })?
                            .to_owned()
                    } else {
                        let selector = format!("eval:{corpus_id}:{ordinal}");
                        if let Some(manifest) = &mut persist {
                            manifest
                                .record_delegated(conv_key, selector.clone())
                                .map_err(|error| {
                                    std::io::Error::new(std::io::ErrorKind::InvalidData, error)
                                })?;
                        }
                        selector
                    };
                    planned.push(Planned {
                        conv_key: conv_key.clone(),
                        idxs: idxs.clone(),
                        access: Ok(ConversationAccess::Delegated { service, selector }),
                    });
                }
            }
            RunAccess::Direct => {
                let minter = self.config.key_minter();
                if let Err(e) = minter.mint(new_id()).await {
                    return Err(EvalError::Pipeline(format!(
                        "preflight: cannot mint data-plane keys via the admin plane — {e}. \
                         The docker-boot harness sets the admin secret automatically; for an \
                         external server set BRAIN_EVAL_ADMIN_SECRET (and BRAIN_EVAL_ADMIN_PORT \
                         if the admin listener is not on 9092)."
                    )));
                }
                let mut tokens = BTreeMap::new();
                for (conv_key, idxs) in groups {
                    let space = match &read_only {
                        Some(manifest) => manifest.space_for(conv_key),
                        None => Some(new_id()),
                    };
                    let access = match space {
                        Some(space_id) => {
                            match mint_or_cached(&minter, &mut tokens, space_id).await {
                                Ok(token) => {
                                    if read_only.is_none() {
                                        if let Some(manifest) = &mut persist {
                                            manifest.record(conv_key, space_id);
                                        }
                                    }
                                    Ok(ConversationAccess::Direct { space_id, token })
                                }
                                Err(error) => {
                                    warn!(conversation = %conv_key, %error, "key mint failed");
                                    Err("data-plane key mint failed")
                                }
                            }
                        }
                        None => {
                            warn!(conversation = %conv_key, "read-only conversation has no recorded space");
                            Err("read-only: no persisted space for conversation")
                        }
                    };
                    planned.push(Planned {
                        conv_key: conv_key.clone(),
                        idxs: idxs.clone(),
                        access,
                    });
                }
                if read_only.is_none() {
                    if let Some(access) = planned.iter().find_map(|p| p.access.as_ref().ok()) {
                        let harness = access
                            .connect(self.config.endpoint)
                            .await
                            .map_err(EvalError::Harness)?;
                        let provisioned =
                            ensure_namespace_credential(&harness, &self.config.namespace).await;
                        if let Err(error) = harness.close().await {
                            warn!(%error, "credential preflight connection close failed");
                        }
                        provisioned?;
                    }
                }
            }
        }

        // ---- phase 1: connect + ingest, bounded-concurrently ----
        //
        // Each conversation writes into its own `SpaceId`, so no ingest can
        // observe another's data and they may overlap freely. Sessions
        // WITHIN a conversation stay strictly ordered: they share one space,
        // and a stateful predicate's "newer value supersedes the older" is
        // defined by write order — the supersession benchmark exists to
        // check exactly that, so parallelising there would be measuring a
        // race instead.
        struct IngestOutcome<'a> {
            conv_key: String,
            idxs: Vec<usize>,
            access: Option<ConversationAccess<'a>>,
            cw: ConvWrite,
            failure: Option<String>,
            server_version: Option<String>,
            failed_records: Vec<QuestionRecord>,
            held: Option<HeldIngest>,
        }

        let progress_ref = &progress;
        let ingest_conversation = |Planned {
                                       conv_key,
                                       idxs,
                                       access,
                                   }| async move {
            let phase = if is_read_only {
                ProgressState::CheckingAccess
            } else {
                ProgressState::Ingesting
            };
            progress_ref.advance(&idxs, phase).await;

            let mut held = None;
            let (access, cw, failure, server_version) = match access {
                Err(reason) => (None, ConvWrite::skipped(), Some(reason.to_owned()), None),
                Ok(access) => match access.connect(self.config.endpoint).await {
                    Err(error) if delegated => return Err(EvalError::Harness(error)),
                    Err(error) => {
                        warn!(conversation = %conv_key, %error, "harness connect failed");
                        (
                            None,
                            ConvWrite::skipped(),
                            Some(format!("connect failed: {error}")),
                            None,
                        )
                    }
                    Ok(harness) => {
                        let mut cw = if is_read_only {
                            ConvWrite::skipped()
                        } else {
                            create_delegated_space(&harness).await?;
                            let ingest =
                                ingest_sessions(&harness, &instances[idxs[0]], WaitMode::Ack).await;
                            if ingest.missing_llm_credential() {
                                return Err(if delegated {
                                    delegated_credential_refusal(&self.config.namespace)
                                } else {
                                    EvalError::NotAResult(missing_llm_credential_message(
                                        &self.config.namespace,
                                    ))
                                });
                            }
                            ConvWrite::from_ingest(ingest)
                        };
                        let server_version = Some(harness.server_id().to_owned());
                        if !is_read_only && !cw.ingest_failed() {
                            held = Some(HeldIngest::new(harness, &mut cw));
                        } else if let Err(error) = harness.close().await {
                            if delegated {
                                return Err(EvalError::Harness(error));
                            }
                            warn!(%error, "harness close failed");
                        }
                        (Some(access), cw, None, server_version)
                    }
                },
            };
            let failed_records = if access.is_none() || failure.is_some() {
                let reason = failure.as_deref().unwrap_or("conversation unavailable");
                let mut records = Vec::with_capacity(idxs.len());
                for &idx in &idxs {
                    let record = failed_record(failed_question_result(
                        &instances[idx],
                        reason.to_owned(),
                        true,
                    ));
                    records.push(progress_ref.finish(idx, record).await);
                }
                records
            } else {
                progress_ref
                    .advance(&idxs, ProgressState::AwaitingRead)
                    .await;
                Vec::new()
            };
            Ok(IngestOutcome {
                conv_key,
                idxs,
                access,
                cw,
                failure,
                server_version,
                failed_records,
                held,
            })
        };

        use futures::StreamExt as _;
        let mut ingest_futures = planned.into_iter().map(ingest_conversation);
        let mut ingest_outcomes = Vec::new();
        // A namespace-wide ENCODE refusal stops before opening concurrent writes.
        if delegated && !is_read_only {
            for future in ingest_futures.by_ref() {
                let outcome = future.await?;
                let accepted_encode = outcome.cw.attempted() > 0;
                ingest_outcomes.push(outcome);
                if accepted_encode {
                    break;
                }
            }
        }
        let mut ingest_stream = futures::stream::iter(ingest_futures).buffer_unordered(concurrency);
        while let Some(outcome) = ingest_stream.next().await {
            ingest_outcomes.push(outcome?);
        }

        let completion_gap = if delegated && !is_read_only {
            ingest_outcomes
                .iter()
                .find_map(|outcome| ack_completion_gap(outcome.cw.memory_lifecycles()))
        } else {
            None
        };

        // Merge in group order so a failure's questions land where the
        // benchmark put them, not where the scheduler finished them.
        ingest_outcomes.sort_by(|a, b| a.conv_key.cmp(&b.conv_key));
        for mut o in ingest_outcomes {
            if meta.server_version.starts_with("unknown") {
                meta = meta
                    .with_server_version(o.server_version.clone())
                    .map_err(|error| {
                        EvalError::Pipeline(format!("raw report assembly refused: {error}"))
                    })?;
            }
            // A space id is recorded BEFORE the first write, so on its own it
            // says only "a space was minted for this key": a conversation
            // whose writes all failed leaves exactly the same manifest entry
            // as one that stored every turn. Record what the ingest achieved
            // next to it, so a later read-only run can tell the two apart.
            //
            // Guarded on an already-recorded space because `record_ingest`
            // for a key with no space id is a manifest `validate()` refusal:
            // a conversation whose data-plane mint failed never got one.
            if !is_read_only {
                if let Some(pp) = persist.as_mut() {
                    if pp.space_for(&o.conv_key).is_some() {
                        pp.record_ingest(
                            &o.conv_key,
                            ConversationIngest {
                                attempted: o.cw.attempted(),
                                stored: o.cw.stored(),
                                failed: o.cw.ingest_failed() || o.failure.is_some(),
                            },
                        );
                    }
                }
            }
            let conversation_stages = match &o.held {
                Some(held) => {
                    if let Some(anchor) = held.replay_anchor() {
                        tracing::debug!(
                            conversation = %o.conv_key,
                            replay_anchor_lsn = anchor.get(),
                            "retained ingest connection"
                        );
                    }
                    held.stages()
                }
                None => {
                    let stages = o.cw.take_declared_stages();
                    stages_without_held_connection =
                        merge_declared_stages(stages_without_held_connection, stages);
                    stages
                }
            };
            declared_stages = merge_declared_stages(declared_stages, conversation_stages);
            match (o.access, o.failure) {
                (Some(access), None) => {
                    if !is_read_only {
                        ingested_any = true;
                    }
                    prepared.push(Prepared {
                        conv_key: o.conv_key,
                        idxs: o.idxs,
                        access,
                        cw: o.cw,
                        held: o.held,
                    });
                }
                (_, failure) => {
                    if !is_read_only {
                        ingest_failed_conversations += 1;
                        if ingest_failure_cause.is_none() {
                            ingest_failure_cause = failure.clone();
                        }
                    }
                    for record in o.failed_records {
                        question_results.push(record.result.clone());
                        question_records.push(record);
                    }
                }
            }
        }

        // Reads start only after the write-path barrier returns.
        let mut delegated_extraction = None;
        let mut stage_source = async |at_gate: bool, remaining: std::time::Duration| {
            if at_gate
                && declared_stages
                    .as_ref()
                    .is_none_or(|ledger| ledger.unreported > 0)
            {
                let deadline = tokio::time::Instant::now() + remaining;
                let replays = prepared.iter_mut().filter_map(|conversation| {
                    let held = conversation.held.as_mut()?;
                    let cw = &mut conversation.cw;
                    Some(held.replay_into(cw, deadline))
                });
                let mut replays = futures::stream::iter(replays).buffer_unordered(concurrency);
                declared_stages = stages_without_held_connection;
                while let Some(ledger) = replays.next().await {
                    declared_stages = merge_declared_stages(declared_stages, ledger);
                }
            }
            declared_stages
        };
        let drain = match &self.access {
            RunAccess::Delegated { metrics_url, .. } if !is_read_only => Some(
                observe_write_path_with_stage_source(
                    metrics_url.as_ref(),
                    "all-conversations",
                    &mut stage_source,
                    |sample| {
                        ExtractionHealth::record_observation(&mut delegated_extraction, sample)
                    },
                )
                .await,
            ),
            RunAccess::Direct if ingested_any => match drain_metrics_addr {
                Some(addr) => Some(
                    drain_write_path_with_stage_source(
                        addr,
                        "all-conversations",
                        DrainLimits::DEFAULT,
                        &mut stage_source,
                    )
                    .await,
                ),
                None => None,
            },
            _ => None,
        };
        let close_futures = prepared
            .iter_mut()
            .filter_map(|conversation| conversation.held.take())
            .map(HeldIngest::close);
        let mut closing = futures::stream::iter(close_futures).buffer_unordered(concurrency);
        let mut close_failure = None;
        while let Some(result) = closing.next().await {
            if let Err(error) = result {
                if delegated {
                    if close_failure.is_none() {
                        close_failure = Some(error);
                    }
                } else {
                    warn!(%error, "harness close failed");
                }
            }
        }
        drop(closing);
        if let Some(error) = close_failure {
            return Err(EvalError::Harness(error));
        }
        let drain = match drain.map(|outcome| outcome.stats) {
            Some(stats) if stats.verdict != Some(DrainVerdict::Unobserved) => Some(stats),
            unobserved => completion_gap.or(unobserved),
        };

        // ---- phase 2: read back and judge, bounded-concurrently ----
        //
        // Conversations are independent by construction — each owns a
        // `SpaceId`, so no read can observe another's data — and every unit
        // of work here is network-bound: a RECALL round-trip and, under
        // `live-llm`, a judge call. Run sequentially, a benchmark cost the
        // SUM of those latencies; overlapped, it costs roughly their
        // maximum divided by the concurrency.
        //
        // `buffer_unordered` caps in-flight work at one number, which is
        // simultaneously the connection cap, the server-load cap, and the
        // LLM rate limit. Set `BRAIN_EVAL_CONCURRENCY=1` for strict
        // sequence.
        //
        // Results are returned OWNED and merged by the caller in instance
        // order, never appended from inside a task: a report whose question
        // order depended on which recall happened to finish first would
        // differ run to run, and two runs of the same benchmark have to be
        // diffable.
        struct GroupOutcome {
            conversation_write: Option<ConversationWrite>,
            write_counts: ConversationWriteCounts,
            measured: MeasuredRows,
            /// Connection failures before retrieval appear in report rows and failure
            /// tracking and are excluded from arm metrics.
            skipped_records: Vec<(usize, QuestionRecord)>,
            arm_results: BTreeMap<EvalArm, Vec<QuestionResult>>,
            /// What grading every question in this group cost, over every arm.
            /// Accumulated inside the task because the tasks run concurrently
            /// and the grader's own counter cannot be split per report.
            grading: GradingSpend,
        }

        // Only the predicate is needed inside the tasks; capturing the
        // manifest itself would move it out of the enclosing scope.
        let ingesting_run = read_only.is_none();

        let group_futures = prepared.into_iter().map(|pre| {
            async move {
                let conv_key = pre.conv_key.as_str();
                let idxs = pre.idxs.as_slice();
                let cw = pre.cw;
                let mut out = GroupOutcome {
                    conversation_write: None,
                    write_counts: ConversationWriteCounts {
                        latency_ms: cw.latency_ms(),
                        attempted: cw.attempted(),
                        stored: cw.stored(),
                        deduplicated: cw.deduplicated(),
                    },
                    measured: MeasuredRows::default(),
                    skipped_records: Vec::new(),
                    arm_results: BTreeMap::new(),
                    grading: GradingSpend::default(),
                };

                let harness = match pre.access.connect(self.config.endpoint).await {
                    Ok(h) => h,
                    Err(error) if delegated => return Err(EvalError::Harness(error)),
                    Err(e) => {
                        warn!(
                            conversation = %conv_key,
                            error = %e,
                            "read-back reconnect failed; recording every question in this group as failed",
                        );
                        for &idx in idxs {
                            let r = failed_question_result(
                                &instances[idx],
                                format!("read-back reconnect failed: {e}"),
                                false,
                            );
                            progress_ref.advance(&[idx], ProgressState::Reading).await;
                            let record = progress_ref.finish(idx, failed_record(r)).await;
                            out.skipped_records.push((idx, record));
                        }
                        return Ok(out);
                    }
                };

                // ---- MEMORY_LIST verification (opt-in) ----
                if self.config.verify_memory_list {
                    verify_memory_list(&harness, conv_key, cw.stored()).await;
                }

                // ---- per-question retrieval + judging ----
                // `--verify-memory-list` is a list-only diagnostic: it
                // proves the tenant timeline is enumerable and skips the
                // (LLM-judged, paid) per-question pass entirely.
                if !self.config.verify_memory_list {
                    for &idx in idxs {
                        progress_ref.advance(&[idx], ProgressState::Reading).await;
                        let mut control_evidence = None;
                        for &arm in &self.config.arms {
                            let run = read::run_question(
                                self,
                                &harness,
                                &instances[idx],
                                arm,
                                shuffled_index(idx, instances.len()).and_then(|i| instances.get(i)),
                                cw.latency_ms(),
                                cw.attempted(),
                                cw.stored(),
                                cw.deduplicated(),
                                cw.ingest_failed(),
                                full_trace,
                            )
                            .await;
                            // Every arm is graded, so every arm's grading is
                            // billed: counting only the measured arm would
                            // report a fraction of what the run actually spent.
                            out.grading.push(run.judge_tokens());
                            if arm == EvalArm::Measured {
                                let (record, result) = run.into_record_and_result();
                                let record = progress_ref.finish_arm(idx, record, arm).await;
                                out.measured.push(idx, record, result);
                            } else {
                                let result = if Some(arm) == progress_arm {
                                    let (record, result) = run.into_record_and_result();
                                    control_evidence = Some((record, arm));
                                    result
                                } else {
                                    run.into_result()
                                };
                                out.arm_results.entry(arm).or_default().push(result);
                            }
                        }
                        if let Some((record, arm)) = control_evidence {
                            progress_ref.finish_arm(idx, record, arm).await;
                        }
                    }
                }

                // Ledger the conversation's write after retrieval has
                // completed. The graph export is one conversation-wide read,
                // so it runs after the measured ranking and never adds a
                // per-memory round trip.
                if ingesting_run {
                    debug_assert_eq!(
                        READ_PHASE_ORDER,
                        [ReadPhase::MeasuredRetrieval, ReadPhase::GraphCapture]
                    );
                    let graph_capture = if full_trace {
                        Some(capture_conversation_graph(&harness).await)
                    } else {
                        None
                    };
                    let (memory_extractions, extraction_capture_complete, extraction_capture_error) =
                        match graph_capture {
                            Some(capture) => {
                                let complete = capture.is_complete();
                                let (graph, error) = capture.into_graph_and_error();
                                (
                                    vec![MemoryExtraction {
                                        // The export is conversation-wide, not one stored memory.
                                        memory_id: format!("conversation:{conv_key}"), graph,
                                    }], complete, error,
                                )
                            }
                            None => (Vec::new(), false, None),
                        };
                    out.conversation_write = Some(ConversationWrite {
                        conversation_id: conv_key.to_owned(),
                        space_id: uuid::Uuid::from_bytes(harness.space_id())
                            .hyphenated()
                            .to_string(),
                        write_latency_ms: cw.latency_ms(),
                        attempted: cw.attempted(),
                        stored: cw.stored(),
                        deduplicated: cw.deduplicated(),
                        stored_memory_ids: cw
                            .stored_ids()
                            .iter()
                            .map(ToString::to_string)
                            .collect(),
                        memory_extractions,
                        memory_lifecycles: cw
                            .memory_lifecycles()
                            .iter()
                            .map(memory_lifecycle_report)
                            .collect(),
                        completion_observation_incomplete: cw.completion_observation_incomplete(),
                        pending_stage_count: cw
                            .memory_lifecycles()
                            .iter()
                            .map(|lifecycle| lifecycle.pending_stages.len())
                            .sum(),
                        unobserved_pending_stage_count: cw
                            .memory_lifecycles()
                            .iter()
                            .map(|lifecycle| {
                                lifecycle.unobserved_pending_stage_count()
                            })
                            .sum(),
                        ingest_failed: cw.ingest_failed(),
                        extraction_capture_complete,
                        extraction_capture_error,
                    });
                }

                if let Err(error) = harness.close().await {
                    if delegated {
                        return Err(EvalError::Harness(error));
                    }
                    warn!(%error, "harness close failed");
                }
                Ok(out)
            }
        });

        let mut outcomes = futures::stream::iter(group_futures).buffer_unordered(concurrency);
        // Merge as each group finishes, then restore stable conversation and
        // question order before publishing.
        let mut measured = MeasuredRows::default();
        let mut skipped_records = Vec::new();
        let mut arm_results: BTreeMap<EvalArm, Vec<QuestionResult>> = BTreeMap::new();
        let mut grading = GradingSpend::default();
        while let Some(outcome) = outcomes.next().await {
            let o = outcome?;
            if let Some(cwrite) = o.conversation_write {
                conversation_writes.push(cwrite);
            }
            grading.merge(o.grading);
            conversation_write_counts.push(o.write_counts);
            measured.append(o.measured);
            skipped_records.extend(o.skipped_records);
            for (arm, results) in o.arm_results {
                arm_results.entry(arm).or_default().extend(results);
            }
        }
        progress.finish_publication().await;
        conversation_writes.sort_by(|a, b| a.conversation_id.cmp(&b.conversation_id));
        let score_questions = |results: &[QuestionResult]| match &dataset.evidence {
            Some(evidence) => {
                compute_evidence_metrics(results, &conversation_write_counts, evidence)
            }
            None => metrics_for_arm(results, &conversation_write_counts),
        };
        let mut measured_metrics =
            (!measured.is_empty()).then(|| score_questions(measured.results()));
        let mut merged = measured
            .into_rows()
            .chain(skipped_records.into_iter().map(|(idx, record)| {
                let result = record.result.clone();
                (idx, record, result)
            }))
            .collect::<Vec<_>>();
        restore_instance_order(&mut merged, |(idx, _, _)| *idx);
        for (_, record, result) in merged {
            question_records.push(record);
            question_results.push(result);
        }

        // Record how many questions the LLM judge graded with its heuristic
        // fallback, so a run where the judge died partway can never look
        // fully LLM-judged in the saved report.
        meta.judge_heuristic_fallbacks = scoring.judge.heuristic_fallback_count();
        // What grading this report's questions cost, summed from the questions
        // themselves rather than read off the grader.
        //
        // One authority, and the per-question sum is the one that is right per
        // report: a repeated run shares ONE grader across every pass, so
        // `LlmJudge::judge_token_total` is a lifetime total that would bill
        // pass 2 for pass 1's spend. Within a single pass the two figures are
        // the same number — see that method's reconciliation note.
        meta = meta.with_grading_tokens(grading.total()).map_err(|error| {
            EvalError::Pipeline(format!("raw report assembly refused: {error}"))
        })?;

        let mut arm_reports = Vec::new();
        for arm in &self.config.arms {
            let metrics = if *arm == EvalArm::Measured {
                measured_metrics.take()
            } else {
                arm_results
                    .remove(arm)
                    .map(|results| score_questions(&results))
            };
            if let Some(metrics) = metrics {
                arm_reports.push(ArmReport {
                    arm: *arm,
                    metrics,
                    brackets: Vec::new(),
                });
            }
        }
        let metrics = ArmReport::headline(&arm_reports)
            .map_or_else(|| score_questions(&question_results), |a| a.metrics.clone());
        let contract = ContractEvidence::from_results(&question_results, self.config.max_results);
        let expected_ids = instances
            .iter()
            .map(|instance| instance.question_id.clone())
            .collect::<Vec<_>>();
        let completeness = TaskCompleteness::from_observations(
            &expected_ids,
            &question_results,
            IngestObservations::new(ingest_failed_conversations, ingest_failure_cause),
        );
        meta = meta
            .with_execution_evidence(contract, completeness)
            .map_err(|error| {
                EvalError::Pipeline(format!("raw report assembly refused: {error}"))
            })?;
        let floor = arm_reports.iter().find(|a| a.arm == EvalArm::None);
        let ceiling = arm_reports.iter().find(|a| a.arm == EvalArm::Oracle);
        let measured_metrics = arm_reports
            .iter()
            .find(|a| a.arm == EvalArm::Measured)
            .map(|a| &a.metrics);
        let brackets = measured_metrics
            .into_iter()
            .flat_map(|m| m.per_capability.iter())
            .filter_map(|measured| {
                let ceiling_value = ceiling.and_then(|a| {
                    a.metrics
                        .per_capability
                        .iter()
                        .find(|c| c.capability == measured.capability)
                        .and_then(|c| bracket_value(c, self.config.retrieval_only))
                });
                let metric = bracket_metric(measured, self.config.retrieval_only);
                metric?;
                let measured_value = bracket_value(measured, self.config.retrieval_only);
                let floor_value = floor.and_then(|a| {
                    a.metrics
                        .per_capability
                        .iter()
                        .find(|c| c.capability == measured.capability)
                        .and_then(|c| bracket_value(c, self.config.retrieval_only))
                });
                let position = match (floor_value, ceiling_value) {
                    (Some(lo), Some(hi)) if hi > lo => {
                        measured_value.map(|value| ((value - lo) / (hi - lo)).clamp(0.0, 1.0))
                    }
                    (Some(_), Some(_)) => measured_value.map(|_| 0.0),
                    _ => None,
                };
                Some(CapabilityBracket {
                    capability: measured.capability,
                    metric,
                    floor: floor_value,
                    measured: measured_value,
                    ceiling: ceiling_value,
                    at_or_below_floor: measured_value
                        .zip(floor_value)
                        .is_some_and(|(value, lo)| measured_at_or_below_floor(value, lo)),
                    position,
                })
            })
            .collect::<Vec<_>>();
        if let Some(measured) = arm_reports.iter_mut().find(|a| a.arm == EvalArm::Measured) {
            measured.record_capability_brackets(brackets);
        }
        let competitors = (self.competitor_fn)();
        let mut report = BenchmarkReport::build(
            meta,
            metrics,
            competitors.clone(),
            question_results,
            arm_reports,
        )
        .map_err(|error| EvalError::Pipeline(format!("raw report assembly refused: {error}")))?;

        // ---- assemble the exhaustive run report ----
        // Extraction health is a run-level snapshot of cumulative server-wide
        // counters. Delegated runs retain the latest scrape with extraction evidence.
        let extraction = if delegated {
            delegated_extraction
        } else if read_only.is_none() {
            match drain_metrics_addr {
                Some(addr) => PrometheusMetrics::scrape(addr)
                    .await
                    .ok()
                    .map(|m| ExtractionHealth::from_metrics(&m)),
                None => None,
            }
        } else {
            None
        };
        let run_finished = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let run_meta = RunMetadata::from_parts(
            &report.meta,
            &self.config,
            RunMode::from_config(&self.config),
            run_finished,
        );
        let failure_attribution = FailureAttribution::from_records(&question_records);
        let stage_latency_samples: Vec<StageLatencySample> = conversation_writes
            .iter()
            .flat_map(|conversation| {
                conversation.memory_lifecycles.iter().flat_map(|memory| {
                    memory.stages.iter().map(|stage| StageLatencySample {
                        stage: stage.name.clone(),
                        latency_us: stage.latency_us,
                        failed: stage.status == "failed",
                        timed_out: stage.status == "timeout",
                    })
                })
            })
            .collect();
        let stage_latency = aggregate_stage_latency(&stage_latency_samples);
        let write = WriteReport {
            summary: report.metrics.write_quality.clone(),
            conversations: conversation_writes,
            extraction,
            drain,
            stage_latency,
        };
        report = attach_write_evidence(report, &write, persist.as_mut())?;
        let run_report = RunReport::new(
            run_meta,
            write,
            ReadReport {
                per_question: question_records,
                failure_attribution,
            },
            report.metrics.clone(),
            competitors,
        );

        if let (Some(manifest), Some(path)) = (persist, self.config.persist_spaces.as_ref()) {
            let receipt =
                save_space_manifest(&self.manifest_publisher, manifest, path.clone()).await?;
            if !delegated {
                println!(
                    "eval: wrote {} spaces to {} (reuse with BRAIN_EVAL_READ_ONLY_SPACES={})",
                    receipt.spaces(),
                    receipt.path().display(),
                    receipt.path().display()
                );
            }
        }

        Ok((report, run_report))
    }
}

fn ack_completion_gap(lifecycles: &[MemoryWriteLifecycle]) -> Option<DrainBarrierStats> {
    lifecycles
        .iter()
        .any(MemoryWriteLifecycle::has_unobserved_pending_stage)
        .then(DrainBarrierStats::declared_stages_unconfirmed_at_read)
}

fn attach_write_evidence(
    report: BenchmarkReport,
    write: &WriteReport,
    manifest: Option<&mut SpaceManifest>,
) -> Result<BenchmarkReport, EvalError> {
    let report = report
        .with_write_stage_latency(write.stage_latency.clone())
        .and_then(|report| report.with_drain(write.drain.clone()))
        .and_then(|report| report.with_extraction(write.extraction.clone()))
        .map_err(|error| EvalError::Pipeline(format!("raw report assembly refused: {error}")))?;
    if let (Some(manifest), Some(stats)) = (manifest, &write.drain) {
        manifest.record_drain(stats.clone());
    }
    Ok(report)
}

#[cfg(test)]
mod write_evidence_tests {
    use super::*;
    use crate::bench::config::RepeatScope;
    use crate::bench::report::shape::RepetitionBlockReason;
    use crate::client::drain::DrainVerdict;
    use crate::client::harness::MemoryStageCompletion;
    use brain_db_sdk::wire::types::{StageKind, StageOutcome};

    #[test]
    fn ack_gap_requires_an_unconfirmed_declaration() {
        let mut lifecycle = MemoryWriteLifecycle {
            memory_id: 1,
            lsn: 7,
            text_sha256: String::new(),
            issued_at_unix_nanos: 0,
            returned_at_unix_nanos: 0,
            pending_stages: Vec::new(),
            total_latency_us: None,
            stages: Vec::new(),
            observed_completions: Vec::new(),
        };
        assert!(ack_completion_gap(&[]).is_none());
        assert!(ack_completion_gap(std::slice::from_ref(&lifecycle)).is_none());

        lifecycle.pending_stages.push(StageKind::Extractor);
        let read_time = ack_completion_gap(std::slice::from_ref(&lifecycle))
            .expect("unconfirmed Extractor declaration");
        let detailed = assemble::memory_lifecycle_report(&lifecycle);
        assert_eq!(detailed.pending_stages, [StageKind::Extractor]);
        assert!(detailed.observed_completions.is_empty());
        assert!(detailed.fully_written_at_unix_nanos.is_none());

        lifecycle.observed_completions.push(MemoryStageCompletion {
            stage_kind: StageKind::Extractor,
            outcome: StageOutcome::Ok,
            observed_at_unix_nanos: 1,
        });
        assert!(ack_completion_gap(&[lifecycle]).is_none());
        assert_eq!(
            read_time.verdict,
            Some(DrainVerdict::DeclaredStagesUnconfirmedAtRead)
        );
        assert!(!read_time.flushed);
    }

    #[test]
    fn summary_detailed_report_and_manifest_share_unobserved_drain_stats() {
        assert_shared_drain_stats(DrainBarrierStats {
            verdict: Some(DrainVerdict::Unobserved),
            ..DrainBarrierStats::default()
        });
    }

    #[test]
    fn unconfirmed_ack_blocks_fresh_publication_and_preserves_later_extraction_health() {
        assert_shared_drain_stats(DrainBarrierStats::declared_stages_unconfirmed_at_read());
    }

    fn assert_shared_drain_stats(drain: DrainBarrierStats) {
        let verdict = drain.verdict;
        let report = BenchmarkReport::measured_repetition_fixture();
        let mut manifest = SpaceManifest::new_delegated(
            "fixture",
            CorpusFingerprint {
                benchmark: "fixture".into(),
                namespace: "eval".into(),
                dataset_sha256: String::new(),
                dataset_paths: Vec::new(),
                selector: "all".into(),
                instance_count: 1,
                ingest_repetitions: 1,
            },
        )
        .expect("valid delegated namespace");
        let sample = PrometheusMetrics::parse(
            "brain_extractor_tier_runs_total{tier=\"llm\",status=\"ran\"} 7\n",
        );
        let mut extraction = None;
        ExtractionHealth::record_observation(&mut extraction, &sample);
        let write = WriteReport {
            extraction,
            drain: Some(drain),
            ..WriteReport::default()
        };

        let summary = attach_write_evidence(report, &write, Some(&mut manifest))
            .expect("attach write evidence");
        assert!(!summary.meets_publication_bar());
        let repeated = BenchmarkReport::from_repetitions(
            vec![summary.clone(), summary.clone(), summary.clone()],
            0.0,
            RepeatScope::Full,
        )
        .expect("compatible fresh passes");
        let evidence = repeated
            .meta
            .task_completeness
            .repetition_evidence()
            .expect("repetition evidence");
        assert!(evidence.blockers().iter().any(|blocker| {
            matches!(blocker.reason(), RepetitionBlockReason::UnsettledDrain { verdict: recorded }
                if *recorded == verdict)
        }));
        let summary = serde_json::to_value(summary).expect("serialize summary");
        let detailed = serde_json::to_value(write).expect("serialize detailed write evidence");
        let manifest = serde_json::to_value(manifest).expect("serialize manifest");
        assert_eq!(summary["drain"], detailed["drain"]);
        assert_eq!(summary["drain"], manifest["ingest_drain"]);
        assert!(summary["drain"]["extractor_items_written"].is_null());
        assert_eq!(summary["drain"]["flushed"], false);
        assert_eq!(summary["extraction"], detailed["extraction"]);
        assert_eq!(summary["extraction"]["tier_ran_llm"], 7);
        assert!(summary["drain"]["statement_rows_embedded"].is_null());
    }
}

/// The one environment variable that selects the datasets directory. Every
/// entry point resolves it through [`datasets_dir`]; nothing else in the crate
/// reads it, which `exactly_one_place_reads_the_datasets_dir_variable` pins.
pub const DATASETS_DIR_VAR: &str = "BRAIN_EVAL_DATASETS_DIR";

/// The directory a run reads its datasets from, and how it was chosen.
///
/// Carried rather than reduced to a path because the choice is reportable: a
/// benchmark number means nothing without the corpus behind it, and an
/// operator who mistyped the variable, or never set it, has no other way to
/// see which directory answered. Every entry point prints this value.
#[derive(Debug, Clone)]
pub struct DatasetsDir {
    path: PathBuf,
    from_env: bool,
}

impl DatasetsDir {
    /// The directory each loader joins its dataset path onto.
    #[must_use]
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl std::fmt::Display for DatasetsDir {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.from_env {
            write!(f, "{} (from {DATASETS_DIR_VAR})", self.path.display())
        } else {
            write!(
                f,
                "{} (default; {DATASETS_DIR_VAR} unset)",
                self.path.display()
            )
        }
    }
}

/// Resolve the datasets directory: `BRAIN_EVAL_DATASETS_DIR` when it is set to
/// a non-empty value, else `$HOME/brain-eval-datasets`.
///
/// There is one resolution and every entry point uses it. There were four, and
/// two of them disagreed on the same machine: with the variable unset
/// `brain-eval matrix` found a dataset under `$HOME/brain-eval-datasets` while
/// `brain-eval beam` refused outright, and `brain-eval probe <benchmark>`
/// defaulted the directory to the empty string and so looked in the working
/// directory. Refusing protects nothing a default does not: an operator who
/// points the variable at the wrong corpus is never refused either, which is
/// why the resolved directory is printed and its files are hashed into
/// `meta.dataset_bundles` and the corpus fingerprint.
///
/// # Errors
///
/// [`EvalError::DatasetsDirNotSet`] when the variable is unset and no absolute
/// home directory exists to default from — the only case left with no
/// directory to name.
pub fn datasets_dir() -> Result<DatasetsDir, EvalError> {
    resolve_datasets_dir(std::env::var_os(DATASETS_DIR_VAR), std::env::home_dir())
}

/// The resolution itself, over values rather than the process environment, so
/// a test can prove two callers given the same environment resolve the same
/// directory without mutating it for every other test in the binary.
fn resolve_datasets_dir(
    configured: Option<std::ffi::OsString>,
    home: Option<PathBuf>,
) -> Result<DatasetsDir, EvalError> {
    // An empty value is not a directory: it resolves relative to the working
    // directory, which is how `probe` came to read a different corpus than a
    // benchmark run. It reads as unset.
    if let Some(configured) = configured.filter(|value| !value.is_empty()) {
        return Ok(DatasetsDir {
            path: PathBuf::from(configured),
            from_env: true,
        });
    }
    match home {
        Some(home) if home.is_absolute() => Ok(DatasetsDir {
            path: home.join("brain-eval-datasets"),
            from_env: false,
        }),
        _ => Err(EvalError::DatasetsDirNotSet),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadPhase {
    MeasuredRetrieval,
    GraphCapture,
}

const READ_PHASE_ORDER: [ReadPhase; 2] = [ReadPhase::MeasuredRetrieval, ReadPhase::GraphCapture];

/// Whether full-trace stage capture is enabled. An affirmative value opts in;
/// falsey values retain the existing opt-out spelling.
fn full_trace_enabled() -> bool {
    match std::env::var("BRAIN_EVAL_FULL_TRACE") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}

/// Parse an environment variable as a boolean flag. Unset, empty, or any
/// non-affirmative value is `false`; `1`/`true`/`yes`/`on` (case-insensitive)
/// are `true`. Used for opt-out toggles where presence alone must NOT flip
/// the flag — `FLAG=0` and `FLAG=false` keep the default behaviour.
fn env_truthy(var: &str) -> bool {
    std::env::var(var)
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

#[cfg(test)]
mod read_order_tests {
    use super::{ReadPhase, READ_PHASE_ORDER};

    #[test]
    fn measured_retrieval_precedes_graph_capture() {
        assert_eq!(
            READ_PHASE_ORDER,
            [ReadPhase::MeasuredRetrieval, ReadPhase::GraphCapture]
        );
    }
}

#[cfg(test)]
mod datasets_dir_tests {
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};

    use super::{resolve_datasets_dir, PreparedDataset, RunConfig, DATASETS_DIR_VAR};
    use crate::bench::core::benchmark::EvalError;
    use crate::bench::datasets::{dmr::DmrBenchmark, ContentDigest};

    #[test]
    fn locomo_preflight_refuses_malformed_evidence() {
        use crate::bench::datasets::locomo::LocomoBenchmark;

        let root = std::env::temp_dir().join(format!("eval-evidence-{}", uuid::Uuid::now_v7()));
        let path = root.join("locomo/locomo10.json");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(
            &path,
            r#"[{"sample_id":"conv-26","conversation":{"session_1":[{"dia_id":"D1:3","speaker":"Caroline","text":"I went yesterday."}]},"qa":[{"question":"When?","answer":"7 May 2023","category":2,"evidence":42}]}]"#,
        )
        .unwrap();
        let config = RunConfig::default_for("127.0.0.1:9090".parse().unwrap())
            .with_datasets_dir(root.clone());
        let prepared = PreparedDataset::load(&LocomoBenchmark, &config);
        std::fs::remove_dir_all(root).unwrap();

        assert!(matches!(
            prepared,
            Err(EvalError::ParseError { path: source, reason })
                if Path::new(&source) == path && reason.contains("invalid type")
        ));
    }

    #[test]
    fn a_prepared_section_keeps_the_digest_of_the_source_it_parsed() {
        let root = std::env::temp_dir().join(format!("eval-section-{}", uuid::Uuid::now_v7()));
        let path = root.join("dmr/dmr.jsonl");
        let original = b"\n# source\n{\"id\":\"old\",\"question\":\"What?\",\"answer\":\"Old\"}\n";
        let replacement = b"{\"id\":\"new\",\"question\":\"What?\",\"answer\":\"New\"}\n";
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, original).unwrap();
        let mut config = RunConfig::default_for("127.0.0.1:9090".parse().unwrap())
            .with_datasets_dir(root.clone());
        config.max_questions = Some(1);
        let prepared = PreparedDataset::load(&DmrBenchmark, &config).unwrap();
        let pending = path.with_extension("new");
        std::fs::write(&pending, replacement).unwrap();
        std::fs::rename(&pending, &path).unwrap();
        let fresh = PreparedDataset::load(&DmrBenchmark, &config).unwrap();
        std::fs::remove_dir_all(root).unwrap();

        assert_eq!(prepared.instances()[0].question_id, "old");
        assert_eq!(fresh.instances()[0].question_id, "new");
        assert_eq!(prepared.bundles[0].size_bytes, original.len() as u64);
        assert_eq!(
            prepared.bundles[0].sha256,
            ContentDigest::from_bytes(original).into_hex()
        );
        assert_ne!(prepared.bundles[0].sha256, fresh.bundles[0].sha256);
    }

    /// With the variable unset, a dataset benchmark refused with
    /// `DatasetsDirNotSet` while `brain-eval matrix` read
    /// `$HOME/brain-eval-datasets` and `brain-eval probe <benchmark>` read the
    /// working directory — three answers on one machine, in one shell, against
    /// one set of files.
    ///
    /// There is one resolution now, so proving the entry points agree is
    /// proving they hand it the same environment and get the same directory
    /// back. `exactly_one_place_reads_the_datasets_dir_variable` holds the
    /// other half: that no entry point resolves it anywhere else.
    #[test]
    fn unset_resolves_to_the_home_default_instead_of_refusing() {
        let home = PathBuf::from("/home/operator");
        let resolved = resolve_datasets_dir(None, Some(home.clone()))
            .expect("an absolute home directory yields a default");
        assert_eq!(resolved.path(), home.join("brain-eval-datasets"));
        assert!(resolved.path().is_absolute());
        assert!(!resolved
            .path()
            .components()
            .any(|component| component == std::path::Component::Normal("~".as_ref())));
        // The operator can see which directory answered, and that nothing
        // selected it.
        let shown = resolved.to_string();
        assert!(
            shown.contains("/home/operator/brain-eval-datasets")
                && shown.contains(DATASETS_DIR_VAR)
                && shown.contains("unset"),
            "the resolved directory and its provenance must both be printable, got {shown:?}",
        );
    }

    #[test]
    fn an_explicit_value_wins_and_is_reported_as_explicit() {
        let resolved = resolve_datasets_dir(
            Some(OsString::from("/srv/corpora")),
            Some(PathBuf::from("/home/operator")),
        )
        .expect("an explicit value always resolves");
        assert_eq!(resolved.path(), Path::new("/srv/corpora"));
        let shown = resolved.to_string();
        assert!(
            shown.contains("/srv/corpora") && shown.contains(&format!("from {DATASETS_DIR_VAR}")),
            "an explicit directory must be reported as explicit, got {shown:?}",
        );
    }

    /// An empty value resolved relative to the working directory, which is
    /// what made `probe` read a different corpus than a benchmark run against
    /// the same files. It reads as unset.
    #[test]
    fn an_empty_value_reads_as_unset() {
        let resolved =
            resolve_datasets_dir(Some(OsString::new()), Some(PathBuf::from("/home/operator")))
                .expect("an empty value falls back to the default");
        assert_eq!(
            resolved.path(),
            Path::new("/home/operator/brain-eval-datasets")
        );
    }

    /// The one case left with no directory to name: nothing configured and no
    /// absolute home to default from.
    #[test]
    fn no_value_and_no_absolute_home_refuses() {
        for home in [None, Some(PathBuf::from("relative/home"))] {
            let error =
                resolve_datasets_dir(None, home.clone()).expect_err("no directory can be resolved");
            assert!(
                matches!(error, EvalError::DatasetsDirNotSet),
                "home {home:?} must refuse with DatasetsDirNotSet, got {error:?}",
            );
        }
    }

    /// Every entry point — `EvalRunner::run`, `brain-eval matrix`,
    /// `brain-eval probe <benchmark>` and each dataset benchmark — must reach
    /// the datasets directory through [`super::datasets_dir`]. Four separate
    /// readers of the variable is what let two of them disagree, and a fifth
    /// added later would not show up in any behavioural test, because each
    /// reader is correct in isolation. So this asserts the variable is named in
    /// exactly one place in the crate: the constant the resolver reads.
    #[test]
    fn exactly_one_place_reads_the_datasets_dir_variable() {
        let quoted = format!("\"{DATASETS_DIR_VAR}\"");
        let mut found: Vec<String> = Vec::new();
        let mut stack = vec![PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src")];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).expect("the crate's src tree is readable") {
                let path = entry.expect("a readable directory entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|ext| ext == "rs") {
                    let text = std::fs::read_to_string(&path).expect("a readable source file");
                    for _ in text.matches(quoted.as_str()) {
                        found.push(path.display().to_string());
                    }
                }
            }
        }
        found.sort();
        assert_eq!(
            found.len(),
            1,
            "{DATASETS_DIR_VAR} must be named once, by the constant the single resolver reads; \
             a second reader is a second resolution that can disagree with this one. Found in: \
             {found:?}",
        );
        assert!(
            found[0].ends_with(
                Path::new("bench")
                    .join("runner")
                    .join("mod.rs")
                    .to_str()
                    .expect("a utf-8 path")
            ),
            "the single reader must be the resolver in bench::runner, found {found:?}",
        );
    }
}
