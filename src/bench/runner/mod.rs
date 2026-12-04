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
mod progress;
mod provision;
mod selection;

use manifest_publication::ManifestPublisher;
mod read;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use tracing::warn;

use self::assemble::{
    bracket_metric, bracket_value, file_bundles, generated_bundle, incomplete_derivation_counts,
    memory_lifecycle_report, metrics_for_arm, question_counts, restore_instance_order,
    write_reports,
};
use self::capture::capture_conversation_graph;
use self::guards::guard_repetitions;
use self::ingest::{
    failed_question_result, failed_record, ingest_sessions, record_failed, ConvWrite,
};
use self::progress::IncrementalTracker;
use self::provision::{
    ensure_namespace_credential, load_space_manifest, mint_or_cached,
    missing_llm_credential_message, save_space_manifest,
};
use self::read::{shuffled_index, verify_memory_list, GradingSpend};
use self::selection::SelectedInstances;
use crate::bench::config::{
    pipeline_code_provenance, EvalArm, IngestWaitMode, RepeatScope, RunConfig,
};
use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::{EvalInstance, QuestionType};
use crate::bench::core::outcome::{JudgeResult, QuestionResult, SupportGrade};
use crate::bench::report::baselines::CompetitorBaselines;
use crate::bench::report::run_report::{
    ConversationWrite, DrainBarrierStats, ExtractionHealth, FailureAttribution, MemoryExtraction,
    QuestionRecord, ReadReport, RunMetadata, RunMode, RunReport, WriteReport,
};
use crate::bench::report::shape::{
    measured_at_or_below_floor, ArmReport, BenchmarkMeta, BenchmarkReport, BenchmarkSeries,
    CapabilityBracket, ContractEvidence, DatasetBundle, DerivationObservations, IngestObservations,
    TaskCompleteness,
};
use crate::bench::score::metrics::{compute_full_metrics, ConversationWriteCounts};
use crate::bench::score::stats::{aggregate_stage_latency, StageLatencySample};
use crate::bench::space_manifest::{
    ConversationIngest, CorpusFingerprint, CorpusSelector, SpaceManifest,
};
use crate::bench::synthesize::{synthesize_answer, SynthOutput};
use crate::client::drain::{drain_write_path_declared, merge_declared_stages, DeclaredStageLedger};
use crate::client::harness::{BrainEvalHarness, RecallOutcome};
use crate::client::metrics::PrometheusMetrics;
use brain_db_sdk::wire::types::WaitMode;

use crate::bench::Judge;

/// Validated dataset section shared by preflight and every repetition.
pub struct PreparedDataset {
    benchmark_id: &'static str,
    selection_identity: String,
    datasets_path: Option<PathBuf>,
    selected: SelectedInstances,
    bundles: Vec<DatasetBundle>,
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
        Ok(Self {
            benchmark_id: benchmark.id(),
            selection_identity: selection.section_identity(),
            datasets_path,
            selected,
            bundles,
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
struct SynthSlot {
    #[cfg(feature = "live-llm")]
    synth: Option<crate::bench::synthesize::LlmSynthesizer>,
}

impl SynthSlot {
    fn from_env() -> Self {
        Self {
            #[cfg(feature = "live-llm")]
            synth: crate::bench::synthesize::LlmSynthesizer::from_env(),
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

/// Drives a benchmark to completion and produces a [`BenchmarkReport`].
pub struct EvalRunner {
    config: RunConfig,
    competitor_fn: CompetitorBaselines,
    judge: Judge,
    synth: SynthSlot,
    manifest_publisher: ManifestPublisher,
}

impl EvalRunner {
    /// New runner with explicit config and competitor table.
    #[must_use]
    pub fn new(config: RunConfig, competitor_fn: CompetitorBaselines) -> Self {
        Self::with_manifest_publisher(config, competitor_fn, ManifestPublisher::new())
    }

    fn with_manifest_publisher(
        config: RunConfig,
        competitor_fn: CompetitorBaselines,
        manifest_publisher: ManifestPublisher,
    ) -> Self {
        Self {
            config,
            competitor_fn,
            judge: Judge::from_env(),
            synth: SynthSlot::from_env(),
            manifest_publisher,
        }
    }

    /// Compose an answer from a RECALL outcome.
    async fn synth_answer(&self, instance: &EvalInstance, outcome: &RecallOutcome) -> SynthOutput {
        let cap = self.config.max_results as usize;
        self.synth
            .synthesize(&instance.question, outcome, instance.question_type, cap)
            .await
    }

    /// Score one answer.
    async fn judge_answer(&self, instance: &EvalInstance, system_answer: &str) -> JudgeResult {
        self.judge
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
        self.judge
            .grade_support(&instance.question, &instance.answer, retrieved)
            .await
    }

    /// Run `benchmark` end-to-end. The report is written to
    /// `config.output_dir/<benchmark_id>-<ts>.{json,txt}` and also
    /// returned.
    ///
    /// # Errors
    ///
    /// - [`EvalError::DatasetsDirNotSet`] when `BRAIN_EVAL_DATASETS_DIR`
    ///   is not set and no absolute home directory exists to default from.
    /// - [`EvalError::DatasetNotFound`] / [`EvalError::ParseError`]
    ///   from the benchmark's `load`.
    /// - [`EvalError::Harness`] for SDK / network errors that prevent
    ///   the run from making progress at all.
    pub async fn run(&self, benchmark: &dyn Benchmark) -> Result<BenchmarkReport, EvalError> {
        guard_repetitions(&self.config)?;
        let dataset = PreparedDataset::load(benchmark, &self.config)?;
        self.run_prepared(benchmark, &dataset).await
    }

    /// Run the section resolved during preflight.
    pub async fn run_prepared(
        &self,
        benchmark: &dyn Benchmark,
        dataset: &PreparedDataset,
    ) -> Result<BenchmarkReport, EvalError> {
        guard_repetitions(&self.config)?;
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
        if self.config.repetitions <= 1 {
            let (report, run_report) = self.run_once(benchmark, dataset).await?;
            write_reports(self, &report, &run_report)
                .map_err(|e| EvalError::Pipeline(format!("report write failed: {e}")))?;
            println!(
                "{}",
                crate::bench::report::format::text::TextReporter::capability_block(&report)
            );
            return Ok(report);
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

                if reuse.is_none() {
                    let ingest_config = self.config.for_ingest_subrun(&manifest_path);
                    let ingest_runner = Self::with_manifest_publisher(
                        ingest_config,
                        self.competitor_fn,
                        self.manifest_publisher.clone(),
                    );
                    let (report, run_report) = ingest_runner.run_once(benchmark, dataset).await?;
                    reports.push(report);
                    first = Some(run_report);
                }

                while reports.len() < self.config.repetitions {
                    let read_config = self.config.for_read_subrun(&manifest_path);
                    let read_runner = Self::with_manifest_publisher(
                        read_config,
                        self.competitor_fn,
                        self.manifest_publisher.clone(),
                    );
                    let (read_report, read_run_report) =
                        read_runner.run_once(benchmark, dataset).await?;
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
                for _ in 0..self.config.repetitions {
                    let full_config = self.config.for_full_subrun();
                    let full_runner = Self::with_manifest_publisher(
                        full_config,
                        self.competitor_fn,
                        self.manifest_publisher.clone(),
                    );
                    let (full_report, full_run_report) =
                        full_runner.run_once(benchmark, dataset).await?;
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
        write_reports(self, &report, &run_report)
            .map_err(|e| EvalError::Pipeline(format!("report write failed: {e}")))?;
        println!(
            "{}",
            crate::bench::report::format::text::TextReporter::capability_block(&report)
        );
        Ok(report)
    }

    async fn run_once(
        &self,
        benchmark: &dyn Benchmark,
        dataset: &PreparedDataset,
    ) -> Result<(BenchmarkReport, RunReport), EvalError> {
        let instances = dataset.instances();
        let groups = &dataset.selected.groups;
        let concurrency = dataset.concurrency(self.config.concurrency);

        // Reflects the judge that actually ran, not just the feature —
        // `live-llm` with no API key still scores on the heuristic.
        let judge_type = self.judge.describe();
        let mut meta = BenchmarkMeta::new(
            benchmark.id(),
            benchmark.display_name(),
            benchmark.url(),
            &judge_type,
            instances.len(),
        )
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
        .with_ingest_wait(self.config.ingest_wait)
        .map_err(|error| EvalError::Pipeline(format!("raw report assembly refused: {error}")))?
        .with_corpus_provenance(
            pipeline_code_provenance(),
            question_counts(instances, benchmark),
            dataset.bundles.clone(),
        )
        .map_err(|error| EvalError::Pipeline(format!("raw report assembly refused: {error}")))?;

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
        // The most recent drain plateau — extraction counters are cumulative
        // and server-wide, so the last conversation's plateau is the most
        // complete snapshot for the run.
        let mut last_drain: Option<DrainBarrierStats> = None;
        // What this run's writes declared outstanding at ENCODE and how much
        // of it the completion stream reported, accumulated over every
        // conversation. This is the only evidence keyed to the memories this
        // run wrote; the drain barrier's other inputs are server-wide.
        let mut declared_stages = Some(DeclaredStageLedger::default());

        // What phase 1 (connect + ingest) hands to phase 2 (read back and
        // judge). The connection is deliberately NOT carried: phase 2
        // reconnects on the cached token, so a run of N conversations never
        // holds N sockets at once.
        struct Prepared {
            conv_key: String,
            idxs: Vec<usize>,
            space_id: [u8; 16],
            cw: ConvWrite,
        }
        let mut prepared: Vec<Prepared> = Vec::with_capacity(groups.len());
        // Whether any conversation actually wrote. A read-only run ingests
        // nothing, so it has no write-side extraction health to scrape.
        let mut ingested_any = false;

        // Incremental tracking: append each result to a JSONL sidecar and
        // print a running tally as we go, so an interrupted or crashed run
        // still leaves partial metrics on disk instead of nothing.
        if let Err(e) = std::fs::create_dir_all(&self.config.output_dir) {
            warn!(error = %e, "could not create output dir; incremental results disabled");
        }
        let mut tracker = IncrementalTracker::new(&self.config.output_dir, &meta);
        println!(
            "eval: {} questions; streaming partial results to {}",
            tracker.total(),
            tracker.path().display()
        );

        // Read-only mode: reconnect to the spaces a prior `--persist-spaces`
        // run recorded and SKIP ingest entirely, so the read path can be
        // re-measured against the already-populated store with no write cost.
        let (read_only, persist_corpus) =
            match (&self.config.read_only_spaces, &self.config.persist_spaces) {
                (Some(path), persist_path) => {
                    let persist_corpus = persist_path.as_ref().map(|_| corpus.clone());
                    let m =
                        load_space_manifest(&self.manifest_publisher, path.clone(), corpus).await?;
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
                        warn!(manifest = %path.display(), caveat = %caveat, "reused corpus caveat");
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
        let mut persist = persist_corpus
            .map(|corpus| SpaceManifest::new(self.config.endpoint.to_string(), corpus));

        // One minter for the whole run; mint a data-plane key per space and
        // cache it so a reconnect of the same space reuses its token rather
        // than minting a fresh one each time.
        let minter = self.config.key_minter();
        // Preflight: prove the admin plane can mint BEFORE iterating
        // conversations. Without this, a misconfigured admin plane (missing
        // BRAIN_EVAL_ADMIN_SECRET, wrong admin port, unreachable server) makes
        // every per-conversation mint fail and the run silently records all
        // questions as "failed" with no obvious cause. Fail fast with one clear
        // error instead. The throwaway key lands in the eval namespace and is
        // harmless. The docker-boot harness configures the admin plane itself.
        if let Err(e) = minter.mint(brain_db_sdk::new_id()).await {
            return Err(EvalError::Pipeline(format!(
                "preflight: cannot mint data-plane keys via the admin plane — {e}. \
                 The docker-boot harness sets the admin secret automatically; for an \
                 external server set BRAIN_EVAL_ADMIN_SECRET (and BRAIN_EVAL_ADMIN_PORT \
                 if the admin listener is not on 9092)."
            )));
        }
        let mut tokens: BTreeMap<[u8; 16], String> = BTreeMap::new();

        // Full-trace capture (opt-in): per-read plan trace + graph and
        // per-stored-memory extraction. Each adds server round-trips, so a
        // large run can opt out with `BRAIN_EVAL_FULL_TRACE=0`. Read-only runs
        // still capture reads; only the write-side capture is skipped there.
        let full_trace = full_trace_enabled();
        if !full_trace {
            println!("eval: BRAIN_EVAL_FULL_TRACE off — skipping per-read trace/graph capture");
        }

        // Extraction-health metrics endpoint — identical for every
        // conversation, `None` when health polling is opted out. Reused after
        // reads to record run-level extraction health.
        let drain_metrics_addr = (self.config.requires_write_drain()
            || !env_truthy("BRAIN_EVAL_NO_DRAIN"))
        .then(|| self.config.drain_metrics());

        // ---- phase 0: resolve each conversation's space + token ----
        //
        // Minting is an admin-plane round-trip and it mutates the shared
        // token cache, so it happens once, serially, before any concurrent
        // work. That leaves the concurrent phase with nothing shared to
        // contend on and makes phase 2's reconnect a pure cache hit.
        struct Planned {
            conv_key: String,
            idxs: Vec<usize>,
            /// `None` when this conversation cannot be run at all (read-only
            /// with no recorded space, or minting failed); `reason` says why.
            space: Option<([u8; 16], String)>,
            reason: String,
        }
        let mut planned: Vec<Planned> = Vec::with_capacity(groups.len());
        for (conv_key, idxs) in groups {
            let (space_id, why) = if let Some(manifest) = &read_only {
                match manifest.space_for(conv_key) {
                    Some(space) => (Some(space), String::new()),
                    None => {
                        warn!(
                            conversation = %conv_key,
                            "read-only: no space recorded for this conversation; recording its questions as failed",
                        );
                        (
                            None,
                            "read-only: no persisted space for conversation".to_owned(),
                        )
                    }
                }
            } else {
                (Some(brain_db_sdk::new_id()), String::new())
            };

            let space = match space_id {
                None => None,
                Some(id) => match mint_or_cached(&minter, &mut tokens, id).await {
                    Ok(token) => {
                        // Record the space so a later read-only run can reuse it.
                        if read_only.is_none() {
                            if let Some(pp) = persist.as_mut() {
                                pp.record(conv_key, id);
                            }
                        }
                        Some((id, token))
                    }
                    Err(e) => {
                        warn!(conversation = %conv_key, error = %e, "key mint failed");
                        None
                    }
                },
            };
            let reason = if space.is_none() && why.is_empty() {
                "data-plane key mint failed".to_owned()
            } else {
                why
            };
            planned.push(Planned {
                conv_key: conv_key.clone(),
                idxs: idxs.clone(),
                space,
                reason,
            });
        }

        // Provision the namespace once, before any conversation can attempt
        // ENCODE. The first authenticated connection is enough because the
        // credential belongs to the namespace, not to an individual space.
        let endpoint = self.config.endpoint;
        if read_only.is_none() {
            if let Some((space_id, token)) = planned.iter().find_map(|p| p.space.clone()) {
                let harness = BrainEvalHarness::connect_with_token(endpoint, space_id, token)
                    .await
                    .map_err(EvalError::Harness)?;
                let provisioned =
                    ensure_namespace_credential(&harness, &self.config.namespace).await;
                if let Err(e) = harness.close().await {
                    warn!(error = %e, "credential preflight connection close failed; continuing");
                }
                provisioned?;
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
        struct IngestOutcome {
            conv_key: String,
            idxs: Vec<usize>,
            space_id: Option<[u8; 16]>,
            cw: ConvWrite,
            /// Set when the conversation could not be established at all.
            failure: Option<String>,
            /// Set when Brain cannot write any conversation in this run.
            missing_llm_credential: bool,
            server_version: Option<String>,
        }

        let is_read_only = read_only.is_some();

        // Borrow, don't move: the instance list outlives every phase and is
        // read again by phase 2 and the report.
        let ingest_futures = planned.into_iter().map(|pl| async move {
            let Some((space_id, token)) = pl.space else {
                return IngestOutcome {
                    conv_key: pl.conv_key,
                    idxs: pl.idxs,
                    space_id: None,
                    cw: ConvWrite::skipped(),
                    failure: Some(pl.reason),
                    missing_llm_credential: false,
                    server_version: None,
                };
            };

            let harness = match BrainEvalHarness::connect_with_token(endpoint, space_id, token)
                .await
            {
                Ok(h) => h,
                Err(e) => {
                    warn!(
                        conversation = %pl.conv_key,
                        error = %e,
                        "harness connect failed; recording every question in this group as failed",
                    );
                    return IngestOutcome {
                        conv_key: pl.conv_key,
                        idxs: pl.idxs,
                        space_id: None,
                        cw: ConvWrite::skipped(),
                        failure: Some(format!("connect failed: {e}")),
                        missing_llm_credential: false,
                        server_version: None,
                    };
                }
            };

            // A read-only reconnect performed no write: there is no ingest
            // completion policy to apply.
            let (cw, missing_llm_credential) = if is_read_only {
                (ConvWrite::skipped(), false)
            } else {
                let ingest = ingest_sessions(
                    &harness,
                    &instances[pl.idxs[0]],
                    match self.config.ingest_wait {
                        IngestWaitMode::Derived => WaitMode::Derived,
                        IngestWaitMode::Ack => WaitMode::Ack,
                    },
                )
                .await;
                let missing = ingest.missing_llm_credential();
                (ConvWrite::from_ingest(ingest), missing)
            };
            let server_version = Some(harness.server_id().to_owned());

            // Release the socket before phase 2. Phase 2 reconnects on the
            // cached token, so this costs a handshake rather than an admin
            // mint — and it keeps a run of N conversations from holding N
            // sockets at once, which on a 500-question benchmark is the
            // difference between working and exhausting the client's
            // file-descriptor limit.
            if let Err(e) = harness.close().await {
                warn!(error = %e, "harness close failed; continuing");
            }

            IngestOutcome {
                conv_key: pl.conv_key,
                idxs: pl.idxs,
                space_id: Some(space_id),
                cw,
                failure: None,
                missing_llm_credential,
                server_version,
            }
        });

        use futures::StreamExt as _;
        let mut ingest_stream = futures::stream::iter(ingest_futures).buffer_unordered(concurrency);
        let mut ingest_outcomes = Vec::new();
        while let Some(outcome) = ingest_stream.next().await {
            if outcome.missing_llm_credential {
                return Err(EvalError::NotAResult(missing_llm_credential_message(
                    &self.config.namespace,
                )));
            }
            ingest_outcomes.push(outcome);
        }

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
            declared_stages = merge_declared_stages(declared_stages, o.cw.take_declared_stages());
            match (o.space_id, o.failure) {
                (Some(space_id), None) => {
                    if !is_read_only {
                        ingested_any = true;
                    }
                    prepared.push(Prepared {
                        conv_key: o.conv_key,
                        idxs: o.idxs,
                        space_id,
                        cw: o.cw,
                    });
                }
                (_, failure) => {
                    if !is_read_only {
                        ingest_failed_conversations += 1;
                        if ingest_failure_cause.is_none() {
                            ingest_failure_cause = failure.clone();
                        }
                    }
                    let reason = failure.unwrap_or_else(|| "conversation unavailable".to_owned());
                    for &idx in &o.idxs {
                        let r = failed_question_result(
                            &instances[idx],
                            reason.clone(),
                            /* ingest_failed = */ true,
                        );
                        record_failed(
                            &mut tracker,
                            &mut question_results,
                            &mut question_records,
                            r,
                        );
                    }
                }
            }
        }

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
            /// Measured records in the same order as the measured arm's summaries.
            measured_records: Vec<(usize, QuestionRecord)>,
            /// Connection failures before retrieval are only in the run ledger.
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
        let token_for = |space: [u8; 16]| tokens.get(&space).cloned();

        let group_futures = prepared.into_iter().map(|pre| {
            let space_id = pre.space_id;
            let cached = token_for(space_id);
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
                    measured_records: Vec::new(),
                    skipped_records: Vec::new(),
                    arm_results: BTreeMap::new(),
                    grading: GradingSpend::default(),
                };

                // Phase 1 cached this space's token, so the reconnect is a
                // handshake with no admin round-trip. A missing token means
                // phase 1 never got this far, which is already recorded.
                let Some(token) = cached else {
                    for &idx in idxs {
                        let r = failed_question_result(
                            &instances[idx],
                            "read-back: no cached data-plane token".to_owned(),
                            /* ingest_failed = */ false,
                        );
                        out.skipped_records.push((idx, failed_record(r)));
                    }
                    return out;
                };

                let harness = match BrainEvalHarness::connect_with_token(
                    self.config.endpoint,
                    space_id,
                    token,
                )
                .await
                {
                    Ok(h) => h,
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
                            out.skipped_records.push((idx, failed_record(r)));
                        }
                        return out;
                    }
                };

                // ---- MEMORY_LIST verification (opt-in) ----
                if self.config.verify_memory_list {
                    verify_memory_list(harness.client(), conv_key, cw.stored()).await;
                }

                // ---- per-question retrieval + judging ----
                // `--verify-memory-list` is a list-only diagnostic: it
                // proves the tenant timeline is enumerable and skips the
                // (LLM-judged, paid) per-question pass entirely.
                if !self.config.verify_memory_list {
                    for &idx in idxs {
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
                            let result = if arm == EvalArm::Measured {
                                let (record, result) = run.into_record_and_result();
                                out.measured_records.push((idx, record));
                                result
                            } else {
                                run.into_result()
                            };
                            out.arm_results.entry(arm).or_default().push(result);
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

                if let Err(e) = harness.close().await {
                    warn!(error = %e, "harness close failed; continuing");
                }
                out
            }
        });

        let mut outcomes = futures::stream::iter(group_futures).buffer_unordered(concurrency);
        // Merge as each group finishes, then restore stable conversation and
        // question order before publishing.
        let mut measured_records = Vec::new();
        let mut skipped_records = Vec::new();
        let mut arm_results: BTreeMap<EvalArm, Vec<QuestionResult>> = BTreeMap::new();
        let mut grading = GradingSpend::default();
        while let Some(o) = outcomes.next().await {
            if let Some(cwrite) = o.conversation_write {
                conversation_writes.push(cwrite);
            }
            grading.merge(o.grading);
            conversation_write_counts.push(o.write_counts);
            measured_records.extend(o.measured_records);
            skipped_records.extend(o.skipped_records);
            for (arm, results) in o.arm_results {
                arm_results.entry(arm).or_default().extend(results);
            }
        }
        conversation_writes.sort_by(|a, b| a.conversation_id.cmp(&b.conversation_id));
        let measured = arm_results.remove(&EvalArm::Measured).unwrap_or_default();
        let mut measured_metrics =
            (!measured.is_empty()).then(|| metrics_for_arm(&measured, &conversation_write_counts));
        debug_assert_eq!(measured_records.len(), measured.len());
        let mut merged = measured_records
            .into_iter()
            .zip(measured)
            .map(|((idx, record), result)| (idx, record, result))
            .chain(skipped_records.into_iter().map(|(idx, record)| {
                let result = record.result.clone();
                (idx, record, result)
            }))
            .collect::<Vec<_>>();
        restore_instance_order(&mut merged, |(idx, _, _)| *idx);
        for (_, record, result) in merged {
            tracker.record(&result);
            question_records.push(record);
            question_results.push(result);
        }

        // This scrape remains a secondary extraction-health signal. Derived
        // ENCODE waits already make benchmark reads safe; the metrics plateau
        // is recorded after reads so it cannot gate or change retrieval.
        if ingested_any {
            if let Some(addr) = drain_metrics_addr {
                // The full outcome, not just `flushed`: a wait that stopped
                // because the metrics endpoint never answered and one that
                // stopped with the queues full are the same boolean and
                // different problems, and only the verdict says which.
                //
                // The ledger is what lets the verdict speak about THIS run's
                // writes: a stage one of them declared and never reported
                // refuses settlement no matter what the server-wide gauge
                // says, because an empty queue then means the work was
                // dropped rather than done.
                let out =
                    drain_write_path_declared(addr, "all-conversations", declared_stages.as_ref())
                        .await;
                if !out.settled() {
                    println!(
                        "eval: write-path drain did not settle — {} (waited {} ms){}",
                        out.verdict.as_str(),
                        out.waited_ms,
                        out.pending_at_end
                            .map(|p| format!("; {p} item(s) still queued"))
                            .unwrap_or_default()
                    );
                }
                // Before the save, so the corpus carries its own verdict: a
                // read-only run off this manifest records `write.drain =
                // null` and has no other way to learn that the ingest behind
                // its numbers never settled.
                if let Some(pp) = persist.as_mut() {
                    pp.record_drain(out.stats.clone());
                }
                last_drain = Some(out.stats);
            }
        }

        // Publish the complete snapshot off the async worker. Success confirms
        // durability; failure can leave a new snapshot visible after rename.
        if let (Some(manifest), Some(path)) = (persist.take(), self.config.persist_spaces.as_ref())
        {
            let receipt =
                save_space_manifest(&self.manifest_publisher, manifest, path.clone()).await?;
            println!(
                "eval: wrote {} spaces to {} (reuse with BRAIN_EVAL_READ_ONLY_SPACES={})",
                receipt.spaces(),
                receipt.path().display(),
                receipt.path().display()
            );
        }

        // Record how many questions the LLM judge graded with its heuristic
        // fallback, so a run where the judge died partway can never look
        // fully LLM-judged in the saved report.
        meta.judge_heuristic_fallbacks = self.judge.heuristic_fallback_count();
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
                    .map(|results| metrics_for_arm(&results, &conversation_write_counts))
            };
            if let Some(metrics) = metrics {
                arm_reports.push(ArmReport {
                    arm: *arm,
                    metrics,
                    brackets: Vec::new(),
                });
            }
        }
        let metrics = ArmReport::headline(&arm_reports).map_or_else(
            || compute_full_metrics(&question_results, &conversation_write_counts),
            |a| a.metrics.clone(),
        );
        let contract = ContractEvidence::from_results(&question_results, self.config.max_results);
        let expected_ids = instances
            .iter()
            .map(|instance| instance.question_id.clone())
            .collect::<Vec<_>>();
        let derivation = incomplete_derivation_counts(&conversation_writes);
        let completeness = TaskCompleteness::from_observations(
            &expected_ids,
            &question_results,
            IngestObservations::new(ingest_failed_conversations, ingest_failure_cause),
            DerivationObservations::new(
                derivation.failed(),
                derivation.timed_out(),
                derivation.unobserved(),
            )
            .map_err(|error| {
                EvalError::Pipeline(format!("derivation observations refused: {error}"))
            })?,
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
        // Extraction health is a single run-level snapshot: the extractor
        // counters are cumulative and server-wide, so one scrape after the
        // run's reads is the most complete reading. Only on an ingesting run
        // with a reachable metrics endpoint.
        let extraction = if read_only.is_none() {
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
        // Carry the two write-path caveats into the summary report as well as
        // the sidecar. An unsettled drain or a non-zero `dropped` bounds every
        // accuracy figure the text report prints, and a reader of the summary
        // should not have to open the run JSON to learn that.
        report = report
            .with_write_stage_latency(stage_latency.clone())
            .map_err(|error| EvalError::Pipeline(format!("raw report assembly refused: {error}")))?
            .with_drain(last_drain.clone())
            .map_err(|error| EvalError::Pipeline(format!("raw report assembly refused: {error}")))?
            .with_extraction(extraction.clone())
            .map_err(|error| {
                EvalError::Pipeline(format!("raw report assembly refused: {error}"))
            })?;
        let run_report = RunReport::new(
            run_meta,
            WriteReport {
                summary: report.metrics.write_quality.clone(),
                conversations: conversation_writes,
                extraction,
                drain: last_drain,
                stage_latency,
            },
            ReadReport {
                per_question: question_records,
                failure_attribution,
            },
            report.metrics.clone(),
            competitors,
        );

        Ok((report, run_report))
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
