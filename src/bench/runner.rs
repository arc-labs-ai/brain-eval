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

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use tracing::{info, warn};

use crate::bench::config::{
    pipeline_code_provenance, EvalArm, IngestWaitMode, RepeatScope, ReporterKind, RunConfig,
};
use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::{EvalInstance, QuestionType};
use crate::bench::core::outcome::{AnswerKind, JudgeResult, QuestionResult, Verdict};
use crate::bench::report::baselines::CompetitorBaselines;
use crate::bench::report::format::{
    html::HtmlReporter, json::JsonReporter, run_json::JsonRunReporter, text::TextReporter, Reporter,
};
use crate::bench::report::run_report::{
    ConversationWrite, DrainBarrierStats, ExtractionHealth, FailStage, FailureAttribution,
    GraphEntityView, GraphRelationView, GraphStatementView, MemoryExtraction, MemoryGraph,
    MemoryLifecycle, MemoryLifecycleStage, PlanTrace, QuestionRecord, ReadReport, RetrievedMemory,
    RunMetadata, RunMode, RunReport, WriteReport,
};
use crate::bench::report::shape::{
    measured_at_or_below_floor, task_completeness, top_k_violation, ArmReport, BenchmarkMeta,
    BenchmarkReport, CapabilityBracket, CapabilityBracketMetric, DatasetBundle, QuestionCounts,
};
use crate::bench::report::stability::build_stability_report;
use crate::bench::score::metrics::{compute_full_metrics, ConversationWriteCounts};
use crate::bench::score::stats::{aggregate_stage_latency, StageLatencySample};
use crate::bench::space_manifest::SpaceManifest;
use crate::bench::synthesize::synthesize_answer;
use crate::client::auth::KeyMinter;
use crate::client::drain::wait_for_write_flush;
use crate::client::harness::{BrainEvalHarness, HarnessError, RecallOutcome};
use crate::client::metrics::PrometheusMetrics;
use brain_db_sdk::wire::types::{
    AnswerKindWire, ErrorCodeWire, GraphEdge, GraphFetchRequest, GraphFetchResponseFrame,
    GraphNode, LlmCredentialGetRequest, LlmCredentialPutRequest, LlmCredentialVerifyRequest,
    MemoryListDirWire, MemoryListRequest, MemoryListSortWire, MemoryListTimeAxisWire, QueryRequest,
    QueryTraceRequest, RetrieverSelectionWire, StageKind, StageOutcome, VerifyOutcome, WaitMode,
    WireMemoryId,
};
use brain_db_sdk::BrainError;
use brain_db_sdk::RecallBuilder;

use crate::bench::score::judge::Judge;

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
    ) -> String {
        #[cfg(feature = "live-llm")]
        if let Some(synth) = &self.synth {
            return synth
                .synthesize(question, outcome, qtype, episodic_cap)
                .await;
        }
        synthesize_answer(question, outcome, qtype, episodic_cap)
    }
}

/// Drives a benchmark to completion and produces a [`BenchmarkReport`].
pub struct EvalRunner {
    config: RunConfig,
    competitor_fn: CompetitorBaselines,
    judge: Judge,
    synth: SynthSlot,
}

impl EvalRunner {
    /// New runner with explicit config and competitor table.
    #[must_use]
    pub fn new(config: RunConfig, competitor_fn: CompetitorBaselines) -> Self {
        Self {
            config,
            competitor_fn,
            judge: Judge::from_env(),
            synth: SynthSlot::from_env(),
        }
    }

    /// Compose an answer from a RECALL outcome.
    async fn synth_answer(&self, instance: &EvalInstance, outcome: &RecallOutcome) -> String {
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
    async fn judge_support(
        &self,
        instance: &EvalInstance,
        retrieved: &[String],
    ) -> (Option<bool>, String) {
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
    ///   is not set.
    /// - [`EvalError::DatasetNotFound`] / [`EvalError::ParseError`]
    ///   from the benchmark's `load`.
    /// - [`EvalError::Harness`] for SDK / network errors that prevent
    ///   the run from making progress at all.
    pub async fn run(&self, benchmark: &dyn Benchmark) -> Result<BenchmarkReport, EvalError> {
        if self.config.repetitions <= 1 {
            let (report, run_report) = self.run_once(benchmark).await?;
            self.write_reports(&report, &run_report)
                .map_err(|e| EvalError::Pipeline(format!("report write failed: {e}")))?;
            println!(
                "{}",
                crate::bench::report::format::text::capability_block(&report)
            );
            return Ok(report);
        }

        let (mut report, run_report, reports) = match self.config.repeat_scope {
            RepeatScope::Read => {
                // Read scope bounds only reads over one corpus; ingest-induced
                // variance is outside this figure and is not reproducibility.
                let manifest_path = self
                    .config
                    .output_dir
                    .join(format!(".{}-stability-spaces.json", benchmark.id()));
                let mut ingest_config = self.config.clone();
                ingest_config.repetitions = 1;
                ingest_config.persist_spaces = Some(manifest_path.clone());
                ingest_config.read_only_spaces = None;
                let ingest_runner = Self::new(ingest_config, self.competitor_fn);
                let (report, run_report) = ingest_runner.run_once(benchmark).await?;
                let mut reports = vec![report.clone()];
                for _ in 1..self.config.repetitions {
                    let mut read_config = self.config.clone();
                    read_config.repetitions = 1;
                    read_config.persist_spaces = None;
                    read_config.read_only_spaces = Some(manifest_path.clone());
                    let read_runner = Self::new(read_config, self.competitor_fn);
                    let (read_report, _) = read_runner.run_once(benchmark).await?;
                    reports.push(read_report);
                }
                (report, run_report, reports)
            }
            RepeatScope::Full => {
                // Full scope bounds the complete benchmark, including ingest.
                let mut reports = Vec::with_capacity(self.config.repetitions);
                let mut run_report = None;
                for _ in 0..self.config.repetitions {
                    let mut full_config = self.config.clone();
                    full_config.repetitions = 1;
                    full_config.persist_spaces = None;
                    full_config.read_only_spaces = None;
                    let full_runner = Self::new(full_config, self.competitor_fn);
                    let (full_report, full_run_report) = full_runner.run_once(benchmark).await?;
                    if run_report.is_none() {
                        run_report = Some(full_run_report);
                    }
                    reports.push(full_report);
                }
                let report = reports[0].clone();
                (
                    report,
                    run_report.expect("full scope has at least one repetition"),
                    reports,
                )
            }
        };

        report.stability = Some(build_stability_report(
            &reports,
            self.config.stability_tolerance,
            self.config.repeat_scope,
        ));
        self.write_reports(&report, &run_report)
            .map_err(|e| EvalError::Pipeline(format!("report write failed: {e}")))?;
        println!(
            "{}",
            crate::bench::report::format::text::capability_block(&report)
        );
        Ok(report)
    }

    async fn run_once(
        &self,
        benchmark: &dyn Benchmark,
    ) -> Result<(BenchmarkReport, RunReport), EvalError> {
        let datasets_dir = if benchmark.requires_datasets_dir() {
            datasets_dir().ok_or(EvalError::DatasetsDirNotSet)?
        } else {
            // Compiled-in benchmarks ignore the path; pass a harmless
            // placeholder so `load` keeps its uniform signature.
            PathBuf::from(".")
        };
        let loaded_instances = benchmark.load(&datasets_dir)?;
        let full_instance_count = loaded_instances.len();
        let instances = loaded_instances;
        // Type filter runs before the count cap so `max_questions` bounds
        // the filtered set, not the raw load.
        let instances = match &self.config.question_types {
            Some(types) => instances
                .into_iter()
                .filter(|i| types.iter().any(|t| t == i.question_type.tag()))
                .collect::<Vec<_>>(),
            None => instances,
        };
        // Conversation selector: keep only instances whose conversation_id
        // matches, so a single conversation's haystack is the only thing
        // ingested. Applied before the count cap so `max_questions` bounds
        // the selected conversation, not the raw load.
        let instances = match &self.config.only_conversation {
            Some(target) => {
                let kept = instances
                    .into_iter()
                    .filter(|i| i.conversation_id.as_deref() == Some(target.as_str()))
                    .collect::<Vec<_>>();
                println!(
                    "eval: --only-conversation {target} — {} question(s) selected",
                    kept.len()
                );
                kept
            }
            None => instances,
        };
        let instances = match self.config.max_questions {
            Some(n) => instances.into_iter().take(n).collect::<Vec<_>>(),
            None => instances,
        };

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
        .with_concurrency(self.config.concurrency.max(1))
        .with_full_instance_count(full_instance_count)
        .with_max_questions(self.config.max_questions)
        .with_repeat_and_top_k(self.config.repetitions, self.config.max_results)
        .with_retrieval_only(self.config.retrieval_only);
        meta.ingest_wait = self.config.ingest_wait;
        meta.repeat_scope = self.config.repeat_scope;
        meta.pipeline_code = pipeline_code_provenance();
        meta.question_counts = question_counts(&instances, benchmark);
        meta.dataset_bundles = dataset_bundles(benchmark, &datasets_dir, &instances);

        // Group by conversation_id so we ingest once per conversation.
        // BTreeMap keeps deterministic ordering.
        let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (idx, inst) in instances.iter().enumerate() {
            let key = inst
                .conversation_id
                .clone()
                .unwrap_or_else(|| inst.question_id.clone());
            groups.entry(key).or_default().push(idx);
        }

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
            tracker.total,
            tracker.path.display()
        );

        // Read-only mode: reconnect to the spaces a prior `--persist-spaces`
        // run recorded and SKIP ingest entirely, so the read path can be
        // re-measured against the already-populated store with no write cost.
        let read_only = match &self.config.read_only_spaces {
            Some(path) => {
                let m = SpaceManifest::load(path).map_err(|e| EvalError::ParseError {
                    path: path.display().to_string(),
                    reason: format!("read-only space manifest: {e}"),
                })?;
                println!(
                    "eval: read-only mode — reusing {} spaces from {} (no ingest)",
                    m.len(),
                    path.display()
                );
                Some(m)
            }
            None => None,
        };
        // Persist mode: record each conversation's space id so a later
        // read-only run can reuse it. Only meaningful on an ingesting run.
        let mut persist = self
            .config
            .persist_spaces
            .as_ref()
            .map(|_| SpaceManifest::new(benchmark.id(), self.config.endpoint.to_string()));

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
        let drain_metrics_addr: Option<SocketAddr> = if env_truthy("BRAIN_EVAL_NO_DRAIN") {
            None
        } else {
            let admin_port = std::env::var("BRAIN_EVAL_DRAIN_ADMIN_PORT")
                .ok()
                .and_then(|p| p.parse::<u16>().ok())
                .unwrap_or(9091);
            Some(SocketAddr::new(self.config.endpoint.ip(), admin_port))
        };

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
        for (conv_key, idxs) in &groups {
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

        let ingest_concurrency = self.config.concurrency.max(1);
        let is_read_only = read_only.is_some();

        // Borrow, don't move: the instance list outlives every phase and is
        // read again by phase 2 and the report.
        let instances_ref = &instances;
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
                    &instances_ref[pl.idxs[0]],
                    match self.config.ingest_wait {
                        IngestWaitMode::Derived => WaitMode::Derived,
                        IngestWaitMode::Ack => WaitMode::Ack,
                    },
                )
                .await;
                let missing = ingest.missing_llm_credential;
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
        let mut ingest_stream =
            futures::stream::iter(ingest_futures).buffer_unordered(ingest_concurrency);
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
        for o in ingest_outcomes {
            if meta.server_version.starts_with("unknown") {
                meta = meta.with_server_version(o.server_version.clone());
            }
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
            /// `(instance index, record, result)`, in this group's order.
            questions: Vec<(usize, QuestionRecord, QuestionResult)>,
            /// Results are kept in separate owned collections for each arm.
            /// A control arm must never share or replace a measured result.
            arm_results: BTreeMap<EvalArm, Vec<QuestionResult>>,
        }

        let concurrency = self.config.concurrency.max(1);
        // Only the predicate is needed inside the tasks; capturing the
        // manifest itself would move it out of the enclosing scope.
        let ingesting_run = read_only.is_none();
        let token_for = |space: [u8; 16]| tokens.get(&space).cloned();

        let group_futures = prepared.iter().map(|pre| {
            let conv_key = pre.conv_key.as_str();
            let idxs = pre.idxs.as_slice();
            let space_id = pre.space_id;
            let cw = pre.cw.clone();
            let cached = token_for(space_id);
            let instances = &instances;
            async move {
                let mut out = GroupOutcome {
                    conversation_write: None,
                    write_counts: ConversationWriteCounts {
                        latency_ms: cw.latency_ms,
                        attempted: cw.attempted,
                        stored: cw.stored,
                        deduplicated: cw.deduplicated,
                    },
                    questions: Vec::with_capacity(idxs.len()),
                    arm_results: BTreeMap::new(),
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
                        out.questions.push((idx, failed_record(r.clone()), r));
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
                            out.questions.push((idx, failed_record(r.clone()), r));
                        }
                        return out;
                    }
                };

                // ---- MEMORY_LIST verification (opt-in) ----
                if self.config.verify_memory_list {
                    verify_memory_list(harness.client(), conv_key, cw.stored).await;
                }

                // ---- per-question retrieval + judging ----
                // `--verify-memory-list` is a list-only diagnostic: it
                // proves the tenant timeline is enumerable and skips the
                // (LLM-judged, paid) per-question pass entirely.
                if !self.config.verify_memory_list {
                    for &idx in idxs {
                        for &arm in &self.config.arms {
                            let run = self
                            .run_question(
                                &harness,
                                &instances[idx],
                                arm,
                                shuffled_index(idx, instances.len()).and_then(|i| instances.get(i)),
                                cw.latency_ms,
                                cw.attempted,
                                cw.stored,
                                cw.deduplicated,
                                cw.ingest_failed,
                                full_trace,
                            )
                            .await;
                            out.arm_results.entry(arm).or_default().push(run.result.clone());
                            if arm == EvalArm::Measured {
                                out.questions.push((
                                    idx,
                                    QuestionRecord {
                                        result: run.result.clone(),
                                        retrieved: run.retrieved,
                                        fail_stage: run.fail_stage,
                                        plan_trace: run.plan_trace,
                                    },
                                    run.result,
                                ));
                            }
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
                    let memory_extractions = graph_capture
                        .as_ref()
                        .map(|capture| {
                            vec![MemoryExtraction {
                                // GRAPH_FETCH is a conversation-wide export,
                                // not a lookup for one stored memory. Keep it
                                // in the existing report envelope with an
                                // explicit conversation key rather than
                                // pretending the graph belongs to one id.
                                memory_id: format!("conversation:{conv_key}"),
                                graph: memory_graph_from_fetch(capture),
                            }]
                        })
                        .unwrap_or_default();
                    out.conversation_write = Some(ConversationWrite {
                        conversation_id: conv_key.to_owned(),
                        space_id: uuid::Uuid::from_bytes(harness.space_id())
                            .hyphenated()
                            .to_string(),
                        write_latency_ms: cw.latency_ms,
                        attempted: cw.attempted,
                        stored: cw.stored,
                        deduplicated: cw.deduplicated,
                        stored_memory_ids: cw
                            .stored_ids
                            .iter()
                            .map(ToString::to_string)
                            .collect(),
                        memory_extractions,
                        memory_lifecycles: cw
                            .memory_lifecycles
                            .iter()
                            .map(memory_lifecycle_report)
                            .collect(),
                        completion_observation_incomplete: cw.completion_observation_incomplete,
                        pending_stage_count: cw
                            .memory_lifecycles
                            .iter()
                            .map(|lifecycle| lifecycle.pending_stages.len())
                            .sum(),
                        unobserved_pending_stage_count: cw
                            .memory_lifecycles
                            .iter()
                            .map(|lifecycle| {
                                lifecycle.unobserved_pending_stage_count()
                            })
                            .sum(),
                        ingest_failed: cw.ingest_failed,
                        extraction_capture_complete: graph_capture
                            .as_ref()
                            .map(|capture| capture.complete)
                            .unwrap_or(false),
                        extraction_capture_error: graph_capture
                            .as_ref()
                            .and_then(|capture| capture.error.clone()),
                    });
                }

                if let Err(e) = harness.close().await {
                    warn!(error = %e, "harness close failed; continuing");
                }
                out
            }
        });

        let outcomes: Vec<GroupOutcome> = futures::stream::iter(group_futures)
            .buffer_unordered(concurrency)
            .collect()
            .await;

        // Merge deterministically: conversation order follows `prepared`
        // (itself `BTreeMap` order), and questions are restored to instance
        // order regardless of which group finished first.
        let mut merged: Vec<(usize, QuestionRecord, QuestionResult)> = Vec::new();
        let mut arm_results: BTreeMap<EvalArm, Vec<QuestionResult>> = BTreeMap::new();
        for o in outcomes {
            if let Some(cwrite) = o.conversation_write {
                conversation_writes.push(cwrite);
            }
            conversation_write_counts.push(o.write_counts);
            merged.extend(o.questions);
            for (arm, results) in o.arm_results {
                arm_results.entry(arm).or_default().extend(results);
            }
        }
        conversation_writes.sort_by(|a, b| a.conversation_id.cmp(&b.conversation_id));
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
                last_drain = Some(wait_for_write_flush(addr, "all-conversations").await);
            }
        }

        // Persist the conversation→space manifest so a later
        // `BRAIN_EVAL_READ_ONLY_SPACES` run can re-query this populated
        // store without re-ingesting.
        if let (Some(p), Some(path)) = (persist.as_ref(), self.config.persist_spaces.as_ref()) {
            match p.save(path) {
                Ok(()) => println!(
                    "eval: wrote {} spaces to {} (reuse with BRAIN_EVAL_READ_ONLY_SPACES={})",
                    p.len(),
                    path.display(),
                    path.display()
                ),
                Err(e) => warn!(error = %e, "failed to write space manifest"),
            }
        }

        // Record how many questions the LLM judge graded with its heuristic
        // fallback, so a run where the judge died partway can never look
        // fully LLM-judged in the saved report.
        meta.judge_heuristic_fallbacks = self.judge.heuristic_fallback_count();

        let mut arm_reports = Vec::new();
        for arm in &self.config.arms {
            if let Some(results) = arm_results.remove(arm) {
                arm_reports.push(ArmReport {
                    arm: *arm,
                    metrics: metrics_for_arm(&results, &conversation_write_counts),
                    brackets: Vec::new(),
                });
            }
        }
        let metrics = arm_reports
            .iter()
            .find(|a| a.arm == EvalArm::Measured)
            .or_else(|| arm_reports.first())
            .map_or_else(
                || compute_full_metrics(&question_results, &conversation_write_counts),
                |a| a.metrics.clone(),
            );
        meta.contract_errors = crate::bench::report::shape::ContractEvidence {
            top_k_violations: question_results
                .iter()
                .filter(|result| {
                    top_k_violation(result.memories_retrieved, self.config.max_results)
                })
                .count(),
            total_errors: question_results
                .iter()
                .filter(|result| {
                    top_k_violation(result.memories_retrieved, self.config.max_results)
                })
                .count(),
        };
        let expected_ids = instances
            .iter()
            .map(|instance| instance.question_id.clone())
            .collect::<Vec<_>>();
        meta.task_completeness = task_completeness(&expected_ids, &question_results);
        meta.task_completeness.ingest_failed_conversations = ingest_failed_conversations;
        meta.task_completeness.ingest_failure_cause = ingest_failure_cause;
        let derivation = incomplete_derivation_counts(&conversation_writes);
        meta.task_completeness.incomplete_derivation = derivation.total();
        meta.task_completeness.incomplete_derivation_failed = derivation.failed;
        meta.task_completeness.incomplete_derivation_timed_out = derivation.timed_out;
        meta.task_completeness.incomplete_derivation_unobserved = derivation.unobserved;
        if ingest_failed_conversations > 0 {
            meta.task_completeness.meets_publication_bar = false;
        }
        if meta.task_completeness.incomplete_derivation > 0 {
            meta.task_completeness.meets_publication_bar = false;
        }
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
            measured.brackets = brackets;
        }
        let competitors = (self.competitor_fn)();
        let mut report = BenchmarkReport::build(
            meta,
            metrics,
            competitors.clone(),
            question_results,
            arm_reports,
        );
        report.write_stage_latency = aggregate_stage_latency(
            &conversation_writes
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
                .collect::<Vec<_>>(),
        );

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

    #[allow(clippy::too_many_arguments)]
    async fn run_question(
        &self,
        harness: &BrainEvalHarness,
        instance: &EvalInstance,
        arm: EvalArm,
        shuffled_instance: Option<&EvalInstance>,
        write_latency_ms: u64,
        write_attempted: u64,
        write_stored: u64,
        write_deduplicated: u64,
        ingestion_failed: bool,
        full_trace: bool,
    ) -> QuestionRun {
        let recall = match arm {
            EvalArm::None => Ok(RecallOutcome {
                answer_kind: AnswerKindWire::None,
                memories: Vec::new(),
                latency_ms: 0,
            }),
            EvalArm::Measured => {
                harness
                    .recall(&instance.question, self.config.max_results)
                    .await
            }
            EvalArm::Oracle => {
                harness
                    .recall(oracle_cue(instance), self.config.max_results)
                    .await
            }
            EvalArm::Shuffled => {
                harness
                    .recall(
                        shuffled_instance.map_or(instance.question.as_str(), oracle_cue),
                        self.config.max_results,
                    )
                    .await
            }
        };

        // Keep the FULL retrieved memories, not just their text — the run
        // report captures every scored field the SDK returned.
        let (answer_kind, mut retrieved, read_latency_ms, retrieval_failed, system_answer) =
            match recall {
                Ok(outcome) => {
                    let answer_kind = answer_kind_from_wire(outcome.answer_kind);
                    let retrieved: Vec<RetrievedMemory> = outcome
                        .memories
                        .iter()
                        .map(RetrievedMemory::from_wire)
                        .collect();
                    let latency = outcome.latency_ms;
                    // Retrieval-only: the ranked list is already captured
                    // above, and every retrieval metric is computed from it
                    // plus the ground truth. Synthesis is pure downstream
                    // cost here, so it does not run.
                    let answer = if self.config.retrieval_only {
                        String::new()
                    } else {
                        self.synth_answer(instance, &outcome).await
                    };
                    (answer_kind, retrieved, latency, false, answer)
                }
                Err(e) => {
                    warn!(
                        question_id = %instance.question_id,
                        error = %e,
                        "recall failed; recording as retrieval_failed",
                    );
                    (AnswerKind::Error, Vec::new(), 0, true, String::new())
                }
            };

        // Stage-level read capture (full-trace only): the server's per-stage
        // plan/execution trace for this cue, and the extracted typed-graph per
        // retrieved memory (a second recall with graph enrichment, matched to
        // the measured hits by id). Both are extra round-trips, so they are
        // gated on `BRAIN_EVAL_FULL_TRACE`; a failure warns and leaves the
        // capture empty rather than failing the question.
        let mut plan_trace: Option<PlanTrace> = None;
        if arm == EvalArm::Measured && full_trace && !retrieval_failed {
            plan_trace = self.capture_plan_trace(harness, instance).await;
            self.attach_retrieved_graph(harness, instance, &mut retrieved)
                .await;
        }

        // The summary result carries texts only (metrics read them); the
        // run-report record carries the full `retrieved` alongside.
        let retrieved_memory_contents: Vec<String> =
            retrieved.iter().map(|m| m.text.clone()).collect();
        let memories_retrieved = retrieved_memory_contents.len();
        // Both judges are LLM calls scoring an ANSWER. In retrieval-only mode
        // there is no answer, so there is nothing to grade — and a fabricated
        // verdict would be worse than none: `Incorrect` would read as "the
        // system got it wrong" in every report that aggregates accuracy.
        // `NotJudged` keeps that population out of the accuracy denominator.
        let judged = if self.config.retrieval_only {
            JudgeResult {
                question_id: instance.question_id.clone(),
                verdict: Verdict::NotJudged,
                score: Verdict::NotJudged.score(),
                reasoning: "retrieval-only run: no answer synthesised, nothing judged".to_owned(),
            }
        } else {
            self.judge_answer(instance, &system_answer).await
        };
        // Grade retrieval independently of synthesis: did Brain surface the
        // memory that supports the gold answer? Skip on a retrieval error
        // (nothing meaningful to grade).
        let (context_supported, context_support_reasoning) =
            if retrieval_failed || self.config.retrieval_only {
                (None, String::new())
            } else {
                self.judge_support(instance, &retrieved_memory_contents)
                    .await
            };

        // Attribute a non-correct answer to the stage that lost it. Skip
        // attribution on an infrastructure retrieval failure — that is not a
        // model/retrieval quality signal.
        // Attribution asks "which stage lost this answer?", which presumes an
        // answer was graded. Without a verdict it cannot be computed, so it is
        // absent rather than guessed.
        let fail_stage = if retrieval_failed || self.config.retrieval_only {
            None
        } else {
            FailStage::attribute(
                matches!(judged.verdict, Verdict::Correct),
                memories_retrieved,
                context_supported,
            )
        };

        let result = QuestionResult {
            question_id: instance.question_id.clone(),
            question_type: instance.question_type,
            dataset_category: instance.dataset_category.clone(),
            question: instance.question.clone(),
            ground_truth: instance.answer.clone(),
            system_answer,
            answer_kind,
            verdict: judged.verdict,
            score: judged.score,
            write_latency_ms,
            read_latency_ms,
            tokens_write: 0,
            tokens_read: 0,
            memories_retrieved,
            retrieved_memory_contents,
            judge_reasoning: judged.reasoning,
            context_supported,
            context_support_reasoning,
            ingestion_failed,
            retrieval_failed,
            write_attempted,
            write_stored,
            write_deduplicated,
        };
        QuestionRun {
            result,
            retrieved,
            fail_stage,
            plan_trace,
        }
    }

    /// Capture the server's `QUERY_TRACE` for this question's cue. Best-effort:
    /// a trace failure warns and yields `None`.
    async fn capture_plan_trace(
        &self,
        harness: &BrainEvalHarness,
        instance: &EvalInstance,
    ) -> Option<PlanTrace> {
        let req = QueryTraceRequest {
            query: trace_query_request(&instance.question, self.config.max_results),
            act_as: None,
        };
        match harness.client().query_trace(&req).await {
            Ok(resp) => Some(PlanTrace::from_wire(&resp)),
            Err(e) => {
                warn!(
                    question_id = %instance.question_id,
                    error = %e,
                    "query_trace capture failed; plan_trace omitted",
                );
                None
            }
        }
    }

    /// Re-recall this question with graph enrichment and attach each returned
    /// memory's extracted graph to the matching entry in `retrieved` (by id).
    /// Best-effort: a failure warns and leaves the graphs unset.
    async fn attach_retrieved_graph(
        &self,
        harness: &BrainEvalHarness,
        instance: &EvalInstance,
        retrieved: &mut [RetrievedMemory],
    ) {
        let req = RecallBuilder::new(instance.question.as_str())
            .max_results(self.config.max_results)
            .include_graph(true)
            .include_text(true)
            .build();
        let enriched = match harness.client().recall(&req).await {
            Ok(a) => a,
            Err(e) => {
                warn!(
                    question_id = %instance.question_id,
                    error = %e,
                    "graph-enriched recall failed; retrieved graphs omitted",
                );
                return;
            }
        };
        for m in &enriched.memories {
            let Some(g) = &m.graph else { continue };
            let id = m.memory_id.to_string();
            if let Some(rm) = retrieved.iter_mut().find(|r| r.memory_id == id) {
                rm.graph = Some(MemoryGraph::from_wire(g));
            }
        }
    }

    fn write_reports(
        &self,
        report: &BenchmarkReport,
        run_report: &RunReport,
    ) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.config.output_dir)?;
        let stem = format!(
            "{}-{}",
            report.meta.benchmark_id, report.meta.run_started_unix_nanos
        );
        for kind in &self.config.reporters {
            let path = match kind {
                ReporterKind::Json => self.config.output_dir.join(format!("{stem}.json")),
                ReporterKind::Text => self.config.output_dir.join(format!("{stem}.txt")),
                ReporterKind::Html => self.config.output_dir.join(format!("{stem}.html")),
            };
            let result: std::io::Result<()> = match kind {
                ReporterKind::Json => JsonReporter.write(report, &path),
                ReporterKind::Text => TextReporter.write(report, &path),
                ReporterKind::Html => HtmlReporter.write(report, &path),
            };
            if let Err(ref e) = result {
                warn!(reporter = ?kind, error = %e, "reporter failed");
            }
        }

        // The exhaustive run report is always written (independent of the
        // configured summary reporters) — it is the lossless artifact.
        let run_path = self.config.output_dir.join(format!("{stem}.run.json"));
        if let Err(ref e) = JsonRunReporter.write(run_report, &run_path) {
            warn!(error = %e, "run-report write failed");
        }
        Ok(())
    }
}

/// The full output of [`EvalRunner::run_question`]: the summary result plus
/// the run-report extras (full retrieved memories + attributed fail stage).
struct QuestionRun {
    result: QuestionResult,
    retrieved: Vec<RetrievedMemory>,
    fail_stage: Option<FailStage>,
    plan_trace: Option<PlanTrace>,
}

/// Per-conversation write state threaded from ingest through to the
/// conversation ledger.
#[derive(Clone)]
struct ConvWrite {
    latency_ms: u64,
    attempted: u64,
    stored: u64,
    deduplicated: u64,
    ingest_failed: bool,
    stored_ids: Vec<WireMemoryId>,
    memory_lifecycles: Vec<crate::client::harness::MemoryWriteLifecycle>,
    completion_observation_incomplete: bool,
}

impl ConvWrite {
    /// A read-only reconnect performed no write.
    fn skipped() -> Self {
        Self {
            latency_ms: 0,
            attempted: 0,
            stored: 0,
            deduplicated: 0,
            ingest_failed: false,
            stored_ids: Vec::new(),
            memory_lifecycles: Vec::new(),
            completion_observation_incomplete: false,
        }
    }

    /// Build from an ingest aggregate.
    ///
    /// No drain field: the barrier used to run per conversation and its
    /// result was carried here, but it reads a SERVER-WIDE gauge, so the
    /// run now waits once after every ingest and records that single
    /// result directly on the report.
    fn from_ingest(ingest: IngestAggregate) -> Self {
        #[allow(clippy::cast_possible_truncation)]
        let stored = ingest.stored_ids.len() as u64;
        Self {
            latency_ms: ingest.latency_ms,
            attempted: ingest.attempted,
            stored,
            deduplicated: ingest.deduplicated,
            ingest_failed: ingest.failed,
            stored_ids: ingest.stored_ids,
            memory_lifecycles: ingest.memory_lifecycles,
            completion_observation_incomplete: ingest.completion_observation_incomplete,
        }
    }
}

fn memory_lifecycle_report(
    lifecycle: &crate::client::harness::MemoryWriteLifecycle,
) -> MemoryLifecycle {
    let synchronous_latency_us = lifecycle
        .stages
        .iter()
        .filter(|stage| {
            matches!(
                stage.name.as_str(),
                "validate" | "embed" | "reserve" | "persist"
            )
        })
        .map(|stage| stage.latency_us)
        .sum();
    let async_latency_us = lifecycle
        .stages
        .iter()
        .filter(|stage| {
            !matches!(
                stage.name.as_str(),
                "validate" | "embed" | "reserve" | "persist"
            )
        })
        .map(|stage| stage.latency_us)
        .sum();
    // The server reports durations, not stage clock times. These timestamps are
    // client-side composition from issue time plus synchronous stage duration.
    MemoryLifecycle {
        memory_id: lifecycle.memory_id.to_string(),
        lsn: lifecycle.lsn,
        text_sha256: lifecycle.text_sha256.clone(),
        issued_at_unix_nanos: lifecycle.issued_at_unix_nanos,
        returned_at_unix_nanos: lifecycle.returned_at_unix_nanos,
        pending_stages: lifecycle.pending_stages.clone(),
        observed_completions: lifecycle
            .observed_completions
            .iter()
            .map(
                |completion| crate::bench::report::run_report::ObservedStageCompletion {
                    stage_kind: completion.stage_kind,
                    outcome: completion.outcome,
                    observed_at_unix_nanos: completion.observed_at_unix_nanos,
                },
            )
            .collect(),
        fully_written_at_unix_nanos: (!lifecycle.has_unobserved_pending_stage()).then(|| {
            lifecycle
                .observed_completions
                .iter()
                .map(|c| c.observed_at_unix_nanos)
                .max()
                .unwrap_or(lifecycle.returned_at_unix_nanos)
        }),
        total_latency_us: lifecycle.total_latency_us,
        synchronous_latency_us,
        async_latency_us,
        estimated_async_started_at_unix_nanos: lifecycle
            .issued_at_unix_nanos
            .saturating_add(u128::from(synchronous_latency_us) * 1_000),
        stages: lifecycle
            .stages
            .iter()
            .map(|stage| MemoryLifecycleStage {
                name: stage.name.clone(),
                status: stage.status.clone(),
                latency_us: stage.latency_us,
            })
            .collect(),
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct IncompleteDerivationCounts {
    failed: usize,
    timed_out: usize,
    unobserved: usize,
}

impl IncompleteDerivationCounts {
    fn total(&self) -> usize {
        self.failed + self.unobserved
    }
}

fn incomplete_derivation_counts(conversations: &[ConversationWrite]) -> IncompleteDerivationCounts {
    let mut counts = IncompleteDerivationCounts::default();
    for lifecycle in conversations.iter().flat_map(|conversation| {
        conversation.memory_lifecycles.iter().filter(|lifecycle| {
            conversation
                .stored_memory_ids
                .iter()
                .any(|id| id == &lifecycle.memory_id)
        })
    }) {
        let completion_timed_out = lifecycle.observed_completions.iter().any(|completion| {
            completion.stage_kind == StageKind::Hype
                && format!("{:?}", completion.outcome).eq_ignore_ascii_case("timeout")
        });
        let failed = lifecycle.observed_completions.iter().any(|completion| {
            completion.stage_kind == StageKind::Hype
                && completion.outcome != StageOutcome::Ok
                && !format!("{:?}", completion.outcome).eq_ignore_ascii_case("timeout")
        }) || lifecycle
            .stages
            .iter()
            .any(|stage| stage.name.eq_ignore_ascii_case("hype") && stage.status == "failed");
        let timed_out = lifecycle
            .stages
            .iter()
            .any(|stage| stage.name.eq_ignore_ascii_case("hype") && stage.status == "timeout")
            || completion_timed_out;
        let unobserved = lifecycle.pending_stages.iter().any(|stage| {
            *stage == StageKind::Hype
                && !lifecycle
                    .observed_completions
                    .iter()
                    .any(|completion| completion.stage_kind == StageKind::Hype)
        });
        if failed {
            counts.failed += 1;
        } else if timed_out {
            counts.timed_out += 1;
        } else if unobserved {
            counts.unobserved += 1;
        }
    }
    counts
}

#[cfg(test)]
mod incomplete_derivation_tests {
    use super::{incomplete_derivation_counts, ConversationWrite, MemoryLifecycle};
    use brain_db_sdk::wire::types::StageKind;

    #[test]
    fn pending_unobserved_hype_is_incomplete_and_distinguished() {
        let conversations = [ConversationWrite {
            conversation_id: "conversation".to_owned(),
            space_id: "space".to_owned(),
            write_latency_ms: 0,
            attempted: 1,
            stored: 1,
            deduplicated: 0,
            stored_memory_ids: vec!["memory".to_owned()],
            memory_extractions: Vec::new(),
            extraction_capture_complete: false,
            extraction_capture_error: None,
            memory_lifecycles: vec![MemoryLifecycle {
                memory_id: "memory".to_owned(),
                lsn: 1,
                text_sha256: String::new(),
                issued_at_unix_nanos: 0,
                returned_at_unix_nanos: 0,
                pending_stages: vec![StageKind::Hype],
                observed_completions: Vec::new(),
                fully_written_at_unix_nanos: None,
                synchronous_latency_us: 0,
                async_latency_us: 0,
                estimated_async_started_at_unix_nanos: 0,
                total_latency_us: None,
                stages: Vec::new(),
            }],
            completion_observation_incomplete: true,
            pending_stage_count: 1,
            unobserved_pending_stage_count: 1,
            ingest_failed: false,
        }];
        assert_eq!(
            incomplete_derivation_counts(&conversations),
            super::IncompleteDerivationCounts {
                failed: 0,
                timed_out: 0,
                unobserved: 1,
            }
        );
    }

    #[test]
    fn timeout_only_hype_is_reported_without_blocking_publication() {
        let conversations = [ConversationWrite {
            conversation_id: "conversation".to_owned(),
            space_id: "space".to_owned(),
            write_latency_ms: 0,
            attempted: 1,
            stored: 1,
            deduplicated: 0,
            stored_memory_ids: vec!["memory".to_owned()],
            memory_extractions: Vec::new(),
            extraction_capture_complete: false,
            extraction_capture_error: None,
            memory_lifecycles: vec![MemoryLifecycle {
                memory_id: "memory".to_owned(),
                lsn: 1,
                text_sha256: String::new(),
                issued_at_unix_nanos: 0,
                returned_at_unix_nanos: 0,
                pending_stages: Vec::new(),
                observed_completions: Vec::new(),
                fully_written_at_unix_nanos: None,
                synchronous_latency_us: 0,
                async_latency_us: 0,
                estimated_async_started_at_unix_nanos: 0,
                total_latency_us: None,
                stages: vec![super::MemoryLifecycleStage {
                    name: "hype".to_owned(),
                    status: "timeout".to_owned(),
                    latency_us: 0,
                }],
            }],
            completion_observation_incomplete: false,
            pending_stage_count: 0,
            unobserved_pending_stage_count: 0,
            ingest_failed: false,
        }];
        let counts = incomplete_derivation_counts(&conversations);
        assert_eq!(counts.timed_out, 1);
        assert_eq!(counts.total(), 0);
    }
}

fn bracket_retrieval_value(
    metrics: &crate::bench::score::metrics::CapabilityMetrics,
) -> Option<f64> {
    metrics
        .retrieval
        .as_ref()
        .map(|retrieval| retrieval.recall_at_1)
}

fn metrics_for_arm(
    arm_results: &[QuestionResult],
    conversation_writes: &[ConversationWriteCounts],
) -> crate::bench::score::metrics::EvalMetrics {
    compute_full_metrics(arm_results, conversation_writes)
}

fn bracket_value(
    metrics: &crate::bench::score::metrics::CapabilityMetrics,
    retrieval_only: bool,
) -> Option<f64> {
    if retrieval_only {
        bracket_retrieval_value(metrics)
    } else if metrics.graded_count > 0 {
        metrics.accuracy
    } else {
        None
    }
}

fn bracket_metric(
    metrics: &crate::bench::score::metrics::CapabilityMetrics,
    retrieval_only: bool,
) -> Option<CapabilityBracketMetric> {
    if retrieval_only {
        bracket_retrieval_value(metrics).map(|_| CapabilityBracketMetric::RetrievalRecallAt1)
    } else if metrics.graded_count > 0 {
        Some(CapabilityBracketMetric::Accuracy)
    } else {
        None
    }
}

/// Put concurrently-produced results back into instance order.
///
/// `buffer_unordered` yields groups as they finish, so without this the
/// report's question order would depend on which recall happened to return
/// first — two runs of the same benchmark would produce different files and
/// stop being diffable. The instance index is captured before the work is
/// dispatched, so ordering is restored exactly, independent of scheduling.
///
/// Sorting is stable, so questions within one group keep their emitted
/// order even if two shared an index (they cannot, but the guarantee costs
/// nothing and makes the function total).
fn restore_instance_order<T>(merged: &mut [T], index_of: impl Fn(&T) -> usize) {
    merged.sort_by_key(index_of);
}

/// The record shape for a question that never produced a reading — the
/// same empty-trace form `record_failed` writes, hoisted so the concurrent
/// read-back phase can build one without touching shared accumulators.
fn failed_record(r: QuestionResult) -> QuestionRecord {
    QuestionRecord {
        result: r,
        retrieved: Vec::new(),
        fail_stage: None,
        plan_trace: None,
    }
}

fn record_failed(
    tracker: &mut IncrementalTracker,
    results: &mut Vec<QuestionResult>,
    records: &mut Vec<QuestionRecord>,
    r: QuestionResult,
) {
    tracker.record(&r);
    records.push(QuestionRecord {
        result: r.clone(),
        retrieved: Vec::new(),
        fail_stage: None,
        plan_trace: None,
    });
    results.push(r);
}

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

/// GRAPH_FETCH is deliberately a conversation-level export. A 500-row page
/// keeps the request bounded, while this cap prevents a corrupt continuation
/// token or pathological space from turning an opt-in trace into an unbounded
/// benchmark run.
const GRAPH_FETCH_PAGE_SIZE: u32 = 500;
const GRAPH_FETCH_MAX_PAGES: usize = 64;

#[derive(Debug, Default)]
struct GraphCapture {
    nodes: Vec<GraphNode>,
    edges: Vec<GraphEdge>,
    complete: bool,
    error: Option<String>,
}

/// Fetch one conversation's graph, following the opaque cursor until the
/// server reports exhaustion or the safety bound is reached. A failed fetch
/// returns an empty, incomplete capture because extraction observability must
/// never turn an already-paid-for ingest into a failed benchmark run.
async fn capture_conversation_graph(harness: &BrainEvalHarness) -> GraphCapture {
    let mut pages = Vec::new();
    let mut cursor = Vec::new();

    for _ in 0..GRAPH_FETCH_MAX_PAGES {
        let request = graph_fetch_request(cursor);
        let frames = match harness.client().graph_fetch_frames(&request).await {
            Ok(frames) => frames,
            Err(error) => {
                warn!(error = %error, "GRAPH_FETCH failed; extraction capture is incomplete");
                let mut capture = collect_graph_pages(pages, GRAPH_FETCH_MAX_PAGES);
                capture.error = Some(error.to_string());
                return capture;
            }
        };
        let next_cursor = frames
            .last()
            .map(|frame| frame.next_cursor.clone())
            .unwrap_or_default();
        pages.extend(frames.into_iter().map(Ok));
        if next_cursor.is_empty() {
            return collect_graph_pages(pages, GRAPH_FETCH_MAX_PAGES);
        }
        cursor = next_cursor;
    }

    warn!(
        max_pages = GRAPH_FETCH_MAX_PAGES,
        "GRAPH_FETCH page bound reached; extraction capture is incomplete"
    );
    collect_graph_pages(pages, GRAPH_FETCH_MAX_PAGES)
}

fn graph_fetch_request(cursor: Vec<u8>) -> GraphFetchRequest {
    GraphFetchRequest {
        limit: GRAPH_FETCH_PAGE_SIZE,
        cursor,
        include_statements: true,
        include_memories: false,
        // The SDK/server reject this flag unless memories are included.
        include_memory_edges: false,
        include_tombstoned: false,
        act_as: None,
    }
}

/// Concatenate streamed GRAPH_FETCH frames and deduplicate repeated rows.
/// The wire contract permits repeats across pages, so completeness is based
/// on the cursor rather than on row counts.
fn collect_graph_pages(
    pages: Vec<Result<GraphFetchResponseFrame, String>>,
    max_pages: usize,
) -> GraphCapture {
    let mut capture = GraphCapture::default();
    if max_pages == 0 {
        return capture;
    }

    let total_pages = pages.len();
    for (page_index, page) in pages.into_iter().enumerate() {
        if page_index >= max_pages {
            break;
        }
        let frame = match page {
            Ok(frame) => frame,
            Err(error) => {
                return GraphCapture {
                    error: Some(error),
                    ..capture
                };
            }
        };
        let next_cursor = frame.next_cursor.clone();
        for node in frame.nodes {
            if !capture
                .nodes
                .iter()
                .any(|existing| existing.id == node.id && existing.kind == node.kind)
            {
                capture.nodes.push(node);
            }
        }
        for edge in frame.edges {
            if !capture.edges.iter().any(|existing| {
                existing.from_id == edge.from_id
                    && existing.to_id == edge.to_id
                    && existing.kind == edge.kind
                    && existing.label == edge.label
            }) {
                capture.edges.push(edge);
            }
        }
        if page_index + 1 == total_pages && next_cursor.is_empty() {
            capture.complete = true;
        }
    }
    capture
}

/// Project the node/edge export into the report's established display shape.
/// Fact and relation edges carry the useful predicate label; statement-node
/// plumbing edges are intentionally omitted because MemoryGraph has no raw
/// node/edge fields.
fn memory_graph_from_fetch(capture: &GraphCapture) -> MemoryGraph {
    let labels = capture
        .nodes
        .iter()
        .map(|node| ((node.kind, node.id), node.label.as_str()))
        .collect::<BTreeMap<_, _>>();
    let entities = capture
        .nodes
        .iter()
        .filter(|node| node.kind == 0)
        .map(|node| GraphEntityView {
            name: node.label.clone(),
            type_qname: node.type_qname.clone(),
        })
        .collect();
    let statements = capture
        .edges
        .iter()
        .filter(|edge| edge.kind == 1)
        .filter_map(|edge| {
            Some(GraphStatementView {
                subject: labels.get(&(0, edge.from_id))?.to_string(),
                predicate: edge.label.clone(),
                object: labels.get(&(0, edge.to_id))?.to_string(),
                confidence: 0.0,
            })
        })
        .collect();
    let relations = capture
        .edges
        .iter()
        .filter(|edge| edge.kind == 0)
        .filter_map(|edge| {
            Some(GraphRelationView {
                subject: labels.get(&(0, edge.from_id))?.to_string(),
                predicate: edge.label.clone(),
                object: labels.get(&(0, edge.to_id))?.to_string(),
            })
        })
        .collect();
    MemoryGraph {
        entities,
        statements,
        relations,
    }
}

/// Build the `QueryRequest` the `QUERY_TRACE` capture traces: Auto routing,
/// default fusion, no filters — the same shape a plain RECALL takes.
fn trace_query_request(text: &str, limit: u32) -> QueryRequest {
    QueryRequest {
        session_filter: None,
        text: text.to_string(),
        entity_anchor: None,
        kind_filter: Vec::new(),
        predicate_filter: Vec::new(),
        time_filter: None,
        as_of_record_time_unix_nanos: None,
        confidence_min: None,
        include_tombstoned: false,
        include_superseded: false,
        limit,
        retrievers: RetrieverSelectionWire::Auto,
        fusion_config: None,
        request_id: brain_db_sdk::new_id(),
    }
}

/// Enumerate the calling space's memories via MEMORY_LIST, paginating with
/// the opaque keyset cursor until exhausted, and print a verification
/// summary. Best-effort: a failed page is logged and stops the walk, never
/// aborts the run. `stored` is what ingest reported writing for this
/// conversation, used for a MATCH/MISMATCH cross-check.
async fn verify_memory_list(client: &brain_db_sdk::BrainClient, conv_key: &str, stored: u64) {
    const PAGE: u32 = 100;
    let mut cursor: Vec<u8> = Vec::new();
    let mut texts: Vec<String> = Vec::new();
    let mut listed: u64 = 0;
    loop {
        let request = MemoryListRequest {
            sort: MemoryListSortWire::Created,
            dir: MemoryListDirWire::Asc,
            limit: PAGE,
            cursor: cursor.clone(),
            kinds: Vec::new(),
            include_tombstoned: false,
            time_axis: MemoryListTimeAxisWire::Created,
            from_unix_nanos: 0,
            to_unix_nanos: 0,
            salience_min: 0.0,
            salience_max: 1.0,
            text_contains: String::new(),
            act_as: None,
        };
        let frames = match client.memory_list_frames(&request).await {
            Ok(f) => f,
            Err(e) => {
                warn!(
                    conversation = %conv_key,
                    error = %e,
                    "MEMORY_LIST verify :: page request failed; stopping walk",
                );
                break;
            }
        };
        let mut next_cursor: Vec<u8> = Vec::new();
        for frame in frames {
            #[allow(clippy::cast_possible_truncation)]
            {
                listed = listed.saturating_add(frame.items.len() as u64);
            }
            for item in frame.items {
                if texts.len() < 5 {
                    texts.push(item.text);
                }
            }
            if !frame.next_cursor.is_empty() {
                next_cursor = frame.next_cursor;
            }
        }
        if next_cursor.is_empty() {
            break;
        }
        cursor = next_cursor;
    }

    println!("MEMORY_LIST verify :: conversation {conv_key}: {listed} memories listed");
    for (i, t) in texts.iter().enumerate() {
        let trimmed: String = t.chars().take(80).collect();
        let ellipsis = if t.chars().count() > 80 { "…" } else { "" };
        println!("MEMORY_LIST verify ::   [{i}] {trimmed}{ellipsis}");
    }
    if stored > 0 {
        let verdict = if listed == stored {
            "MATCH"
        } else {
            "MISMATCH"
        };
        println!("MEMORY_LIST verify :: listed {listed} vs ingest-stored {stored} => {verdict}");
    }
    assert!(
        listed > 0,
        "MEMORY_LIST verify :: conversation {conv_key} listed 0 memories after drain"
    );
}

/// Streams per-question results to a JSONL sidecar as the run progresses
/// and prints a running tally. The point is durability of *partial*
/// results: if the run is interrupted (crash, Ctrl-C, server death) the
/// `.partial.jsonl` file still holds every question graded so far, so the
/// metrics aren't all-or-nothing on the final report write.
struct IncrementalTracker {
    /// `<output_dir>/<benchmark_id>-<run_started_unix_nanos>.partial.jsonl`.
    path: PathBuf,
    /// Instances loaded for this run (denominator for progress).
    total: usize,
    /// Questions recorded so far.
    done: usize,
    /// Running sum of judge scores (numerator for running accuracy).
    score_sum: f64,
}

impl IncrementalTracker {
    fn new(output_dir: &Path, meta: &BenchmarkMeta) -> Self {
        let path = output_dir.join(format!(
            "{}-{}.partial.jsonl",
            meta.benchmark_id, meta.run_started_unix_nanos
        ));
        Self {
            path,
            total: meta.instance_count,
            done: 0,
            score_sum: 0.0,
        }
    }

    /// Append one result as a JSON line and print a progress line. Both
    /// are best-effort: a write failure warns but never aborts the run.
    fn record(&mut self, result: &QuestionResult) {
        self.done += 1;
        self.score_sum += result.score;
        #[allow(clippy::cast_precision_loss)]
        let running_acc = self.score_sum / self.done as f64;

        if let Err(e) = self.append_line(result) {
            warn!(path = %self.path.display(), error = %e, "incremental result append failed");
        }

        let flag = if result.ingestion_failed {
            " INGEST-FAIL"
        } else if result.retrieval_failed {
            " RETRIEVAL-FAIL"
        } else {
            ""
        };
        println!(
            "[{:>4}/{}] {:<9} {:<10} acc={:.3} q={}{}",
            self.done,
            self.total,
            format!("{:?}", result.verdict),
            result.answer_kind,
            running_acc,
            result.question_id,
            flag,
        );
        use std::io::Write as _;
        let _ = std::io::stdout().flush();
    }

    fn append_line(&self, result: &QuestionResult) -> std::io::Result<()> {
        use std::io::Write;
        let line = serde_json::to_string(result)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        writeln!(f, "{line}")?;
        f.flush()
    }
}

/// Get the cached data-plane token for `space_id`, minting (and caching) a
/// fresh one on first use. Caching keeps a reconnect of the same space on the
/// same key instead of minting a new one each time.
async fn mint_or_cached(
    minter: &KeyMinter,
    tokens: &mut BTreeMap<[u8; 16], String>,
    space_id: [u8; 16],
) -> Result<String, HarnessError> {
    if let Some(t) = tokens.get(&space_id) {
        return Ok(t.clone());
    }
    let token = minter.mint(space_id).await?;
    tokens.insert(space_id, token.clone());
    Ok(token)
}

/// Resolve the datasets directory from `BRAIN_EVAL_DATASETS_DIR`.
#[must_use]
pub fn datasets_dir() -> Option<PathBuf> {
    std::env::var_os("BRAIN_EVAL_DATASETS_DIR").map(PathBuf::from)
}

fn question_counts(instances: &[EvalInstance], benchmark: &dyn Benchmark) -> QuestionCounts {
    let mut by_question_type = BTreeMap::new();
    for instance in instances {
        *by_question_type
            .entry(instance.question_type.tag().to_owned())
            .or_insert(0) += 1;
    }
    QuestionCounts {
        total_instances: instances.len(),
        by_question_type,
        by_dataset_category: benchmark.category_counts(instances),
    }
}

fn dataset_bundles(
    benchmark: &dyn Benchmark,
    datasets_dir: &Path,
    instances: &[EvalInstance],
) -> Vec<DatasetBundle> {
    let files = benchmark.dataset_files(datasets_dir);
    if files.is_empty() {
        let bytes = serde_json::to_vec(instances).unwrap_or_default();
        return vec![DatasetBundle {
            path: format!("generated:{}", benchmark.id()),
            size_bytes: bytes.len() as u64,
            sha256: crate::bench::datasets::sha256_hex(&bytes),
        }];
    }
    files
        .into_iter()
        .filter_map(|path| {
            let bytes = std::fs::read(&path).ok()?;
            Some(DatasetBundle {
                path: path.display().to_string(),
                size_bytes: bytes.len() as u64,
                sha256: crate::bench::datasets::sha256_hex(&bytes),
            })
        })
        .collect()
}

/// The aggregate outcome of ingesting one conversation's sessions.
struct IngestAggregate {
    latency_ms: u64,
    attempted: u64,
    deduplicated: u64,
    failed: bool,
    /// Ids of the fresh memories the substrate accepted — previously
    /// discarded after counting, now retained for the run report.
    stored_ids: Vec<WireMemoryId>,
    memory_lifecycles: Vec<crate::client::harness::MemoryWriteLifecycle>,
    completion_observation_incomplete: bool,
    /// Brain refuses all writes in this namespace until its LLM credential is
    /// registered, so the benchmark cannot produce a meaningful result.
    missing_llm_credential: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadPhase {
    MeasuredRetrieval,
    GraphCapture,
}

const READ_PHASE_ORDER: [ReadPhase; 2] = [ReadPhase::MeasuredRetrieval, ReadPhase::GraphCapture];

async fn ensure_namespace_credential(
    harness: &BrainEvalHarness,
    namespace: &str,
) -> Result<(), EvalError> {
    let existing = harness
        .client()
        .get_llm_credential(&LlmCredentialGetRequest { act_as: None })
        .await
        .map_err(HarnessError::from)
        .map_err(EvalError::Harness)?;

    if let Some(credential) = existing.credential {
        info!(
            namespace,
            provider = %credential.provider,
            model = %credential.model,
            fingerprint = %credential.fingerprint,
            "namespace LLM credential already registered"
        );
    } else if let Some(api_key) = std::env::var("BRAIN__LLM__API_KEY")
        .ok()
        .filter(|key| !key.trim().is_empty())
    {
        let model = crate::llm::configured_model();
        let provider = crate::llm::provider_for_model(&model).wire_name();
        let put = harness
            .client()
            .put_llm_credential(&LlmCredentialPutRequest {
                provider: provider.to_owned(),
                model: model.clone(),
                api_key,
                request_id: brain_db_sdk::new_id(),
                act_as: None,
            })
            .await;
        let put = put.map_err(HarnessError::from);
        let response = match put {
            Ok(response) => response,
            Err(error) if is_loopback_registration_refusal(&error) => {
                return Err(EvalError::NotAResult(loopback_registration_refusal_message(
                    namespace,
                )))
            }
            Err(error) => {
                return Err(EvalError::NotAResult(format!(
                    "namespace '{namespace}' has no credential and credential registration failed for provider '{provider}' and model '{model}': {error}. The key was not logged."
                )))
            }
        };
        // The fingerprint is the key's last four characters, so it is mildly
        // sensitive and must not be treated as an opaque identifier.
        info!(
            namespace,
            provider = %response.provider,
            model = %response.model,
            fingerprint = %response.fingerprint,
            "registered namespace LLM credential"
        );
    } else {
        // Leave the established ingest-time check as the backstop when
        // provisioning is disabled because no provider key was supplied.
        warn!(namespace, "namespace has no LLM credential; provisioning disabled because BRAIN__LLM__API_KEY is unset");
        return Ok(());
    }

    let verified = harness
        .client()
        .verify_llm_credential(&LlmCredentialVerifyRequest {
            request_id: brain_db_sdk::new_id(),
            act_as: None,
        })
        .await
        .map_err(HarnessError::from)
        .map_err(EvalError::Harness)?;
    match verified.outcome {
        VerifyOutcome::Ok => Ok(()),
        VerifyOutcome::Unreachable => {
            warn!(
                namespace,
                provider = ?verified.provider,
                model = ?verified.model,
                detail = ?verified.detail,
                "namespace LLM credential verification was inconclusive; proceeding"
            );
            Ok(())
        }
        outcome => Err(EvalError::NotAResult(format!(
            "namespace '{namespace}' LLM credential verification returned {outcome:?}: {}",
            verified.detail.as_deref().unwrap_or("no provider detail")
        ))),
    }
}

fn is_loopback_registration_refusal(error: &HarnessError) -> bool {
    matches!(
        error,
        HarnessError::Sdk(BrainError::Server {
            code: ErrorCodeWire::PermissionDenied,
            message,
            ..
        }) if message.contains("requires a TLS, mTLS or loopback connection")
    )
}

fn loopback_registration_refusal_message(namespace: &str) -> String {
    format!(
        "namespace '{namespace}' has no credential and I could not register one from here: Brain only admits plaintext credential registration over TLS, mTLS, or loopback. A published Docker port is not loopback; run the eval in the engine's network namespace or against a host-local brain. This is a network-namespace restriction, not evidence that the key is bad."
    )
}

async fn ingest_sessions(
    harness: &BrainEvalHarness,
    inst: &EvalInstance,
    wait: WaitMode,
) -> IngestAggregate {
    let mut total_latency_ms = 0u64;
    let mut attempted = 0u64;
    let mut deduplicated = 0u64;
    let mut failed = false;
    let mut stored_ids: Vec<WireMemoryId> = Vec::new();
    let mut memory_lifecycles = Vec::new();
    let mut completion_observation_incomplete = false;
    let mut missing_llm_credential = false;

    for session in &inst.sessions {
        match harness.ingest_with_wait(&session.turns, wait).await {
            Ok(out) => {
                total_latency_ms = total_latency_ms.saturating_add(out.latency_ms);
                attempted = attempted.saturating_add(out.attempted);
                stored_ids.extend(out.stored_ids);
                memory_lifecycles.extend(out.memory_lifecycles);
                completion_observation_incomplete |= out.completion_incomplete;
                deduplicated = deduplicated.saturating_add(out.deduplicated);
            }
            Err(e) => {
                warn!(
                    session = %session.session_id,
                    error = %e,
                    "session ingest failed",
                );
                failed = true;
                if is_missing_llm_credential(&e) {
                    missing_llm_credential = true;
                    break;
                }
            }
        }
    }

    IngestAggregate {
        latency_ms: total_latency_ms,
        attempted,
        deduplicated,
        failed,
        stored_ids,
        memory_lifecycles,
        completion_observation_incomplete,
        missing_llm_credential,
    }
}

fn is_missing_llm_credential(error: &HarnessError) -> bool {
    matches!(error, HarnessError::Sdk(error) if error.is_llm_credential_missing())
}

/// Explain the namespace-wide precondition that makes a credential failure
/// different from an ordinary conversation ingest failure.
fn missing_llm_credential_message(namespace: &str) -> String {
    format!(
        "namespace '{namespace}' has no LLM credential; Brain refuses every write until one is registered because extraction and HyPE are mandatory. LLM_CREDENTIAL_PUT must be sent to brain-server over loopback, which is the only transport it accepts for a plaintext provider key. The existing wrapper that does this is brain-harness/.run/live/sidecar.sh"
    )
}

/// Select the benchmark-provided evidence text when the normalized gold
/// answer identifies it; the answer itself is the fallback for datasets whose
/// evidence is paraphrased rather than quoted.
fn oracle_cue(instance: &EvalInstance) -> &str {
    let answer = instance.answer.to_ascii_lowercase();
    instance
        .sessions
        .iter()
        .flat_map(|s| s.turns.iter())
        .find(|turn| turn.role == "user" && turn.content.to_ascii_lowercase().contains(&answer))
        .map_or(instance.answer.as_str(), |turn| turn.content.as_str())
}

/// Pair each question with the next instance, wrapping at the run boundary.
/// This makes the mutation arm reproducible and ensures a non-self memory
/// source whenever the run has more than one instance.
#[must_use]
fn shuffled_index(index: usize, instance_count: usize) -> Option<usize> {
    if instance_count < 2 {
        None
    } else {
        Some((index + 1) % instance_count)
    }
}

#[cfg(test)]
mod arm_tests {
    use super::{
        bracket_metric, bracket_retrieval_value, measured_at_or_below_floor, metrics_for_arm,
        shuffled_index,
    };
    use crate::bench::capability::Capability;
    use crate::bench::core::instance::QuestionType;
    use crate::bench::core::outcome::{AnswerKind, QuestionResult, Verdict};
    use crate::bench::report::shape::CapabilityBracketMetric;
    use crate::bench::score::metrics::{CapabilityCoverage, CapabilityMetrics};
    use crate::bench::score::retrieval::RetrievalStats;

    fn retrieval_question() -> QuestionResult {
        QuestionResult {
            question_id: "q".into(),
            question_type: QuestionType::SingleHop,
            dataset_category: None,
            question: "Where?".into(),
            ground_truth: "Berlin".into(),
            system_answer: String::new(),
            answer_kind: AnswerKind::Single,
            verdict: Verdict::NotJudged,
            score: 0.0,
            write_latency_ms: 0,
            read_latency_ms: 0,
            tokens_write: 0,
            tokens_read: 0,
            memories_retrieved: 1,
            retrieved_memory_contents: vec!["Berlin".into()],
            judge_reasoning: String::new(),
            context_supported: None,
            context_support_reasoning: String::new(),
            ingestion_failed: false,
            retrieval_failed: false,
            write_attempted: 0,
            write_stored: 0,
            write_deduplicated: 0,
        }
    }

    #[test]
    fn shuffled_pairing_is_deterministic_and_non_self() {
        assert_eq!(
            (0..4).map(|i| shuffled_index(i, 4)).collect::<Vec<_>>(),
            vec![Some(1), Some(2), Some(3), Some(0)]
        );
        assert_eq!(shuffled_index(0, 1), None);
    }

    #[test]
    fn retrieval_only_brackets_do_not_warn_on_unjudged_accuracy() {
        let metrics = CapabilityMetrics {
            capability: Capability::FactRecall,
            coverage: CapabilityCoverage::Covered,
            count: 1,
            graded_count: 0,
            accuracy: None,
            context_recall: None,
            retrieval: Some(RetrievalStats {
                recall_at_1: 1.0,
                ..RetrievalStats::default()
            }),
            low_confidence: true,
        };
        assert_eq!(
            bracket_metric(&metrics, true),
            Some(CapabilityBracketMetric::RetrievalRecallAt1)
        );
        assert_eq!(bracket_retrieval_value(&metrics), Some(1.0));
        assert!(!measured_at_or_below_floor(1.0, 0.0));
    }

    #[test]
    fn unavailable_retrieval_metric_produces_no_bracket_or_floor_warning() {
        let metrics = CapabilityMetrics {
            capability: Capability::TemporalReasoning,
            coverage: CapabilityCoverage::Covered,
            count: 1,
            graded_count: 0,
            accuracy: None,
            context_recall: None,
            retrieval: None,
            low_confidence: true,
        };
        assert_eq!(bracket_metric(&metrics, true), None);
        assert_eq!(bracket_retrieval_value(&metrics), None);
        assert!(!bracket_retrieval_value(&metrics)
            .zip(Some(0.0))
            .is_some_and(|(value, floor)| measured_at_or_below_floor(value, floor)));
    }

    #[test]
    fn measured_arm_retrieval_survives_other_arm_aggregation() {
        let measured = retrieval_question();
        let none = QuestionResult {
            retrieved_memory_contents: Vec::new(),
            memories_retrieved: 0,
            ..retrieval_question()
        };
        let one_arm = metrics_for_arm(std::slice::from_ref(&measured), &[]);
        let four_arms = metrics_for_arm(&[measured.clone(), none.clone(), none.clone()], &[]);
        let one_retrieval = one_arm.per_capability[0].retrieval.as_ref();
        let four_retrieval = four_arms.per_capability[0].retrieval.as_ref();
        assert_eq!(
            four_retrieval.map(|r| r.recall_at_1),
            one_retrieval.map(|r| r.recall_at_1)
        );
        assert_eq!(
            four_retrieval.map(|r| r.recall_at_5),
            one_retrieval.map(|r| r.recall_at_5)
        );
        assert_eq!(
            four_retrieval.map(|r| r.ndcg_at_5),
            one_retrieval.map(|r| r.ndcg_at_5)
        );
        assert_eq!(four_retrieval.map(|r| r.mrr), one_retrieval.map(|r| r.mrr));
    }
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
mod ingest_failure_tests {
    use super::{
        is_loopback_registration_refusal, is_missing_llm_credential,
        loopback_registration_refusal_message, missing_llm_credential_message,
    };
    use crate::client::harness::HarnessError;
    use brain_db_sdk::wire::types::{ErrorCategoryWire, ErrorCodeWire, ErrorResponse};
    use brain_db_sdk::BrainError;

    fn sdk_error(code: ErrorCodeWire) -> HarnessError {
        HarnessError::Sdk(BrainError::from_server(ErrorResponse {
            code,
            category: ErrorCategoryWire::Conflict,
            message: "test failure".to_owned(),
            details: None,
            retry_after_ms: None,
        }))
    }

    #[test]
    fn only_missing_credential_is_fatal() {
        assert!(is_missing_llm_credential(&sdk_error(
            ErrorCodeWire::LlmCredentialMissing
        )));
        assert!(!is_missing_llm_credential(&sdk_error(
            ErrorCodeWire::Internal
        )));
        assert!(!is_missing_llm_credential(&HarnessError::Sdk(
            BrainError::Closed
        )));
    }

    #[test]
    fn missing_credential_message_leads_with_namespace_and_action() {
        let message = missing_llm_credential_message("eval-test");
        assert!(message.starts_with("namespace 'eval-test'"));
        assert!(message.contains("Brain refuses every write"));
        assert!(message.contains("extraction and HyPE are mandatory"));
        assert!(message.contains("LLM_CREDENTIAL_PUT"));
        assert!(message.contains("loopback"));
        assert!(message.contains("brain-harness/.run/live/sidecar.sh"));
    }

    #[test]
    fn loopback_registration_refusal_is_distinct_and_actionable() {
        let error = HarnessError::Sdk(BrainError::from_server(ErrorResponse {
            code: ErrorCodeWire::PermissionDenied,
            category: ErrorCategoryWire::Authorization,
            message: "requires a TLS, mTLS or loopback connection".to_owned(),
            details: None,
            retry_after_ms: None,
        }));
        assert!(is_loopback_registration_refusal(&error));
        let message = loopback_registration_refusal_message("eval-test");
        assert!(message.contains("no credential and I could not register one from here"));
        assert!(message.contains("network-namespace"));
        assert!(message.contains("key is bad"));
    }
}

fn failed_question_result(
    inst: &EvalInstance,
    reason: String,
    ingest_failed: bool,
) -> QuestionResult {
    QuestionResult {
        question_id: inst.question_id.clone(),
        question_type: inst.question_type,
        dataset_category: inst.dataset_category.clone(),
        question: inst.question.clone(),
        ground_truth: inst.answer.clone(),
        system_answer: String::new(),
        answer_kind: AnswerKind::Error,
        verdict: Verdict::Incorrect,
        score: 0.0,
        write_latency_ms: 0,
        read_latency_ms: 0,
        tokens_write: 0,
        tokens_read: 0,
        memories_retrieved: 0,
        retrieved_memory_contents: Vec::new(),
        judge_reasoning: reason,
        context_supported: None,
        context_support_reasoning: String::new(),
        ingestion_failed: ingest_failed,
        retrieval_failed: !ingest_failed,
        write_attempted: 0,
        write_stored: 0,
        write_deduplicated: 0,
    }
}

/// The one place `AnswerKindWire` (wire type) converts to `AnswerKind`
/// (eval-only type, adds the `Error` state the wire can't represent) —
/// keeps `core` free of any SDK dependency.
fn answer_kind_from_wire(kind: AnswerKindWire) -> AnswerKind {
    match kind {
        AnswerKindWire::Single => AnswerKind::Single,
        AnswerKindWire::Many => AnswerKind::Many,
        AnswerKindWire::None => AnswerKind::None,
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
mod ordering_tests {
    use super::restore_instance_order;

    /// The determinism guarantee behind running conversations concurrently.
    ///
    /// `buffer_unordered` yields whichever group finishes first, so results
    /// arrive shuffled. If the report simply appended them, two runs of the
    /// same benchmark would order their questions differently and stop
    /// being diffable — the comparison a benchmark exists for.
    #[test]
    fn completion_order_does_not_survive_into_the_report() {
        // Groups finished 3rd, 1st, 2nd.
        let mut merged = vec![(7usize, "h"), (0, "a"), (3, "d")];
        restore_instance_order(&mut merged, |(i, _)| *i);
        assert_eq!(merged, vec![(0, "a"), (3, "d"), (7, "h")]);
    }

    #[test]
    fn any_completion_permutation_yields_the_same_order() {
        let canonical: Vec<(usize, u32)> = (0..8).map(|i| (i, i as u32 * 10)).collect();
        // Every rotation stands in for a different scheduling outcome.
        for rot in 0..canonical.len() {
            let mut shuffled = canonical.clone();
            shuffled.rotate_left(rot);
            restore_instance_order(&mut shuffled, |(i, _)| *i);
            assert_eq!(shuffled, canonical, "rotation {rot} must normalise");
        }
    }

    #[test]
    fn an_empty_run_is_not_a_special_case() {
        let mut merged: Vec<(usize, ())> = Vec::new();
        restore_instance_order(&mut merged, |(i, _)| *i);
        assert!(merged.is_empty());
    }

    #[test]
    fn ordering_is_by_instance_index_not_by_group() {
        // Two conversations interleave in instance order: a report grouped
        // by conversation would read 0,2,4,1,3,5 and silently reorder the
        // benchmark's own question sequence.
        let mut merged = vec![
            (1usize, "convB-q0"),
            (3, "convB-q1"),
            (5, "convB-q2"),
            (0, "convA-q0"),
            (2, "convA-q1"),
            (4, "convA-q2"),
        ];
        restore_instance_order(&mut merged, |(i, _)| *i);
        assert_eq!(
            merged.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4, 5]
        );
    }
}

#[cfg(test)]
mod graph_capture_tests {
    use super::{
        collect_graph_pages, graph_fetch_request, GraphFetchResponseFrame, GraphNode,
        GRAPH_FETCH_MAX_PAGES,
    };

    fn page(next_cursor: Vec<u8>, label: &str) -> GraphFetchResponseFrame {
        GraphFetchResponseFrame {
            nodes: vec![GraphNode {
                id: [label.as_bytes()[0]; 16],
                kind: 0,
                label: label.to_owned(),
                type_qname: "brain:Thing".to_owned(),
            }],
            edges: Vec::new(),
            next_cursor,
            is_final: false,
        }
    }

    #[test]
    fn pagination_concatenates_pages_and_deduplicates_rows() {
        let capture = collect_graph_pages(
            vec![
                Ok(page(vec![1], "a")),
                Ok(page(Vec::new(), "b")),
                Ok(page(Vec::new(), "a")),
            ],
            GRAPH_FETCH_MAX_PAGES,
        );
        assert!(capture.complete);
        assert_eq!(capture.nodes.len(), 2);
    }

    #[test]
    fn page_bound_marks_capture_incomplete() {
        let capture = collect_graph_pages(vec![Ok(page(vec![1], "a")), Ok(page(vec![2], "b"))], 2);
        assert!(!capture.complete);
        assert_eq!(capture.nodes.len(), 2);
    }

    #[test]
    fn fetch_error_preserves_prior_pages_and_message_without_propagating() {
        let capture = collect_graph_pages(
            vec![Ok(page(vec![1], "a")), Err("later page failed".to_owned())],
            GRAPH_FETCH_MAX_PAGES,
        );
        assert!(!capture.complete);
        assert_eq!(capture.nodes.len(), 1);
        assert_eq!(capture.nodes[0].label, "a");
        assert!(capture.edges.is_empty());
        assert_eq!(capture.error.as_deref(), Some("later page failed"));
    }

    #[test]
    fn memory_edges_are_never_requested_without_memories() {
        let request = graph_fetch_request(Vec::new());
        assert!(!request.include_memories);
        assert!(!request.include_memory_edges);
    }
}
