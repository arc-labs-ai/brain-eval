//! The evaluation engine: drives a benchmark end-to-end and produces a
//! [`BenchmarkReport`].
//!
//! For each selected conversation a pass opens the space its target names,
//! ingests the conversation's sessions in order, waits until the writes
//! settle, then recalls with each question as the cue, synthesises an
//! answer from the top-K hits and judges it against the ground truth.
//! Instances sharing a non-empty `conversation_id` are ingested once per
//! conversation and queried multiple times — the LongMemEval / LoCoMo
//! shape. The phases of a pass live in [`pass`].

mod access;
mod assemble;
mod capture;
mod datasets_dir;
mod guards;
mod ingest;
mod latency;
mod manifest_publication;
mod measured;
mod observed;
mod pass;
mod prepared;
mod pressure;
mod progress;
mod provision;
mod read;
mod repeat;
mod scheduler;
mod scoring;
mod sizing;
pub mod target;

pub use capture::capture_conversation_graph;
pub use datasets_dir::{datasets_dir, DatasetsDir, DATASETS_DIR_VAR};
pub use latency::LatencyPass;
pub use prepared::PreparedDataset;
pub use scheduler::{PoolConfig, PoolLimits};
pub use sizing::execution_policies;

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use tracing::warn;

use self::access::{ConversationAccess, RunAccess};
use self::assemble::{
    bracket_metric, bracket_value, incomplete_derivation_counts, memory_lifecycle_report,
    metrics_for_arm, restore_instance_order,
};
use self::ingest::{failed_question_result, failed_record, ingest_sessions, ConvWrite};
use self::manifest_publication::ManifestPublisher;
use self::measured::MeasuredRows;
use self::pass::{ConversationPlan, CorpusLedger, PlannedSpace, Provisioned, RunPass};
use self::progress::ProgressState;
use self::provision::{delegated_credential_refusal, missing_llm_credential_message};
use self::read::{shuffled_index, verify_memory_list, GradingSpend};
use self::scoring::Scoring;
use self::target::{SpaceSource, TargetSource};
use crate::bench::config::{DelegatedRunConfig, EvalArm, IngestWaitMode, RunConfig};
use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::EvalInstance;
use crate::bench::core::outcome::{JudgeResult, QuestionResult, SupportGrade};
use crate::bench::report::baselines::CompetitorBaselines;
use crate::bench::report::run_report::{
    ConversationWrite, ExtractionHealth, FailureAttribution, MemoryExtraction, QuestionRecord,
    ReadReport, RunMetadata, RunMode, RunReport, WriteReport,
};
use crate::bench::report::shape::{
    measured_at_or_below_floor, ArmReport, BenchmarkReport, CapabilityBracket, ContractEvidence,
    DerivationObservations, IngestObservations, TaskCompleteness,
};
use crate::bench::score::metrics::{compute_full_metrics, ConversationWriteCounts};
use crate::bench::score::stats::{aggregate_stage_latency, StageLatencySample};
use crate::bench::space_manifest::ConversationIngest;
use crate::bench::synthesize::SynthOutput;
use crate::client::drain::{
    drain_write_path_declared, merge_declared_stages, observe_write_path_with_scrapes,
    DeclaredStageLedger, DRAIN_MAX_WAIT,
};
use crate::client::harness::{CheckedService, HarnessError, RecallOutcome};
use crate::client::metrics::PrometheusMetrics;
use crate::config::Redactor;
use crate::llm::{LlmClientConfigError, ProviderBinding};
use crate::run::{Event, Failure, Journal, Phase, Unit, UnitState};
use brain_db_sdk::wire::types::WaitMode;

/// Drives a benchmark to completion and produces a [`BenchmarkReport`].
pub struct EvalRunner {
    config: RunConfig,
    competitor_fn: CompetitorBaselines,
    scoring: Result<Scoring, Arc<LlmClientConfigError>>,
    manifest_publisher: ManifestPublisher,
    access: RunAccess,
    journal: Option<Journal>,
    pools: Option<PoolLimits>,
}

impl EvalRunner {
    /// New runner with explicit config and competitor table.
    #[must_use]
    pub fn new(config: RunConfig, competitor_fn: CompetitorBaselines) -> Self {
        let scoring = if config.retrieval_only || config.verify_memory_list {
            Ok(Scoring::heuristic())
        } else {
            Scoring::from_env().map_err(Arc::new)
        };
        Self {
            config,
            competitor_fn,
            scoring,
            access: RunAccess::Direct,
            journal: None,
            pools: None,
            manifest_publisher: ManifestPublisher::new(),
        }
    }

    /// Bind a run to its checked service, the spaces its target names and
    /// its resolved evaluator settings.
    ///
    /// # Errors
    /// Refuses a configured namespace the service does not act in, and
    /// scoring the build cannot run.
    pub fn new_delegated(
        config: DelegatedRunConfig,
        competitor_fn: CompetitorBaselines,
        (service, target): (CheckedService, TargetSource),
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
            journal: None,
            pools: None,
            access: RunAccess::Delegated {
                service,
                target: Arc::new(target),
                metrics_url: metrics_url.map(Arc::new),
            },
        })
    }

    /// Attach the durable observation channel to this run and each repetition.
    #[must_use]
    pub fn with_journal(mut self, journal: Journal) -> Self {
        if let Ok(scoring) = &mut self.scoring {
            scoring.observe_retries(&journal);
        }
        self.journal = Some(journal);
        self
    }

    /// Configure the independent admission pools for the delegated run.
    #[must_use]
    pub fn with_pools(mut self, pools: PoolLimits) -> Self {
        if let Ok(scoring) = &mut self.scoring {
            scoring.limit_provider(&pools);
        }
        self.pools = Some(pools);
        self
    }

    async fn phase(&self, phase: Phase) -> Result<(), EvalError> {
        if let Some(journal) = &self.journal {
            journal.record(Event::PhaseChanged { phase }).await?;
        }
        Ok(())
    }

    /// The runner of one pass with `config`; `target` replaces the run's
    /// target for that pass.
    fn for_pass(&self, config: RunConfig, scoring: &Scoring, target: Option<TargetSource>) -> Self {
        let access = match (&self.access, target) {
            (
                RunAccess::Delegated {
                    service,
                    metrics_url,
                    ..
                },
                Some(target),
            ) => RunAccess::Delegated {
                service: service.clone(),
                target: Arc::new(target),
                metrics_url: metrics_url.clone(),
            },
            (access, _) => access.clone(),
        };
        Self {
            config,
            competitor_fn: self.competitor_fn,
            scoring: Ok(scoring.for_pass()),
            manifest_publisher: self.manifest_publisher.clone(),
            access,
            journal: self.journal.clone(),
            pools: self.pools,
        }
    }

    /// The target of a pass that ingests the corpus and records it at
    /// `manifest`.
    fn recording(&self, manifest: &std::path::Path) -> Option<TargetSource> {
        match &self.access {
            RunAccess::Delegated { target, .. } => target.recording(manifest.to_owned()),
            RunAccess::Direct => None,
        }
    }

    /// The target of a pass that reads the corpus recorded at `manifest`.
    fn replaying(&self, manifest: &std::path::Path) -> Option<TargetSource> {
        self.access
            .delegated()
            .then(|| TargetSource::replaying(manifest.to_owned()))
    }

    /// The redactor of the run's journal.
    fn redactor(&self) -> Redactor {
        self.journal
            .as_ref()
            .map(|journal| journal.redactor().clone())
            .unwrap_or_default()
    }

    fn scoring(&self) -> Result<&Scoring, EvalError> {
        self.scoring
            .as_ref()
            .map_err(|error| EvalError::ScoringConfiguration(Arc::clone(error)))
    }

    /// Check the stored scoring setup result before preparing a dataset.
    ///
    /// # Errors
    /// The scoring configuration error.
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
            .synth_answer(instance, outcome, cap)
            .await
    }

    /// Score one answer.
    async fn judge_answer(
        &self,
        instance: &EvalInstance,
        system_answer: &str,
    ) -> (JudgeResult, bool) {
        self.active_scoring()
            .judge_answer(instance, system_answer)
            .await
    }

    /// Answer-supporting context recall — see [`crate::bench::Judge::grade_support`].
    async fn judge_support(&self, instance: &EvalInstance, retrieved: &[String]) -> SupportGrade {
        self.active_scoring()
            .judge_support(instance, retrieved)
            .await
    }

    async fn run_once<'run>(
        &'run self,
        benchmark: &'run dyn Benchmark,
        dataset: &'run PreparedDataset,
        ingest_wait: IngestWaitMode,
        repetition: usize,
        repetitions: usize,
    ) -> Result<(BenchmarkReport, RunReport), EvalError> {
        let provisioned = RunPass::plan(
            self,
            benchmark,
            dataset,
            ingest_wait,
            (repetition, repetitions),
        )?
        .provision()
        .await?;
        let (run, provisioned) = provisioned.into_parts();
        let Provisioned {
            mut meta,
            conversations: planned,
            ledger: mut persist,
            read_only: is_read_only,
            foreign_spaces,
            progress,
            progress_arm,
            full_trace,
            drain_metrics_addr,
        } = provisioned;
        let instances = dataset.instances();
        let concurrency = run.concurrency();
        let pass = run.pass();
        let encode_wait = WaitMode::Ack;
        let delegated = self.access.delegated();
        let groups = dataset.groups();

        let mut question_results: Vec<QuestionResult> = Vec::with_capacity(instances.len());
        // Exhaustive run-report accumulators, filled alongside the summary
        // results and assembled into the `*.run.json` artifact at the end.
        let mut conversation_writes: Vec<ConversationWrite> = Vec::new();
        let mut conversation_write_counts: Vec<ConversationWriteCounts> =
            Vec::with_capacity(groups.len());
        let mut ingest_failed_conversations = 0usize;
        let mut ingest_failure_cause: Option<String> = None;
        let mut question_records: Vec<QuestionRecord> = Vec::with_capacity(instances.len());
        // What this run's writes declared outstanding at ENCODE and how much
        // of it the completion stream reported, accumulated over every
        // conversation for the write-path diagnostic.
        let mut declared_stages = Some(DeclaredStageLedger::default());

        // What phase 1 (connect + ingest) hands to phase 2 (read back and
        // judge). The connection is deliberately NOT carried: phase 2
        // reconnects on the cached token, so a run of N conversations never
        // holds N sockets at once.
        struct Prepared<'a> {
            conv_key: String,
            idxs: Vec<usize>,
            access: ConversationAccess<'a>,
            cw: ConvWrite,
            settlement: tokio::sync::OwnedSemaphorePermit,
        }
        // Whether any conversation actually wrote. A read-only run ingests
        // nothing, so it has no write-side extraction health to scrape.
        let mut ingested_any = false;

        if !is_read_only {
            self.phase(Phase::Writing).await?;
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
            settlement: Option<tokio::sync::OwnedSemaphorePermit>,
        }

        let limits = self.pools.unwrap_or_else(|| {
            PoolConfig::default().resolve(
                NonZeroUsize::new(concurrency).unwrap_or(NonZeroUsize::MIN),
                None,
            )
        });
        let scheduler =
            scheduler::Scheduler::new(limits, self.config.question_error_limit.is_some());
        let scheduler = &scheduler;
        let admission = pressure::WriteAdmission::new(scheduler.writes());
        let admission = &admission;
        let latency_targets = if self.journal.is_some() && !self.config.verify_memory_list {
            latency::sample_questions(instances.len(), limits.latency_samples())
                .collect::<std::collections::BTreeSet<_>>()
        } else {
            Default::default()
        };
        let latency_targets = &latency_targets;
        let progress_ref = &progress;
        let question_errors = AtomicUsize::new(0);
        let record_question_error = |record: &QuestionRecord| -> Result<(), EvalError> {
            if let Some(limit) = self.config.question_error_limit {
                if (record.result.ingestion_failed || record.result.retrieval_failed)
                    && question_errors.fetch_add(1, Ordering::Relaxed) + 1 >= limit.get()
                {
                    return Err(EvalError::Pipeline(format!(
                        "stopped after {limit} question errors; see the live progress and logs"
                    )));
                }
            }
            Ok(())
        };
        let first_ack = tokio::sync::Semaphore::new(0);
        if !delegated || is_read_only {
            first_ack.close();
        }
        let first_ack = &first_ack;
        let ingest_conversation = |(
            ordinal,
            ConversationPlan {
                conv_key,
                idxs,
                space,
            },
        )| async move {
            if ordinal != 0 {
                let _ = first_ack.acquire().await;
            }
            let slots =
                scheduler::ConversationSlots::new(scheduler, admission, admission.enter().await);
            let phase = if is_read_only {
                ProgressState::CheckingAccess
            } else {
                ProgressState::Ingesting
            };
            progress_ref.advance(&idxs, phase).await;
            let journal = self
                .journal
                .as_ref()
                .map(|journal| journal.space(pass, &conv_key));
            if let Some(journal) = &journal {
                journal
                    .record(|space| Event::UnitStarted {
                        space,
                        unit: Unit::Provision,
                    })
                    .await?;
            }

            let provisioned = journal
                .as_ref()
                .is_some_and(|journal| journal.previous(Unit::Provision) == Some(UnitState::Done));
            let (access, creates) = match space {
                PlannedSpace::Target { service, plan } => {
                    let RunAccess::Delegated { target, .. } = &self.access else {
                        unreachable!("a target plan belongs to a delegated run");
                    };
                    let opened = target.open(plan, journal.as_ref()).await?;
                    let creates = opened.creates();
                    let selector = opened.selector().to_owned();
                    (
                        Ok(ConversationAccess::Delegated { service, selector }),
                        creates,
                    )
                }
                PlannedSpace::Direct(access) => (access, !is_read_only),
            };
            if let (Some(journal), Ok(ConversationAccess::Delegated { selector, .. })) =
                (&journal, &access)
            {
                let name = crate::run::NATIVE_SELECTOR.to_owned();
                if let Some(previous) = journal.find::<String>(name.clone()).await? {
                    if previous != *selector {
                        return Err(EvalError::Pipeline(format!(
                            "conversation {conv_key} selector differs from the original attempt"
                        )));
                    }
                } else {
                    journal.save(name, selector.clone()).await?;
                }
            }
            let (access, cw, failure, server_version) = match access {
                Err(reason) => (None, ConvWrite::skipped(), Some(reason.to_owned()), None),
                Ok(access) => match access.connect(self.config.endpoint).await {
                    Err(error) if delegated => {
                        if let Some(journal) = &journal {
                            journal.fail(Unit::Provision, Failure::Provision).await?;
                        }
                        return Err(EvalError::Harness(error));
                    }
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
                        let creation = if !creates || provisioned {
                            Ok(false)
                        } else {
                            harness.create_space().await
                        };
                        let cw = if is_read_only || creation.is_err() {
                            ConvWrite::skipped()
                        } else {
                            if let Some(journal) = &journal {
                                journal
                                    .record(|space| Event::UnitDone {
                                        space,
                                        unit: Unit::Provision,
                                    })
                                    .await?;
                            }
                            let cached = match &journal {
                                Some(journal) if journal.resuming() => {
                                    journal.find("ingest.json".into()).await?
                                }
                                _ => None,
                            };
                            if let Some(cached) = cached {
                                cached
                            } else {
                                let ingest = ingest_sessions(
                                    &harness,
                                    &instances[idxs[0]],
                                    encode_wait,
                                    journal.as_ref(),
                                    (ordinal == 0).then_some(first_ack),
                                    &slots,
                                )
                                .await;
                                if ingest.missing_llm_credential() {
                                    return Err(if delegated {
                                        delegated_credential_refusal(&self.config.namespace)
                                    } else {
                                        EvalError::NotAResult(missing_llm_credential_message(
                                            &self.config.namespace,
                                        ))
                                    });
                                }
                                let writes = ConvWrite::from_ingest(ingest);
                                if let Some(journal) = journal.as_ref().filter(|_| {
                                    !writes.ingest_failed()
                                        && !writes.completion_observation_incomplete()
                                }) {
                                    let writes =
                                        journal.save_evidence("ingest.json".into(), writes).await?;
                                    journal
                                        .record(|space| Event::UnitDone {
                                            space,
                                            unit: Unit::Ingest,
                                        })
                                        .await?;
                                    writes
                                } else {
                                    writes
                                }
                            }
                        };
                        let server_version = Some(harness.server_id().to_owned());
                        if let Err(error) = harness.close().await {
                            if delegated {
                                return Err(EvalError::Harness(error));
                            }
                            warn!(%error, "harness close failed");
                        }
                        match creation {
                            Ok(_) => (Some(access), cw, None, server_version),
                            Err(error) => {
                                if let HarnessError::SpaceCreate(source) = &error {
                                    if source.is_overloaded() {
                                        admission.overload(source.retry_after());
                                    }
                                }
                                warn!(conversation = %conv_key, %error, "space creation failed");
                                (None, cw, Some(error.to_string()), server_version)
                            }
                        }
                    }
                },
            };
            if let Some(journal) = &journal {
                if access.is_none() || failure.is_some() {
                    journal.fail(Unit::Provision, Failure::Provision).await?;
                } else if is_read_only {
                    journal
                        .record(|space| Event::UnitDone {
                            space,
                            unit: Unit::Provision,
                        })
                        .await?;
                }
            }
            let failed_records = if access.is_none() || failure.is_some() {
                let reason = failure.as_deref().unwrap_or("conversation unavailable");
                let mut records = Vec::with_capacity(idxs.len());
                for &idx in &idxs {
                    let record = failed_record(failed_question_result(
                        &instances[idx],
                        reason.to_owned(),
                        true,
                    ));
                    observed::question_finished(
                        journal.as_ref(),
                        idx,
                        &record.result,
                        Some(Failure::Provision),
                    )
                    .await?;
                    let record = progress_ref.finish(idx, record).await;
                    record_question_error(&record)?;
                    records.push(record);
                }
                records
            } else {
                progress_ref
                    .advance(&idxs, ProgressState::AwaitingRead)
                    .await;
                Vec::new()
            };
            if ordinal == 0 {
                first_ack.close();
            }
            let settlement = if access.is_some() && failure.is_none() {
                Some(slots.into_settlement().await)
            } else {
                None
            };
            Ok(IngestOutcome {
                conv_key,
                idxs,
                access,
                cw,
                failure,
                server_version,
                failed_records,
                settlement,
            })
        };

        use futures::{stream::FuturesUnordered, StreamExt as _};
        let mut remaining = planned.into_iter().enumerate().map(ingest_conversation);
        let ingesting_run = !is_read_only;
        let mut discovered_version = None;
        let mut lifecycle_observed = None;
        let mut prepare = |outcome: Result<IngestOutcome<'run>, EvalError>| -> Result<Option<Prepared<'run>>, EvalError> {
            let mut o = outcome?;
            if !is_read_only && o.cw.attempted() > 0 {
                lifecycle_observed = Some(lifecycle_observed.unwrap_or(true) && o.cw.stage_events_subscribed());
            }
            if discovered_version.is_none() {
                discovered_version = o.server_version.take();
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
                persist.record_written(
                    &o.conv_key,
                    o.access.as_ref(),
                    ConversationIngest {
                        attempted: o.cw.attempted(),
                        stored: o.cw.stored(),
                        failed: o.cw.ingest_failed() || o.failure.is_some(),
                    },
                )?;
            }
            declared_stages =
                merge_declared_stages(declared_stages.take(), o.cw.take_declared_stages());
            match (o.access, o.failure) {
                (Some(access), None) => {
                    if !is_read_only {
                        ingested_any = true;
                    }
                    Ok(Some(Prepared {
                        conv_key: o.conv_key,
                        idxs: o.idxs,
                        access,
                        cw: o.cw,
                        settlement: o.settlement.expect("accepted ingest owns its settlement permit"),
                    }))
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
                    Ok(None)
                }
            }
        };

        let settling_started = AtomicBool::new(false);
        let settling_started = &settling_started;
        let reading_started = AtomicBool::new(false);
        let reading_started = &reading_started;

        struct GroupOutcome<'run> {
            latency: Vec<(usize, ConversationAccess<'run>)>,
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

        let evaluate = |pre: Prepared<'run>| async move {
            let conv_key = pre.conv_key.as_str();
            let journal = self
                .journal
                .as_ref()
                .map(|journal| journal.space(pass, conv_key));
            let idxs = pre.idxs.as_slice();
            let cw = pre.cw;
            let mut out = GroupOutcome {
                latency: Vec::new(),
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
                        record_question_error(&record)?;
                        out.skipped_records.push((idx, record));
                    }
                    return Ok::<_, EvalError>(out);
                }
            };

            if !settling_started.swap(true, Ordering::Relaxed) {
                self.phase(Phase::Settling).await?;
            }
            let already_settled = journal
                .as_ref()
                .is_some_and(|journal| journal.previous(Unit::Settle) == Some(UnitState::Done));
            // A read target reads whatever the named space holds: failed
            // writes there are a data-quality note on each question record,
            // not a barrier.
            let status_only_diagnostic = foreign_spaces
                || (self.config.retrieval_only && !is_read_only && !cw.stage_events_subscribed());
            let write_settlement = if !cw.ingest_failed() && !already_settled {
                let target = cw
                    .memory_lifecycles()
                    .iter()
                    .map(|write| write.lsn)
                    .max()
                    .filter(|&lsn| lsn != 0);
                let all_terminals_observed = cw
                    .memory_lifecycles()
                    .iter()
                    .all(|write| write.lsn == 0 || write.terminal().is_some());
                if let Some(journal) = &journal {
                    journal
                        .record(|space| Event::UnitStarted {
                            space,
                            unit: Unit::Settle,
                        })
                        .await?;
                }
                let wait = harness
                    .wait_for_question_context(target, DRAIN_MAX_WAIT)
                    .await;
                if cw.completion_observation_incomplete() && !all_terminals_observed {
                    if let Some(journal) = &journal {
                        journal.fail(Unit::Settle, Failure::Settlement).await?;
                    }
                    return Err(EvalError::Pipeline(format!(
                        "conversation {conv_key} has writes without terminal lifecycle evidence",
                    )));
                }
                if let Some(journal) = &journal {
                    match &wait {
                        Ok(status) if status_only_diagnostic => {
                            if status.failed_writes != 0 {
                                journal
                                    .save("diagnostic-status.json".into(), status.clone())
                                    .await?;
                            }
                            journal
                                .record(|space| Event::DiagnosticSpaceDrained { space })
                                .await?;
                        }
                        Ok(status)
                            if status.failed_writes == 0
                                && status.settled_through_lsn
                                    >= target.unwrap_or(status.accepted_write_lsn) =>
                        {
                            journal
                                .record(|space| Event::SpaceSettled { space })
                                .await?;
                        }
                        _ => journal.fail(Unit::Settle, Failure::Settlement).await?,
                    }
                }
                let status = wait.map_err(|source| EvalError::Settlement {
                    conversation: conv_key.to_owned(),
                    source,
                })?;
                (status.failed_writes != 0).then_some(status)
            } else if let Some(journal) = journal
                .as_ref()
                .filter(|_| already_settled && status_only_diagnostic)
            {
                journal.find("diagnostic-status.json".into()).await?
            } else {
                None
            };

            drop(pre.settlement);
            if let (true, Some(status)) = (foreign_spaces, &write_settlement) {
                println!(
                    "eval: read target data-quality note — conversation {conv_key} space has \
                     {} failed writes; reading it as is",
                    status.failed_writes
                );
            }
            if delegated && !status_only_diagnostic && write_settlement.is_some() {
                return Err(EvalError::Pipeline(format!(
                    "conversation {conv_key} has failed writes at the settlement barrier",
                )));
            }

            let settled = (!cw.ingest_failed()).then(|| scheduler::SettledSpace::new(&harness));
            // ---- MEMORY_LIST verification (opt-in) ----
            if self.config.verify_memory_list && !cw.ingest_failed() {
                let redactor = self.redactor();
                verify_memory_list(
                    &harness,
                    conv_key,
                    cw.stored(),
                    delegated.then_some(cw.stored_ids()),
                    &redactor,
                )
                .await;
            }

            // ---- per-question retrieval + judging ----
            if !self.config.verify_memory_list {
                if journal.is_some() && !reading_started.swap(true, Ordering::Relaxed) {
                    self.phase(Phase::Reading).await?;
                }
                let question = |&idx: &usize| {
                    let cw = &cw;
                    let settled = settled.as_ref();
                    let journal = journal.as_ref();
                    let write_settlement = &write_settlement;
                    async move {
                        let _chain = scheduler.question().await;
                        let mut measured = None;

                        let mut arms = Vec::new();
                        let mut grading = GradingSpend::default();
                        progress_ref.advance(&[idx], ProgressState::Reading).await;
                        if cw.ingest_failed() {
                            let mut result = failed_question_result(
                                &instances[idx],
                                "conversation ingest failed".into(),
                                true,
                            );
                            result.write_latency_ms = cw.latency_ms();
                            result.write_attempted = cw.attempted();
                            result.write_stored = cw.stored();
                            result.write_deduplicated = cw.deduplicated();
                            observed::question_finished(
                                journal,
                                idx,
                                &result,
                                Some(Failure::Write),
                            )
                            .await?;
                            let record = progress_ref.finish(idx, failed_record(result)).await;
                            record_question_error(&record)?;
                            return Ok((idx, measured, Some(record), arms, grading));
                        }
                        let mut control_evidence = None;
                        for &arm in &self.config.arms {
                            let run = read::run_question(
                                self,
                                settled.expect("ingest and settlement precede questions"),
                                scheduler,
                                &instances[idx],
                                arm,
                                shuffled_index(idx, instances.len()).and_then(|i| instances.get(i)),
                                cw.latency_ms(),
                                cw.attempted(),
                                cw.stored(),
                                cw.deduplicated(),
                                cw.ingest_failed(),
                                full_trace,
                                journal.map(|journal| (journal, idx)),
                                progress_arm == Some(arm),
                            )
                            .await?;
                            // Every arm is graded, so every arm's grading is
                            // billed: counting only the measured arm would
                            // report a fraction of what the run actually spent.
                            grading.question(&run);
                            if arm == EvalArm::Measured {
                                let (mut record, result) = run.into_record_and_result();
                                record.write_settlement = write_settlement.clone();
                                observed::question_finished(
                                    journal,
                                    idx,
                                    &record.result,
                                    record.result.retrieval_failed.then_some(Failure::Recall),
                                )
                                .await?;
                                let record = progress_ref.finish_arm(idx, record, arm).await;
                                record_question_error(&record)?;
                                measured = Some((record, result));
                            } else {
                                let result = if Some(arm) == progress_arm {
                                    let (mut record, result) = run.into_record_and_result();
                                    record.write_settlement = write_settlement.clone();
                                    control_evidence = Some((record, arm));
                                    result
                                } else {
                                    run.into_result()
                                };
                                arms.push((arm, result));
                            }
                        }
                        if let Some((record, arm)) = control_evidence {
                            observed::question_finished(
                                journal,
                                idx,
                                &record.result,
                                record.result.retrieval_failed.then_some(Failure::Recall),
                            )
                            .await?;
                            let record = progress_ref.finish_arm(idx, record, arm).await;
                            record_question_error(&record)?;
                        }
                        Ok::<_, EvalError>((idx, measured, None, arms, grading))
                    }
                };
                let mut questions = futures::stream::iter(idxs.iter().map(question))
                    .buffer_unordered(scheduler.question_window());
                while let Some(question) = questions.next().await {
                    let (idx, measured, skipped, arms, grading) = question?;
                    out.grading.merge(grading);
                    if let Some((record, result)) = measured {
                        if latency_targets.contains(&idx) && !result.retrieval_failed {
                            out.latency.push((idx, pre.access.clone()));
                        }
                        out.measured.push(idx, record, result);
                    }
                    if let Some(record) = skipped {
                        out.skipped_records.push((idx, record));
                    }
                    for (arm, result) in arms {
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
                let graph_capture = if full_trace
                    && !cw.ingest_failed()
                    && (!self.config.verify_memory_list
                        || (!cw.completion_observation_incomplete()
                            && cw
                                .memory_lifecycles()
                                .iter()
                                .all(|write| write.is_settled())))
                {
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
                                    memory_id: format!("conversation:{conv_key}"),
                                    graph,
                                }],
                                complete,
                                error,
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
                    stored_memory_ids: cw.stored_ids().iter().map(ToString::to_string).collect(),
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
                        .map(|lifecycle| lifecycle.unobserved_pending_stage_count())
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
            if let Some(journal) = &journal {
                journal
                    .record(|space| Event::UnitDone {
                        space,
                        unit: Unit::Score,
                    })
                    .await?;
            }
            Ok(out)
        };

        let mut writes = FuturesUnordered::new();
        let mut ready = std::collections::VecDeque::new();
        let mut outcomes = FuturesUnordered::new();
        // Merge as each group finishes, then restore stable conversation and
        // question order before publishing.
        let mut serial_samples = Vec::new();
        let mut measured = MeasuredRows::default();
        let mut skipped_records = Vec::new();
        let mut arm_results: BTreeMap<EvalArm, Vec<QuestionResult>> = BTreeMap::new();
        let mut grading = GradingSpend::default();
        let metrics = match &self.access {
            RunAccess::Delegated {
                metrics_url: Some(url),
                ..
            } if !is_read_only => crate::client::drain::ResolvedMetrics::new(url),
            _ => None,
        };
        let mut pressure = std::pin::pin!(admission.watch(metrics, self.journal.as_ref()));
        loop {
            while outcomes.len() < scheduler.conversations() {
                let Some(conversation) = ready.pop_front() else {
                    break;
                };
                outcomes.push(evaluate(conversation));
            }
            while scheduler.can_admit_ingest(writes.len(), ready.len(), outcomes.len()) {
                let Some(conversation) = remaining.next() else {
                    break;
                };
                writes.push(conversation);
            }
            if writes.is_empty() && outcomes.is_empty() {
                break;
            }
            let o = tokio::select! {
                result = writes.next(), if !writes.is_empty() => {
                    let result = result.expect("active ingest stream");
                    if let Some(conversation) = prepare(result)? {
                        ready.push_back(conversation);
                    }
                    continue;
                }
                outcome = outcomes.next(), if !outcomes.is_empty() =>
                    outcome.expect("active question streams")?,
                result = &mut pressure => { result?; unreachable!("pressure sampler runs until dropped") }
            };
            if let Some(cwrite) = o.conversation_write {
                conversation_writes.push(cwrite);
            }
            serial_samples.extend(o.latency);
            grading.merge(o.grading);
            conversation_write_counts.push(o.write_counts);
            measured.append(o.measured);
            skipped_records.extend(o.skipped_records);
            for (arm, results) in o.arm_results {
                arm_results.entry(arm).or_default().extend(results);
            }
        }
        if meta.server_version.starts_with("unknown") {
            meta = meta
                .with_server_version(discovered_version)
                .map_err(|error| {
                    EvalError::Pipeline(format!("raw report assembly refused: {error}"))
                })?;
        }
        let serial_latency =
            if let Some(journal) = self.journal.as_ref().filter(|_| !serial_samples.is_empty()) {
                self.phase(Phase::MeasuringLatency).await?;
                serial_samples.sort_by_key(|(idx, _)| *idx);
                let mut latency = LatencyPass::new(scheduler.read_concurrency());
                for (idx, access) in serial_samples {
                    let instance = &instances[idx];
                    let harness = access.connect(self.config.endpoint).await?;
                    let recall = harness
                        .recall_with_trace(&instance.question, self.config.max_results, full_trace)
                        .await;
                    harness.close().await?;
                    latency.record(
                        instance.question_id.clone(),
                        recall.ok().map(|(outcome, _)| outcome.latency_ms),
                    );
                }
                let latency = latency.summarize();
                journal.publish_latency(pass, latency.clone()).await?;
                Some(latency)
            } else {
                None
            };
        progress.finish_publication().await;
        self.phase(Phase::Scoring).await?;
        conversation_writes.sort_by(|a, b| a.conversation_id.cmp(&b.conversation_id));
        let mut measured_metrics = (!measured.is_empty())
            .then(|| metrics_for_arm(measured.results(), &conversation_write_counts));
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
        meta.judge_heuristic_fallbacks = grading.heuristic_fallbacks();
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
        let mut delegated_extraction = None;
        let drain = match &self.access {
            RunAccess::Delegated { metrics_url, .. } if !is_read_only && ingested_any => Some(
                observe_write_path_with_scrapes(
                    metrics_url.as_deref(),
                    "all-conversations",
                    declared_stages.as_ref(),
                    |sample| {
                        ExtractionHealth::record_observation(&mut delegated_extraction, sample)
                    },
                )
                .await,
            ),
            RunAccess::Direct if ingested_any => match drain_metrics_addr {
                Some(addr) => Some(
                    drain_write_path_declared(addr, "all-conversations", declared_stages.as_ref())
                        .await,
                ),
                None => None,
            },
            _ => None,
        };
        // Extraction health is a run-level snapshot of cumulative server-wide
        // counters. Delegated runs retain the latest scrape with extraction evidence.
        let extraction = if delegated {
            delegated_extraction
        } else if !is_read_only {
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
            drain: drain.map(|outcome| outcome.stats),
            stage_latency,
        };
        report = attach_write_evidence(report, &write, &mut persist)?;
        let run_report = RunReport::new(
            run_meta,
            write,
            ReadReport {
                per_question: question_records,
                failure_attribution,
                ..ReadReport::default()
            },
            report.metrics.clone(),
            competitors,
        );

        let report = report
            .with_recall_measurement(
                self.journal.as_ref().map(|_| scheduler.read_concurrency()),
                serial_latency,
            )
            .with_lifecycle_attestation(lifecycle_observed);
        persist.publish(&self.manifest_publisher).await?;

        Ok((report, run_report))
    }
}

fn attach_write_evidence(
    report: BenchmarkReport,
    write: &WriteReport,
    ledger: &mut CorpusLedger,
) -> Result<BenchmarkReport, EvalError> {
    let report = report
        .with_write_stage_latency(write.stage_latency.clone())
        .and_then(|report| report.with_drain(write.drain.clone()))
        .and_then(|report| report.with_extraction(write.extraction.clone()))
        .map_err(|error| EvalError::Pipeline(format!("raw report assembly refused: {error}")))?;
    ledger.record_drain(write.drain.as_ref());
    Ok(report)
}

#[cfg(test)]
mod write_evidence_tests {
    use super::*;
    use crate::bench::config::RepeatScope;
    use crate::bench::report::shape::RepetitionBlockReason;
    use crate::bench::space_manifest::{CorpusFingerprint, SpaceManifest};
    use crate::client::drain::{DrainBarrierStats, DrainVerdict};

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
        let manifest = SpaceManifest::new_delegated(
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

        let mut ledger = CorpusLedger::Direct {
            manifest: Box::new(manifest),
            path: std::path::PathBuf::from("unused-manifest.json"),
        };
        let summary =
            attach_write_evidence(report, &write, &mut ledger).expect("attach write evidence");
        let CorpusLedger::Direct { manifest, .. } = ledger else {
            unreachable!("the ledger stays a direct manifest");
        };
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
