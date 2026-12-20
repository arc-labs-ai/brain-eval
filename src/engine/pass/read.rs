//! A settled conversation's read: every selected question is recalled,
//! answered and graded under each arm, then the conversation's write is
//! ledgered with its graph, the connection is closed and the space's score
//! unit is journaled.
//!
//! Measured retrieval always precedes the graph capture: the export is one
//! conversation-wide read and never adds a round trip to a measured recall.

use std::collections::BTreeMap;

use futures::StreamExt as _;
use tracing::warn;

use super::{PassWork, Settled};
use crate::bench::config::EvalArm;
use crate::bench::core::benchmark::EvalError;
use crate::bench::core::outcome::QuestionResult;
use crate::bench::report::run_report::{ConversationWrite, MemoryExtraction, QuestionRecord};
use crate::bench::score::metrics::ConversationWriteCounts;
use crate::client::harness::BrainEvalHarness;
use crate::engine::access::ConversationAccess;
use crate::engine::assemble::memory_lifecycle_report;
use crate::engine::capture_conversation_graph;
use crate::engine::ingest::{failed_question_result, failed_record, ConvWrite};
use crate::engine::measured::MeasuredRows;
use crate::engine::observed;
use crate::engine::progress::ProgressState;
use crate::engine::read::{run_question, shuffled_index, verify_memory_list, GradingSpend};
use crate::engine::scheduler::SettledSpace;
use crate::run::{Event, Failure, SpaceJournal, Unit};

/// What one conversation's read produced.
pub struct GroupOutcome<'run> {
    latency: Vec<(usize, ConversationAccess<'run>)>,
    conversation_write: Option<ConversationWrite>,
    write_counts: ConversationWriteCounts,
    measured: MeasuredRows,
    /// Connection failures before retrieval appear in report rows and
    /// failure tracking and are excluded from arm metrics.
    skipped_records: Vec<(usize, QuestionRecord)>,
    arm_results: BTreeMap<EvalArm, Vec<QuestionResult>>,
    /// What grading every question in this group cost, over every arm.
    grading: GradingSpend,
}

impl<'run> GroupOutcome<'run> {
    fn new(cw: &ConvWrite) -> Self {
        Self {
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
        }
    }

    /// A conversation whose space could not be reached again: its questions
    /// are already recorded as failed.
    pub fn unreachable(cw: &ConvWrite, skipped: Vec<(usize, QuestionRecord)>) -> Self {
        Self {
            skipped_records: skipped,
            ..Self::new(cw)
        }
    }
}

/// One question's rows: the measured record, a failed row, the other arms'
/// results and the grading spend.
type QuestionRows = (
    usize,
    Option<(QuestionRecord, QuestionResult)>,
    Option<QuestionRecord>,
    Vec<(EvalArm, QuestionResult)>,
    GradingSpend,
);

impl<'run> Settled<'run> {
    /// Read every question of the conversation, then ledger its write.
    ///
    /// # Errors
    /// Refuses a journal write failure, a spent question error budget and a
    /// delegated close failure.
    pub async fn read(self, work: &PassWork<'run>) -> Result<GroupOutcome<'run>, EvalError> {
        let (conv_key, idxs, access, cw, harness, write_settlement, journal) = self.into_parts();
        let runner = work.runner();
        let config = &runner.config;
        let mut out = GroupOutcome::new(&cw);
        let settled = (!cw.ingest_failed()).then(|| SettledSpace::new(&harness));
        if config.verify_memory_list && !cw.ingest_failed() {
            verify_memory_list(
                &harness,
                &conv_key,
                cw.stored(),
                work.delegated().then_some(cw.stored_ids()),
                &runner.redactor(),
            )
            .await;
        }

        if !config.verify_memory_list {
            work.reading().await?;
            let question = |&idx: &usize| {
                read_question(
                    work,
                    idx,
                    &cw,
                    settled.as_ref(),
                    journal.as_ref(),
                    &write_settlement,
                )
            };
            let mut questions = futures::stream::iter(idxs.iter().map(question))
                .buffer_unordered(work.scheduler().question_window());
            while let Some(question) = questions.next().await {
                let (idx, measured, skipped, arms, grading) = question?;
                out.grading.merge(grading);
                if let Some((record, result)) = measured {
                    if work.samples_latency(idx) && !result.retrieval_failed {
                        out.latency.push((idx, access.clone()));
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

        if !work.read_only() {
            out.conversation_write = Some(conversation_write(work, &conv_key, &cw, &harness).await);
        }
        if let Err(error) = harness.close().await {
            if work.delegated() {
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
    }
}

/// Recall, answer and grade one question under every arm.
async fn read_question(
    work: &PassWork<'_>,
    idx: usize,
    cw: &ConvWrite,
    settled: Option<&SettledSpace<'_>>,
    journal: Option<&SpaceJournal>,
    write_settlement: &Option<brain_db_sdk::wire::types::SpaceStatusResponse>,
) -> Result<QuestionRows, EvalError> {
    let runner = work.runner();
    let instances = work.instances();
    let scheduler = work.scheduler();
    let progress = work.progress();
    let progress_arm = work.progress_arm();
    let _chain = scheduler.question().await;
    let mut measured = None;
    let mut arms = Vec::new();
    let mut grading = GradingSpend::default();
    progress.advance(&[idx], ProgressState::Reading).await;
    if cw.ingest_failed() {
        let mut result =
            failed_question_result(&instances[idx], "conversation ingest failed".into(), true);
        result.write_latency_ms = cw.latency_ms();
        result.write_attempted = cw.attempted();
        result.write_stored = cw.stored();
        result.write_deduplicated = cw.deduplicated();
        observed::question_finished(journal, idx, &result, Some(Failure::Write)).await?;
        let record = progress.finish(idx, failed_record(result)).await;
        work.record_question_error(&record)?;
        return Ok((idx, measured, Some(record), arms, grading));
    }
    let mut control_evidence = None;
    for &arm in &runner.config.arms {
        let run = run_question(
            runner,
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
            work.full_trace(),
            journal.map(|journal| (journal, idx)),
            progress_arm == Some(arm),
        )
        .await?;
        // Every arm is graded, so every arm's grading is billed.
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
            let record = progress.finish_arm(idx, record, arm).await;
            work.record_question_error(&record)?;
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
        let record = progress.finish_arm(idx, record, arm).await;
        work.record_question_error(&record)?;
    }
    Ok((idx, measured, None, arms, grading))
}

/// The conversation's write ledger entry, with its graph when the pass
/// captures full traces and the writes settled.
async fn conversation_write(
    work: &PassWork<'_>,
    conv_key: &str,
    cw: &ConvWrite,
    harness: &BrainEvalHarness,
) -> ConversationWrite {
    let graph_capture = if work.full_trace()
        && !cw.ingest_failed()
        && (!work.runner().config.verify_memory_list
            || (!cw.completion_observation_incomplete()
                && cw
                    .memory_lifecycles()
                    .iter()
                    .all(|write| write.is_settled())))
    {
        Some(capture_conversation_graph(harness).await)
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
    ConversationWrite {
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
    }
}

/// What the pass's reads produced, over every conversation, merged as each
/// conversation finishes.
#[derive(Default)]
pub struct ReadLedger<'run> {
    /// Each written conversation's ledger entry.
    pub conversation_writes: Vec<ConversationWrite>,
    /// Each read conversation's write counts.
    pub write_counts: Vec<ConversationWriteCounts>,
    /// Questions sampled for the serial latency pass, with their spaces.
    pub latency_samples: Vec<(usize, ConversationAccess<'run>)>,
    /// The measured arm's rows.
    pub measured: MeasuredRows,
    /// Rows of questions that failed before retrieval.
    pub skipped_records: Vec<(usize, QuestionRecord)>,
    /// The other arms' results.
    pub arm_results: BTreeMap<EvalArm, Vec<QuestionResult>>,
    /// What grading cost over every arm.
    pub grading: GradingSpend,
}

impl<'run> ReadLedger<'run> {
    /// Merge one conversation's read.
    pub fn merge(&mut self, outcome: GroupOutcome<'run>) {
        if let Some(write) = outcome.conversation_write {
            self.conversation_writes.push(write);
        }
        self.latency_samples.extend(outcome.latency);
        self.grading.merge(outcome.grading);
        self.write_counts.push(outcome.write_counts);
        self.measured.append(outcome.measured);
        self.skipped_records.extend(outcome.skipped_records);
        for (arm, results) in outcome.arm_results {
            self.arm_results.entry(arm).or_default().extend(results);
        }
    }
}
