//! A provisioned pass's execution: conversations are written, settled and
//! read in a pipeline the scheduler admits, then the sampled questions are
//! recalled again one at a time for the serial latency figure.
//!
//! The pipeline admits a conversation's ingest only while the scheduler has
//! room for it, and starts reading a conversation as soon as it settles, so
//! one conversation reads while another still writes. Write pressure the
//! metrics sampler observes throttles admission for the whole pass.

use std::collections::VecDeque;

use futures::{stream::FuturesUnordered, StreamExt as _};

use super::read::ReadLedger;
use super::{CorpusLedger, Ingested, PassWork, Provisioned, RunPass, WriteLedger};
use crate::bench::core::benchmark::EvalError;
use crate::client::drain::ResolvedMetrics;
use crate::engine::LatencyPass;
use crate::report::shape::BenchmarkMeta;
use crate::run::Phase;

/// The pass with every conversation written, settled and read.
pub struct Read<'run> {
    /// The report metadata.
    pub meta: BenchmarkMeta,
    /// The record of a recorded corpus.
    pub ledger: CorpusLedger,
    /// What the ingests wrote.
    pub written: WriteLedger,
    /// What the reads produced; its latency samples are spent.
    pub read: ReadLedger<'run>,
    /// The serial latency pass, when one ran.
    pub serial_latency: Option<LatencyPass>,
    /// The accuracy reads' concurrency, recorded for a journaled run.
    pub read_concurrency: Option<usize>,
    /// Whether the pass read spaces without writing them.
    pub read_only: bool,
}

impl<'run> RunPass<'run, Provisioned<'run>> {
    /// Write, settle and read every conversation, then measure the serial
    /// latency of the sampled questions.
    ///
    /// # Errors
    /// Any conversation's refusal, a spent question error budget, a journal
    /// write failure and a write-pressure sampler failure.
    pub async fn execute(self) -> Result<RunPass<'run, Read<'run>>, EvalError> {
        let (run, provisioned) = self.into_parts();
        let Provisioned {
            meta,
            conversations,
            mut ledger,
            read_only,
            foreign_spaces,
            progress,
            full_trace,
        } = provisioned;
        let runner = run.runner();
        if !read_only {
            runner.phase(Phase::Writing).await?;
        }
        let work = PassWork::new(run, progress, (read_only, foreign_spaces), full_trace);
        let work = &work;
        let scheduler = work.scheduler();
        let mut remaining = conversations
            .into_iter()
            .enumerate()
            .map(|(ordinal, plan)| plan.ingest(work, ordinal));
        let evaluate =
            |ingested: Ingested<'run>| async move { ingested.settle(work).await?.read(work).await };

        let mut written = WriteLedger::new();
        let mut read = ReadLedger::default();
        let mut writes = FuturesUnordered::new();
        let mut ready = VecDeque::new();
        let mut outcomes = FuturesUnordered::new();
        let metrics = runner
            .access
            .metrics_url()
            .filter(|_| !read_only)
            .and_then(ResolvedMetrics::new);
        let mut pressure = std::pin::pin!(work.admission().watch(metrics, runner.journal.as_ref()));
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
            tokio::select! {
                result = writes.next(), if !writes.is_empty() => {
                    let result = result.expect("active ingest stream");
                    if let Some(conversation) = written.admit(result, &mut ledger, read_only)? {
                        ready.push_back(conversation);
                    }
                }
                outcome = outcomes.next(), if !outcomes.is_empty() => {
                    read.merge(outcome.expect("active question streams")?);
                }
                result = &mut pressure => {
                    result?;
                    unreachable!("pressure sampler runs until dropped")
                }
            }
        }

        let serial_latency = serial_latency(work, &mut read).await?;
        work.progress().finish_publication().await;
        let read_concurrency = runner
            .journal
            .as_ref()
            .map(|_| scheduler.read_concurrency());
        Ok(RunPass {
            run,
            state: Read {
                meta,
                ledger,
                written,
                read,
                serial_latency,
                read_concurrency,
                read_only,
            },
        })
    }
}

/// Recall each sampled question again, one at a time, and publish the
/// latency summary to the journal.
async fn serial_latency(
    work: &PassWork<'_>,
    read: &mut ReadLedger<'_>,
) -> Result<Option<LatencyPass>, EvalError> {
    let runner = work.runner();
    let Some(journal) = runner
        .journal
        .as_ref()
        .filter(|_| !read.latency_samples.is_empty())
    else {
        return Ok(None);
    };
    runner.phase(Phase::MeasuringLatency).await?;
    let mut samples = std::mem::take(&mut read.latency_samples);
    samples.sort_by_key(|(idx, _)| *idx);
    let instances = work.instances();
    let mut latency = LatencyPass::new(work.scheduler().read_concurrency());
    for (idx, access) in samples {
        let instance = &instances[idx];
        let harness = access.connect().await?;
        let recall = harness
            .recall_with_trace(
                &instance.question,
                runner.config.top_k(),
                work.full_trace(),
                runner.config.question_window(instance),
            )
            .await;
        harness.close().await?;
        latency.record(
            instance.question_id.clone(),
            recall.ok().map(|(outcome, _)| outcome.latency_ms),
        );
    }
    let latency = latency.summarize();
    journal
        .publish_latency(work.pass(), latency.clone())
        .await?;
    Ok(Some(latency))
}
