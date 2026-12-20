//! A conversation's settlement: reconnect to its space and wait until Brain
//! can search every accepted write through the conversation's last LSN.
//!
//! A write that failed in a space this corpus filled is a barrier: the
//! delegated run stops rather than score a corpus with holes in it. In a
//! space that holds memories this corpus did not write, the space-wide
//! status is a data-quality note on each question record instead.

use tracing::warn;

use super::{Ingested, PassWork};
use crate::bench::core::benchmark::EvalError;
use crate::bench::report::run_report::QuestionRecord;
use crate::client::drain::DRAIN_MAX_WAIT;
use crate::client::harness::BrainEvalHarness;
use crate::engine::access::ConversationAccess;
use crate::engine::ingest::{failed_question_result, failed_record, ConvWrite};
use crate::engine::progress::ProgressState;
use crate::run::{Event, Failure, Phase, SpaceJournal, Unit, UnitState};
use brain_db_sdk::wire::types::SpaceStatusResponse;

/// A conversation whose writes Brain can search: the only state a
/// conversation is read in.
pub struct Settled<'run> {
    conv_key: String,
    idxs: Vec<usize>,
    access: ConversationAccess<'run>,
    cw: ConvWrite,
    harness: BrainEvalHarness,
    write_settlement: Option<SpaceStatusResponse>,
    journal: Option<SpaceJournal>,
}

impl<'run> Settled<'run> {
    /// The conversation key, its question indexes, its space, what it wrote,
    /// the open connection, the failed-write status when writes failed, and
    /// its journal.
    #[allow(clippy::type_complexity)]
    pub fn into_parts(
        self,
    ) -> (
        String,
        Vec<usize>,
        ConversationAccess<'run>,
        ConvWrite,
        BrainEvalHarness,
        Option<SpaceStatusResponse>,
        Option<SpaceJournal>,
    ) {
        (
            self.conv_key,
            self.idxs,
            self.access,
            self.cw,
            self.harness,
            self.write_settlement,
            self.journal,
        )
    }
}

/// Where a conversation stands after settlement.
pub enum Settlement<'run> {
    /// Its writes are searchable.
    Settled(Box<Settled<'run>>),
    /// An admin-minted space could not be reached again; every question in
    /// the conversation is recorded as failed.
    Unreachable {
        /// What the conversation wrote.
        cw: ConvWrite,
        /// The failed question rows, by question index.
        skipped: Vec<(usize, QuestionRecord)>,
    },
}

impl<'run> Ingested<'run> {
    /// Reconnect and wait until the conversation's writes are searchable.
    ///
    /// # Errors
    /// Refuses a delegated reconnect failure, writes with no terminal
    /// lifecycle evidence, a settlement that never completes, and failed
    /// writes in a space this corpus filled.
    pub async fn settle(self, work: &PassWork<'run>) -> Result<Settlement<'run>, EvalError> {
        let (conv_key, idxs, access, cw, settlement) = self.into_parts();
        let runner = work.runner();
        let delegated = work.delegated();
        let journal = work.journal(&conv_key);
        let harness = match access.connect(runner.config.endpoint).await {
            Ok(harness) => harness,
            Err(error) if delegated => return Err(EvalError::Harness(error)),
            Err(error) => {
                warn!(
                    conversation = %conv_key,
                    %error,
                    "read-back reconnect failed; recording every question in this group as failed",
                );
                let mut skipped = Vec::with_capacity(idxs.len());
                for &idx in &idxs {
                    let result = failed_question_result(
                        &work.instances()[idx],
                        format!("read-back reconnect failed: {error}"),
                        false,
                    );
                    work.progress()
                        .advance(&[idx], ProgressState::Reading)
                        .await;
                    let record = work.progress().finish(idx, failed_record(result)).await;
                    work.record_question_error(&record)?;
                    skipped.push((idx, record));
                }
                return Ok(Settlement::Unreachable { cw, skipped });
            }
        };

        if !work
            .settling_started
            .swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            runner.phase(Phase::Settling).await?;
        }
        let already_settled = journal
            .as_ref()
            .is_some_and(|journal| journal.previous(Unit::Settle) == Some(UnitState::Done));
        let status_only_diagnostic = work.foreign_spaces
            || (runner.config.retrieval_only && !work.read_only() && !cw.stage_events_subscribed());
        let write_settlement = if !cw.ingest_failed() && !already_settled {
            wait_settled(
                &harness,
                &cw,
                journal.as_ref(),
                &conv_key,
                status_only_diagnostic,
            )
            .await?
        } else if let Some(journal) = journal
            .as_ref()
            .filter(|_| already_settled && status_only_diagnostic)
        {
            journal.find("diagnostic-status.json".into()).await?
        } else {
            None
        };

        drop(settlement);
        if let (true, Some(status)) = (work.foreign_spaces, &write_settlement) {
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
        Ok(Settlement::Settled(Box::new(Settled {
            conv_key,
            idxs,
            access,
            cw,
            harness,
            write_settlement,
            journal,
        })))
    }
}

/// Wait for the conversation's last write and journal the verdict; the
/// status is returned when writes failed.
async fn wait_settled(
    harness: &BrainEvalHarness,
    cw: &ConvWrite,
    journal: Option<&SpaceJournal>,
    conv_key: &str,
    status_only_diagnostic: bool,
) -> Result<Option<SpaceStatusResponse>, EvalError> {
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
    if let Some(journal) = journal {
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
        if let Some(journal) = journal {
            journal.fail(Unit::Settle, Failure::Settlement).await?;
        }
        return Err(EvalError::Pipeline(format!(
            "conversation {conv_key} has writes without terminal lifecycle evidence",
        )));
    }
    if let Some(journal) = journal {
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
    Ok((status.failed_writes != 0).then_some(status))
}
