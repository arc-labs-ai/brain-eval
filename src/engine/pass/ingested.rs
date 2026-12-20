//! A conversation's ingest: open its planned space, create the space when
//! the plan says so, and write the conversation's sessions in order up to
//! the pass's turn cap.
//!
//! Each conversation writes into its own space, so no ingest can observe
//! another's data and they may overlap freely. Sessions WITHIN a
//! conversation stay strictly ordered: they share one space, and a stateful
//! predicate's "newer value supersedes the older" is defined by write order.

use tracing::warn;

use super::{ConversationPlan, CorpusLedger, PassWork, PlannedSpace};
use crate::bench::core::benchmark::EvalError;
use crate::bench::report::run_report::QuestionRecord;
use crate::bench::space_manifest::ConversationIngest;
use crate::client::drain::{merge_declared_stages, DeclaredStageLedger};
use crate::client::harness::HarnessError;
use crate::engine::access::{ConversationAccess, RunAccess};
use crate::engine::ingest::{failed_question_result, failed_record, ingest_sessions, ConvWrite};
use crate::engine::observed;
use crate::engine::progress::ProgressState;
use crate::engine::provision::{delegated_credential_refusal, missing_llm_credential_message};
use crate::engine::scheduler::ConversationSlots;
use crate::engine::target::SpaceSource;
use crate::run::{Event, Failure, SpaceJournal, Unit, UnitState, NATIVE_SELECTOR};
use brain_db_sdk::wire::types::WaitMode;

/// What one conversation's ingest produced: its space when it has one, what
/// it wrote, why it failed, and the rows of questions it can no longer
/// answer.
pub struct IngestOutcome<'run> {
    conv_key: String,
    idxs: Vec<usize>,
    access: Option<ConversationAccess<'run>>,
    cw: ConvWrite,
    failure: Option<String>,
    server_version: Option<String>,
    failed_records: Vec<QuestionRecord>,
    settlement: Option<tokio::sync::OwnedSemaphorePermit>,
}

/// A written conversation awaiting settlement. The connection is not
/// carried: settlement reconnects, so a run of N conversations never holds
/// N sockets at once.
pub struct Ingested<'run> {
    conv_key: String,
    idxs: Vec<usize>,
    access: ConversationAccess<'run>,
    cw: ConvWrite,
    settlement: tokio::sync::OwnedSemaphorePermit,
}

impl<'run> Ingested<'run> {
    /// The conversation key, its question indexes, its space, what it wrote
    /// and its settlement permit.
    pub fn into_parts(
        self,
    ) -> (
        String,
        Vec<usize>,
        ConversationAccess<'run>,
        ConvWrite,
        tokio::sync::OwnedSemaphorePermit,
    ) {
        (
            self.conv_key,
            self.idxs,
            self.access,
            self.cw,
            self.settlement,
        )
    }
}

impl<'run> ConversationPlan<'run> {
    /// Open the planned space and write the conversation; `ordinal` is its
    /// position in conversation order.
    ///
    /// # Errors
    /// Refuses a delegated connection or close failure, a selector that
    /// differs from the original attempt's, and a namespace with no
    /// provider credential.
    pub async fn ingest(
        self,
        work: &PassWork<'run>,
        ordinal: usize,
    ) -> Result<IngestOutcome<'run>, EvalError> {
        let Self {
            conv_key,
            idxs,
            space,
        } = self;
        let runner = work.runner();
        let config = &runner.config;
        let instances = work.instances();
        let delegated = work.delegated();
        let read_only = work.read_only();
        if ordinal != 0 {
            let _ = work.first_ack.acquire().await;
        }
        let slots = ConversationSlots::new(
            work.scheduler(),
            work.admission(),
            work.admission().enter().await,
        );
        let phase = if read_only {
            ProgressState::CheckingAccess
        } else {
            ProgressState::Ingesting
        };
        work.progress().advance(&idxs, phase).await;
        let journal = work.journal(&conv_key);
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
                let RunAccess::Delegated { target, .. } = &runner.access else {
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
            PlannedSpace::Direct(access) => (access, !read_only),
        };
        if let (Some(journal), Ok(ConversationAccess::Delegated { selector, .. })) =
            (&journal, &access)
        {
            check_selector(journal, &conv_key, selector).await?;
        }
        let (access, cw, failure, server_version) = match access {
            Err(reason) => (None, ConvWrite::skipped(), Some(reason.to_owned()), None),
            Ok(access) => match access.connect(config.endpoint).await {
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
                    let cw = if read_only || creation.is_err() {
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
                                (WaitMode::Ack, work.turns),
                                journal.as_ref(),
                                (ordinal == 0).then_some(&work.first_ack),
                                &slots,
                            )
                            .await;
                            if ingest.missing_llm_credential() {
                                return Err(if delegated {
                                    delegated_credential_refusal(&config.namespace)
                                } else {
                                    EvalError::NotAResult(missing_llm_credential_message(
                                        &config.namespace,
                                    ))
                                });
                            }
                            journal_writes(journal.as_ref(), ConvWrite::from_ingest(ingest)).await?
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
                                    work.admission().overload(source.retry_after());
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
            } else if read_only {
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
                let record = work.progress().finish(idx, record).await;
                work.record_question_error(&record)?;
                records.push(record);
            }
            records
        } else {
            work.progress()
                .advance(&idxs, ProgressState::AwaitingRead)
                .await;
            Vec::new()
        };
        if ordinal == 0 {
            work.first_ack.close();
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
    }
}

/// A resumed conversation must address the space its first attempt wrote.
async fn check_selector(
    journal: &SpaceJournal,
    conv_key: &str,
    selector: &str,
) -> Result<(), EvalError> {
    let name = NATIVE_SELECTOR.to_owned();
    if let Some(previous) = journal.find::<String>(name.clone()).await? {
        if previous != selector {
            return Err(EvalError::Pipeline(format!(
                "conversation {conv_key} selector differs from the original attempt"
            )));
        }
    } else {
        journal.save(name, selector.to_owned()).await?;
    }
    Ok(())
}

/// Journal a complete ingest so a resumed run reuses it.
async fn journal_writes(
    journal: Option<&SpaceJournal>,
    writes: ConvWrite,
) -> Result<ConvWrite, EvalError> {
    let Some(journal) =
        journal.filter(|_| !writes.ingest_failed() && !writes.completion_observation_incomplete())
    else {
        return Ok(writes);
    };
    let writes = journal.save_evidence("ingest.json".into(), writes).await?;
    journal
        .record(|space| Event::UnitDone {
            space,
            unit: Unit::Ingest,
        })
        .await?;
    Ok(writes)
}

/// What the pass's ingests wrote, over every conversation: the write-side
/// evidence of the run report and the rows of questions whose conversation
/// failed before it could be read.
pub struct WriteLedger {
    /// What the writes declared outstanding at ENCODE and how much of it the
    /// completion stream reported.
    pub declared_stages: Option<DeclaredStageLedger>,
    /// Whether any conversation wrote; a read-only pass has no write-side
    /// health to scrape.
    pub ingested_any: bool,
    /// Conversations whose ingest failed.
    pub failed_conversations: usize,
    /// The first ingest failure's cause.
    pub failure_cause: Option<String>,
    /// Whether every writing conversation observed its lifecycle stream.
    pub lifecycle_observed: Option<bool>,
    /// The server version the first connection reported.
    pub server_version: Option<String>,
    /// Rows of questions whose conversation failed before reading.
    pub failed_records: Vec<QuestionRecord>,
}

impl WriteLedger {
    /// An empty ledger.
    pub fn new() -> Self {
        Self {
            declared_stages: Some(DeclaredStageLedger::default()),
            ingested_any: false,
            failed_conversations: 0,
            failure_cause: None,
            lifecycle_observed: None,
            server_version: None,
            failed_records: Vec::new(),
        }
    }

    /// Account for one conversation's ingest; the conversation goes on to
    /// settlement unless it failed.
    ///
    /// # Errors
    /// The ingest's own error, and a corpus record that refuses the space.
    pub fn admit<'run>(
        &mut self,
        outcome: Result<IngestOutcome<'run>, EvalError>,
        corpus: &mut CorpusLedger,
        read_only: bool,
    ) -> Result<Option<Ingested<'run>>, EvalError> {
        let mut o = outcome?;
        if !read_only && o.cw.attempted() > 0 {
            self.lifecycle_observed =
                Some(self.lifecycle_observed.unwrap_or(true) && o.cw.stage_events_subscribed());
        }
        if self.server_version.is_none() {
            self.server_version = o.server_version.take();
        }
        // A space id is recorded BEFORE the first write, so on its own it
        // says only "a space was minted for this key": a conversation whose
        // writes all failed leaves exactly the same manifest entry as one
        // that stored every turn. Record what the ingest achieved next to
        // it, so a later read-only run can tell the two apart.
        if !read_only {
            corpus.record_written(
                &o.conv_key,
                o.access.as_ref(),
                ConversationIngest {
                    attempted: o.cw.attempted(),
                    stored: o.cw.stored(),
                    failed: o.cw.ingest_failed() || o.failure.is_some(),
                },
            )?;
        }
        self.declared_stages =
            merge_declared_stages(self.declared_stages.take(), o.cw.take_declared_stages());
        match (o.access, o.failure) {
            (Some(access), None) => {
                if !read_only {
                    self.ingested_any = true;
                }
                Ok(Some(Ingested {
                    conv_key: o.conv_key,
                    idxs: o.idxs,
                    access,
                    cw: o.cw,
                    settlement: o
                        .settlement
                        .expect("accepted ingest owns its settlement permit"),
                }))
            }
            (_, failure) => {
                if !read_only {
                    self.failed_conversations += 1;
                    if self.failure_cause.is_none() {
                        self.failure_cause = failure;
                    }
                }
                self.failed_records.extend(o.failed_records);
                Ok(None)
            }
        }
    }
}
