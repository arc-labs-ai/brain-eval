use brain_db_sdk::wire::types::{LifecycleFailureCause, LifecycleState};

use crate::bench::core::outcome::QuestionResult;
use crate::client::harness::{MemoryWriteLifecycle, WriteObservation, WriteObserver};
use crate::run::{Event, Failure, SpaceJournal, Unit};

pub struct ConversationObserver<'a, 'pool> {
    space: Option<&'a SpaceJournal>,
    turn_count: usize,
    first_ack: Option<&'a tokio::sync::Semaphore>,
    slots: &'a super::scheduler::ConversationSlots<'pool>,
}

impl<'a, 'pool> ConversationObserver<'a, 'pool> {
    pub fn new(
        space: Option<&'a SpaceJournal>,
        turn_count: usize,
        first_ack: Option<&'a tokio::sync::Semaphore>,
        slots: &'a super::scheduler::ConversationSlots<'pool>,
    ) -> Self {
        Self {
            space,
            turn_count,
            first_ack,
            slots,
        }
    }
}

impl WriteObserver for ConversationObserver<'_, '_> {
    fn key(&self, session: usize, turn: usize) -> Option<[u8; 16]> {
        self.space.map(|journal| journal.write_key(session, turn))
    }

    async fn recover(
        &self,
        session: usize,
        turn: usize,
    ) -> std::io::Result<Option<MemoryWriteLifecycle>> {
        match self.space.filter(|journal| journal.resuming()) {
            Some(journal) => journal.find(write_item(session, turn)).await,
            None => Ok(None),
        }
    }

    fn overloaded(&self, delay: Option<std::time::Duration>) {
        self.slots.overload(delay);
    }

    async fn writes_sent(&self, pending: bool) {
        self.slots.writes_sent(pending).await;
    }

    fn confirms_status_in_ingest(&self) -> bool {
        false
    }

    fn history_capacity(&self) -> usize {
        self.space
            .filter(|journal| journal.resuming())
            .map_or(0, |_| self.turn_count)
    }

    async fn observe(&self, observation: WriteObservation<'_>) -> std::io::Result<()> {
        if matches!(observation, WriteObservation::Ack(..)) {
            if let Some(first_ack) = self.first_ack {
                first_ack.close();
            }
        }
        let Some(journal) = self.space else {
            return Ok(());
        };
        match observation {
            WriteObservation::WindowOpened(capacity) => {
                journal
                    .record(|space| Event::WriteWindowOpened { space, capacity })
                    .await
            }
            WriteObservation::Ack(session, turn, write) => {
                if journal.previous(Unit::Write { session, turn }).is_none() {
                    journal
                        .save(write_item(session, turn), write.clone())
                        .await?;
                }
                journal.ack(session, turn, write.lsn).await
            }
            WriteObservation::Failed(session, turn) => {
                journal
                    .fail(Unit::Write { session, turn }, Failure::Write)
                    .await
            }
            WriteObservation::SettledUnobserved(session, turn, entry) => {
                journal
                    .record(|space| Event::WriteSettledUnobserved {
                        space,
                        session,
                        turn,
                        memory_id: format!("{:032x}", entry.memory_id),
                    })
                    .await
            }
            WriteObservation::Terminal(session, turn, entry) => {
                let Some(terminal) = entry.terminal() else {
                    return Ok(());
                };
                journal
                    .save(write_item(session, turn), entry.clone())
                    .await?;
                match terminal.event.state {
                    LifecycleState::Settled => {
                        let lag_ms = terminal
                            .observed_at_unix_nanos
                            .saturating_sub(entry.returned_at_unix_nanos)
                            / 1_000_000;
                        journal
                            .record(|space| Event::MemorySettled {
                                space,
                                session,
                                turn,
                                lag_ms: lag_ms.try_into().unwrap_or(u64::MAX),
                            })
                            .await
                    }
                    LifecycleState::Failed { cause, .. } => {
                        let cause = match cause {
                            LifecycleFailureCause::PermanentProviderFailure => {
                                Failure::PermanentProviderFailure
                            }
                            LifecycleFailureCause::RetryExhausted => Failure::RetryExhausted,
                            LifecycleFailureCause::PublicationFailed => Failure::PublicationFailed,
                            LifecycleFailureCause::InvalidData => Failure::InvalidData,
                        };
                        journal
                            .record(|space| Event::ExtractionFailed {
                                space,
                                session,
                                turn,
                                cause,
                            })
                            .await
                    }
                    _ => Ok(()),
                }
            }
        }
    }
}

fn write_item(session: usize, turn: usize) -> String {
    format!("write-{session}-{turn}.json")
}

pub async fn question_finished(
    journal: Option<&SpaceJournal>,
    question: usize,
    result: &QuestionResult,
    failure: Option<Failure>,
) -> std::io::Result<()> {
    let Some(journal) = journal else {
        return Ok(());
    };
    let category = journal.category(
        result
            .dataset_category
            .as_deref()
            .unwrap_or(result.question_type.tag()),
    );
    let verdict = result.verdict;
    journal
        .record(|space| match failure {
            Some(cause) => Event::QuestionFailed {
                space,
                question,
                category,
                verdict,
                cause,
            },
            None => Event::QuestionJudged {
                space,
                question,
                category,
                verdict,
            },
        })
        .await
}
