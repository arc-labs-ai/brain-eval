//! Space-scoped journal producer: evidence checkpoints and deduplicated events.

use std::fs::File;
use std::io::{self, BufReader};
use std::path::PathBuf;

use super::{evidence_path, write_evidence, SpaceJournal};
use crate::run::{Event, Failure, SpaceKey, Unit, UnitState};

impl SpaceJournal {
    /// Look up an already durable unit in the replayed journal.
    pub fn previous(&self, unit: Unit) -> Option<UnitState> {
        self.journal.recovered.as_ref()?.unit(&self.key, unit)
    }

    /// Whether this space was selected in a previous attempt.
    pub fn resuming(&self) -> bool {
        self.journal
            .recovered
            .as_ref()
            .is_some_and(|state| state.has_space(&self.key))
    }

    fn evidence_path(&self, name: String) -> PathBuf {
        evidence_path(&self.journal.folder, &self.key, &name)
    }

    /// Save evidence before the journal advertises a completed unit.
    pub async fn save(
        &self,
        name: String,
        evidence: impl serde::Serialize + Send + 'static,
    ) -> io::Result<()> {
        self.save_evidence(name, evidence).await.map(|_| ())
    }

    /// Save and retain ownership of the evidence for downstream work.
    pub async fn save_evidence<T: serde::Serialize + Send + 'static>(
        &self,
        name: String,
        evidence: T,
    ) -> io::Result<T> {
        let path = self.evidence_path(name);
        let redactor = self.journal.redactor.clone();
        let control = self.journal.control.clone();
        tokio::task::spawn_blocking(move || {
            let _control = control;
            write_evidence(&path, &evidence, &redactor)?;
            Ok(evidence)
        })
        .await
        .map_err(io::Error::other)?
    }

    /// Derive a stable native ENCODE operation key from the run and turn.
    pub fn write_key(&self, session: usize, turn: usize) -> [u8; 16] {
        brain_db_sdk::idempotency::native_key(
            &self.journal.id.to_string(),
            &self.key.to_string(),
            &format!("{session}:{turn}"),
        )
    }

    /// Load evidence that may have reached disk just before an interrupted journal append.
    pub async fn find<T: serde::de::DeserializeOwned + Send + 'static>(
        &self,
        name: String,
    ) -> io::Result<Option<T>> {
        match self.load(name).await {
            Ok(value) => Ok(Some(value)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Load a checkpoint paired with a completed unit in the journal.
    pub async fn load<T: serde::de::DeserializeOwned + Send + 'static>(
        &self,
        name: String,
    ) -> io::Result<T> {
        let path = self.evidence_path(name);
        tokio::task::spawn_blocking(move || {
            let file = File::open(path)?;
            if file.metadata()?.len() > 256 * 1024 * 1024 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "run evidence exceeds size limit",
                ));
            }
            serde_json::from_reader(BufReader::new(file)).map_err(io::Error::other)
        })
        .await
        .map_err(io::Error::other)?
    }

    /// Send an event scoped to this space.
    pub async fn record(&self, event: impl FnOnce(SpaceKey) -> Event) -> io::Result<()> {
        let event = event(self.key.clone());
        let repeated = match &event {
            Event::SpaceSelected { .. } => self.resuming(),
            Event::WriteWindowOpened { .. } => self
                .journal
                .recovered
                .as_ref()
                .is_some_and(|state| state.write_window_opened(&self.key)),
            Event::UnitStarted { unit, .. }
            | Event::UnitDone { unit, .. }
            | Event::UnitFailed { unit, .. } => matches!(
                self.previous(*unit),
                Some(UnitState::Done | UnitState::Failed(_))
            ),
            Event::SpaceSettled { .. } | Event::DiagnosticSpaceDrained { .. } => {
                self.previous(Unit::Settle) == Some(UnitState::Done)
            }
            Event::RecallDone { question, .. } => {
                self.previous(Unit::Read(*question)) == Some(UnitState::Done)
            }
            Event::QuestionJudged { question, .. } | Event::QuestionFailed { question, .. } => {
                matches!(
                    self.previous(Unit::FinishQuestion(*question)),
                    Some(UnitState::Done | UnitState::Failed(_))
                )
            }
            Event::WriteAcked { session, turn, .. } => self
                .previous(Unit::Write {
                    session: *session,
                    turn: *turn,
                })
                .is_some(),
            Event::WriteTimedOut { session, turn, .. } => {
                self.previous(Unit::Write {
                    session: *session,
                    turn: *turn,
                }) == Some(UnitState::TimedOut)
            }
            Event::MemorySettled { session, turn, .. }
            | Event::ExtractionFailed { session, turn, .. } => matches!(
                self.previous(Unit::Write {
                    session: *session,
                    turn: *turn
                }),
                Some(UnitState::Done | UnitState::Failed(_))
            ),
            _ => false,
        };
        if repeated {
            return Ok(());
        }
        self.journal.record(event).await
    }

    /// Write an acknowledged or deduplicated ENCODE observation.
    pub async fn ack(&self, session: usize, turn: usize, lsn: u64) -> io::Result<()> {
        self.record(|space| Event::WriteAcked {
            space,
            session,
            turn,
            lsn,
        })
        .await
    }

    /// Mark a unit failed with a stable failure cause.
    pub async fn fail(&self, unit: Unit, cause: Failure) -> io::Result<()> {
        self.record(|space| Event::UnitFailed { space, unit, cause })
            .await
    }

    /// Project a dataset category for the operator display.
    pub fn category(&self, raw: &str) -> String {
        self.journal.label(raw)
    }
}
