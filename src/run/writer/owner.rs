//! The run writer and the single journal owner task behind it.

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use super::{Journal, Observed, BATCH_SIZE, CHECKPOINT_INTERVAL, QUEUE_DEPTH};
use crate::config::{OutputEncoding, Redactor};
use crate::report::BenchmarkReport;
use crate::run::control::RunControl;
use crate::run::journal::MAX_RECORD_BYTES;
use crate::run::{now_ms, Event, JournalRecord, RunFolder, RunSpec, RunState};

/// Owns the run's journal publication task and terminal checkpoint.
pub struct RunWriter {
    path: PathBuf,
    journal: Journal,
    worker: JoinHandle<io::Result<()>>,
}

impl RunWriter {
    /// Publish the immutable artifacts and start the bounded writer.
    pub async fn start(
        root: PathBuf,
        spec: RunSpec,
        config_toml: String,
        redactor: Redactor,
    ) -> io::Result<Self> {
        let owner = tokio::task::spawn_blocking(move || {
            let folder = RunFolder::create(&root, spec, &config_toml)?;
            let control = Arc::new(RunControl::acquire(folder.path())?);
            Ok::<_, io::Error>((Owner::open(folder, Reopen::New, control)?, None))
        })
        .await
        .map_err(io::Error::other)??;
        Ok(Self::spawn(owner, redactor))
    }

    /// Reopen an interrupted or failed journal, taking exclusive process ownership.
    pub async fn resume(folder: RunFolder, redactor: Redactor) -> io::Result<Self> {
        let owner = tokio::task::spawn_blocking(move || {
            let control = Arc::new(RunControl::acquire(folder.path())?);
            let owner = Owner::open(folder, Reopen::Resume, control)?;
            let mut state = owner.state.clone();
            state.prepare_resume();
            let recovered = Some(Arc::new(state));
            Ok::<_, io::Error>((owner, recovered))
        })
        .await
        .map_err(io::Error::other)??;
        let writer = Self::spawn(owner, redactor);
        writer.journal.record(Event::RunResumed).await?;
        Ok(writer)
    }

    /// Reopen an ended run's journal to record the deletion of the spaces
    /// it left behind, taking exclusive process ownership. Only
    /// [`Event::SpaceDeleted`] may be recorded; close it with [`Self::close`].
    ///
    /// # Errors
    /// Refuses a run that has not ended (resume it instead) and one another
    /// process owns.
    pub async fn reopen_ended(folder: RunFolder, redactor: Redactor) -> io::Result<Self> {
        let owner = tokio::task::spawn_blocking(move || {
            let control = Arc::new(RunControl::acquire(folder.path())?);
            Ok::<_, io::Error>((Owner::open(folder, Reopen::Ended, control)?, None))
        })
        .await
        .map_err(io::Error::other)??;
        Ok(Self::spawn(owner, redactor))
    }

    /// Flush what was recorded and release the journal without ending the
    /// run; for a journal reopened with [`Self::reopen_ended`].
    pub async fn close(self) -> io::Result<()> {
        drop(self.journal);
        self.worker.await.map_err(io::Error::other)?
    }

    fn spawn((owner, recovered): (Owner, Option<Arc<RunState>>), redactor: Redactor) -> Self {
        let path = owner.folder.path().to_owned();
        let id = owner.folder.identity().id();
        let (sender, receiver) = mpsc::channel(QUEUE_DEPTH);
        let control = Arc::clone(&owner.control);
        let worker = tokio::spawn(write_loop(owner, receiver));
        Self {
            journal: Journal {
                sender,
                id,
                redactor,
                folder: Arc::from(path.as_path()),
                recovered,
                control,
            },
            path,
            worker,
        }
    }

    /// Await cancellation from another terminal while holding run ownership.
    pub async fn cancelled(&self) -> io::Result<()> {
        self.journal.control.cancelled().await
    }

    /// The published run folder.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Get a sender for runner observations.
    pub fn journal(&self) -> Journal {
        self.journal.clone()
    }

    /// Publish the final summary in the run folder.
    pub async fn publish_report(&self, report: BenchmarkReport) -> io::Result<BenchmarkReport> {
        let path = self.path.join("report.json");
        let redactor = self.journal.redactor.clone();
        tokio::task::spawn_blocking(move || {
            crate::run::folder::atomic_write(&path, |file| {
                let mut output = redactor.writer(BufWriter::new(file), OutputEncoding::Json);
                serde_json::to_writer(&mut output, &report)?;
                output.write_all(b"\n")?;
                output.flush()
            })?;
            Ok(report)
        })
        .await
        .map_err(io::Error::other)?
    }

    /// Close the run with a terminal observation and wait for its fsync.
    pub async fn finish(self, terminal: Event) -> io::Result<()> {
        if !is_terminal(&terminal) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "journal finish requires a terminal event",
            ));
        }
        let sent = self.journal.record(terminal).await;
        drop(self.journal);
        self.worker.await.map_err(io::Error::other)??;
        sent
    }
}

fn is_terminal(event: &Event) -> bool {
    match event {
        Event::PhaseChanged { phase } => phase.is_terminal(),
        Event::RunFailed { .. } => true,
        _ => false,
    }
}

struct Owner {
    folder: RunFolder,
    file: BufWriter<File>,
    state: RunState,
    sequence: u64,
    at_ms: u64,
    unsynced: usize,
    line: Vec<u8>,
    control: Arc<RunControl>,
}

/// Why a journal is opened for appending.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reopen {
    /// A journal just created.
    New,
    /// An interrupted or failed run continuing its work.
    Resume,
    /// An ended run recording the deletion of spaces it left behind.
    Ended,
}

impl Owner {
    fn open(folder: RunFolder, reopen: Reopen, control: Arc<RunControl>) -> io::Result<Self> {
        let (state, torn) = crate::run::replay(&folder.journal_path())?;
        if reopen == Reopen::New && torn.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "new journal has a torn record",
            ));
        }
        if reopen == Reopen::Resume && state.phase() == crate::run::Phase::Completed {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "run is already complete",
            ));
        }
        if reopen == Reopen::Ended && !state.phase().is_terminal() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "run has not ended; resume it to finish and delete its spaces",
            ));
        }
        let journal = OpenOptions::new()
            .append(true)
            .open(folder.journal_path())?;
        if let Some(offset) = torn {
            journal.set_len(offset)?;
            journal.sync_data()?;
        }
        let file = BufWriter::new(journal);
        let (sequence, at_ms) = state.position();
        Ok(Self {
            control,
            folder,
            file,
            state,
            sequence,
            at_ms,
            unsynced: 0,
            line: Vec::new(),
        })
    }

    fn append(&mut self, batch: &mut Vec<Observed>) -> io::Result<bool> {
        let mut terminal = false;
        for observed in batch.drain(..) {
            self.sequence += 1;
            self.at_ms = observed.at_ms.max(self.at_ms);
            terminal = is_terminal(&observed.event);
            let record = JournalRecord::new(self.sequence, self.at_ms, observed.event);
            self.line.clear();
            serde_json::to_writer(&mut self.line, &record)?;
            self.line.push(b'\n');
            if self.line.len() > MAX_RECORD_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "journal event exceeds its size limit",
                ));
            }
            self.state.apply(&record)?;
            self.file.write_all(&self.line)?;
            self.unsynced += 1;
        }
        self.file.flush()?;
        if terminal {
            self.checkpoint()?;
        } else if self.unsynced >= BATCH_SIZE {
            self.sync_events()?;
        }
        Ok(terminal)
    }

    fn sync_events(&mut self) -> io::Result<()> {
        if self.unsynced != 0 {
            self.file.flush()?;
            self.file.get_ref().sync_data()?;
            self.unsynced = 0;
        }
        Ok(())
    }

    fn checkpoint(&mut self) -> io::Result<()> {
        self.sync_events()?;
        self.folder.publish_snapshot(&self.state.snapshot(now_ms()))
    }
}

async fn write_loop(mut owner: Owner, mut receiver: mpsc::Receiver<Observed>) -> io::Result<()> {
    let mut timer = tokio::time::interval_at(
        tokio::time::Instant::now() + CHECKPOINT_INTERVAL,
        CHECKPOINT_INTERVAL,
    );
    timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut batch = Vec::with_capacity(BATCH_SIZE);
    loop {
        let closed = tokio::select! {
            _ = timer.tick() => false,
            event = receiver.recv() => match event {
                None => true,
                Some(event) => {
                    let mut terminal = is_terminal(&event.event);
                    batch.push(event);
                    while !terminal && batch.len() < BATCH_SIZE {
                        let Ok(event) = receiver.try_recv() else { break };
                        terminal = is_terminal(&event.event);
                        batch.push(event);
                    }
                    false
                }
            }
        };
        let job = tokio::task::spawn_blocking(move || {
            let terminal = if batch.is_empty() {
                owner.checkpoint()?;
                closed
            } else {
                owner.append(&mut batch)?
            };
            Ok::<_, io::Error>((owner, batch, terminal))
        });
        let terminal;
        (owner, batch, terminal) = job.await.map_err(io::Error::other)??;
        if terminal {
            return Ok(());
        }
    }
}
