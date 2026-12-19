use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use super::control::RunControl;
use super::journal::MAX_RECORD_BYTES;
use super::{
    now_ms, Event, Failure, JournalRecord, RunFolder, RunId, RunSpec, RunState, SpaceKey, Unit,
    UnitState,
};
use crate::bench::datasets::ContentDigest;
use crate::bench::report::run_report::QuestionRecord;
use crate::bench::report::BenchmarkReport;
use crate::config::{OutputEncoding, Redactor};

const QUEUE_DEPTH: usize = 256;
const BATCH_SIZE: usize = 64;
const CHECKPOINT_INTERVAL: Duration = Duration::from_secs(2);
const LABEL_BYTES: usize = 256;

struct Observed {
    event: Event,
    at_ms: u64,
}

/// Producer for durable observations. A full queue applies async backpressure.
#[derive(Clone)]
pub struct Journal {
    sender: mpsc::Sender<Observed>,
    id: RunId,
    folder: std::sync::Arc<Path>,
    redactor: Redactor,
    recovered: Option<Arc<RunState>>,
    control: Arc<RunControl>,
}

impl Journal {
    /// The run that owns these spaces and evidence.
    pub fn run_id(&self) -> RunId {
        self.id
    }

    /// Send an observation to the single journal owner.
    pub async fn record(&self, event: Event) -> io::Result<()> {
        self.sender
            .send(Observed {
                event,
                at_ms: now_ms(),
            })
            .await
            .map_err(|_| io::Error::other("run journal writer closed"))
    }

    /// Shares a credential redactor with the runner’s existing outputs.
    pub fn redactor(&self) -> &Redactor {
        &self.redactor
    }

    /// Scope observations to the current pass and conversation.
    pub fn space(&self, pass: NonZeroUsize, name: &str) -> SpaceJournal {
        SpaceJournal {
            journal: self.clone(),
            key: SpaceKey::new(pass, self.label(name)),
        }
    }

    /// The private manifest location for repetitions that share their corpus.
    pub fn repetition_manifest(&self) -> PathBuf {
        self.folder.join("corpus-manifest.json")
    }

    /// Save the independent, serial latency measurement for a pass.
    pub async fn publish_latency(
        &self,
        pass: NonZeroUsize,
        result: impl serde::Serialize + Send + 'static,
    ) -> io::Result<()> {
        let path = self.folder.join(format!("latency-{pass}.json"));
        let redactor = self.redactor.clone();
        let control = self.control.clone();
        tokio::task::spawn_blocking(move || {
            let _control = control;
            write_evidence(&path, &result, &redactor)
        })
        .await
        .map_err(io::Error::other)?
    }

    /// Persist the legacy runner’s published per-question evidence.
    /// Call from the blocking report publisher after the measured pass.
    pub fn publish_items<'a>(
        &self,
        items: impl Iterator<Item = (&'a str, &'a QuestionRecord)>,
    ) -> io::Result<()> {
        let root = self.folder.join("items");
        fs::create_dir_all(&root)?;
        for (name, record) in items {
            let space = root.join(item_component(&self.label(name)));
            fs::create_dir_all(&space)?;
            let question = item_component(&self.label(&record.result.question_id));
            let path = space.join(format!("{question}.json"));
            super::folder::atomic_write(&path, |file| {
                let mut output = self
                    .redactor
                    .writer(BufWriter::new(file), OutputEncoding::Json);
                serde_json::to_writer(&mut output, record)?;
                output.write_all(b"\n")?;
                output.flush()
            })?;
        }
        File::open(&root)?.sync_all()?;
        File::open(&self.folder)?.sync_all()
    }

    /// Delegated selectors other runs of this suite recorded for a
    /// conversation's first pass in `namespace`, one per run that has one.
    pub async fn recorded_selectors(
        &self,
        namespace: &str,
        conversation: &str,
    ) -> io::Result<Vec<(RunId, String)>> {
        let suite_dir = self
            .folder
            .parent()
            .ok_or_else(|| io::Error::other("run folder has no suite directory"))?;
        let root = suite_dir
            .parent()
            .ok_or_else(|| io::Error::other("run folder has no runs directory"))?
            .to_path_buf();
        let suite = suite_dir
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| io::Error::other("run folder has no suite name"))?
            .to_owned();
        let key = SpaceKey::new(NonZeroUsize::MIN, self.label(conversation));
        let namespace = namespace.to_owned();
        let own = self.id;
        tokio::task::spawn_blocking(move || {
            let mut found = Vec::new();
            RunFolder::visit(&root, Some(&suite), |folder| {
                let id = folder.identity().id();
                if id == own || folder.identity().namespace() != namespace {
                    return Ok(());
                }
                let path = evidence_path(folder.path(), &key, NATIVE_SELECTOR);
                match File::open(path) {
                    Ok(file) => {
                        let selector: String = serde_json::from_reader(BufReader::new(file))
                            .map_err(io::Error::other)?;
                        found.push((id, selector));
                        Ok(())
                    }
                    Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
                    Err(error) => Err(error),
                }
            })?;
            Ok(found)
        })
        .await
        .map_err(io::Error::other)?
    }

    fn label(&self, raw: &str) -> String {
        let value = self.redactor.text(raw);
        if value.len() > LABEL_BYTES {
            return ContentDigest::from_bytes(value.as_bytes()).into_hex();
        }
        value
    }
}

fn write_evidence(
    path: &Path,
    value: &impl serde::Serialize,
    redactor: &Redactor,
) -> io::Result<()> {
    let parent = path.parent().expect("evidence has a parent");
    fs::create_dir_all(parent)?;
    super::folder::atomic_write(path, |file| {
        let mut output = redactor.writer(BufWriter::new(file), OutputEncoding::Json);
        serde_json::to_writer(&mut output, value)?;
        output.write_all(b"\n")?;
        output.flush()
    })?;
    if let Some(grandparent) = parent.parent() {
        File::open(grandparent)?.sync_all()?;
    }
    Ok(())
}

/// Evidence file naming the delegated selector a conversation's space used.
pub const NATIVE_SELECTOR: &str = "native-selector.json";

fn evidence_path(folder: &Path, key: &SpaceKey, name: &str) -> PathBuf {
    let key = ContentDigest::from_bytes(key.to_string().as_bytes()).into_hex();
    folder.join("checkpoints").join(key).join(name)
}

fn item_component(value: &str) -> String {
    if !value.is_empty()
        && value.len() < 160
        && value.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'-' | b'_')
        })
    {
        return value.to_owned();
    }
    format!(
        "~{}",
        ContentDigest::from_bytes(value.as_bytes()).into_hex()
    )
}

/// Space-scoped producer used by the legacy write and question adapters.
#[derive(Clone)]
pub struct SpaceJournal {
    journal: Journal,
    key: SpaceKey,
}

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
            Ok::<_, io::Error>((Owner::open(folder, false, control)?, None))
        })
        .await
        .map_err(io::Error::other)??;
        Ok(Self::spawn(owner, redactor))
    }

    /// Reopen an interrupted or failed journal, taking exclusive process ownership.
    pub async fn resume(folder: RunFolder, redactor: Redactor) -> io::Result<Self> {
        let owner = tokio::task::spawn_blocking(move || {
            let control = Arc::new(RunControl::acquire(folder.path())?);
            let owner = Owner::open(folder, true, control)?;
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
            super::folder::atomic_write(&path, |file| {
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

impl Owner {
    fn open(folder: RunFolder, resume: bool, control: Arc<RunControl>) -> io::Result<Self> {
        let (state, torn) = super::replay(&folder.journal_path())?;
        if !resume && torn.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "new journal has a torn record",
            ));
        }
        if resume && state.phase() == super::Phase::Completed {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "run is already complete",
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

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::*;
    use crate::run::test_fixture::{spec, Scratch};
    use crate::run::Phase;

    fn events(path: &Path) -> Vec<serde_json::Value> {
        fs::read_to_string(path.join("events.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    async fn interrupted_run(scratch: &Scratch) -> (PathBuf, [u8; 16]) {
        let writer = RunWriter::start(
            scratch.path().to_owned(),
            spec('b'),
            String::new(),
            Redactor::default(),
        )
        .await
        .unwrap();
        let space = writer.journal().space(NonZeroUsize::MIN, "conv-7");
        space
            .record(|space| Event::SpaceSelected {
                space,
                questions: 0,
                writes: 2,
            })
            .await
            .unwrap();
        space
            .record(|space| Event::UnitStarted {
                space,
                unit: Unit::Provision,
            })
            .await
            .unwrap();
        space.ack(0, 0, 0).await.unwrap();
        let key = space.write_key(0, 0);
        drop(space);
        let path = writer.path().to_owned();
        writer
            .finish(Event::PhaseChanged {
                phase: Phase::Interrupted,
            })
            .await
            .unwrap();
        (path, key)
    }

    #[tokio::test]
    async fn a_resent_write_carries_the_same_idempotency_key_after_resume() {
        let scratch = Scratch::new();
        let (_, original) = interrupted_run(&scratch).await;
        let resumed = RunWriter::resume(
            RunFolder::find(scratch.path(), None).unwrap(),
            Redactor::default(),
        )
        .await
        .unwrap();
        let space = resumed.journal().space(NonZeroUsize::MIN, "conv-7");
        assert_eq!(space.write_key(0, 0), original);
        assert_ne!(space.write_key(0, 1), original);
        assert_ne!(space.write_key(1, 0), original);
        let other = resumed.journal().space(NonZeroUsize::MIN, "conv-8");
        assert_ne!(other.write_key(0, 0), original);
    }

    #[tokio::test]
    async fn resume_skips_finished_units_and_never_records_them_twice() {
        let scratch = Scratch::new();
        let (path, _) = interrupted_run(&scratch).await;
        let before = events(&path).len();
        let resumed = RunWriter::resume(
            RunFolder::find(scratch.path(), None).unwrap(),
            Redactor::default(),
        )
        .await
        .unwrap();
        let space = resumed.journal().space(NonZeroUsize::MIN, "conv-7");
        assert!(space.resuming());
        let done = Unit::Write {
            session: 0,
            turn: 0,
        };
        let pending = Unit::Write {
            session: 0,
            turn: 1,
        };
        assert_eq!(space.previous(done), Some(UnitState::Done));
        assert_eq!(space.previous(pending), None);
        assert_eq!(space.previous(Unit::Provision), None);

        space
            .record(|space| Event::SpaceSelected {
                space,
                questions: 0,
                writes: 2,
            })
            .await
            .unwrap();
        space.ack(0, 0, 0).await.unwrap();
        space.ack(0, 1, 0).await.unwrap();
        drop(space);
        resumed
            .finish(Event::PhaseChanged {
                phase: Phase::Interrupted,
            })
            .await
            .unwrap();
        let after = events(&path);
        let appended: Vec<&str> = after[before..]
            .iter()
            .map(|record| record["event"].as_str().unwrap())
            .collect();
        assert_eq!(appended, ["run_resumed", "write_acked", "phase_changed"]);
        assert_eq!(after[before + 1]["turn"], 1);
    }

    #[tokio::test]
    async fn a_cancel_request_reaches_the_writer_that_owns_the_run() {
        let scratch = Scratch::new();
        let writer = RunWriter::start(
            scratch.path().to_owned(),
            spec('c'),
            String::new(),
            Redactor::default(),
        )
        .await
        .unwrap();
        {
            let mut cancelled = std::pin::pin!(writer.cancelled());
            assert!(
                tokio::time::timeout(Duration::from_millis(300), cancelled.as_mut())
                    .await
                    .is_err()
            );
            RunControl::request(writer.path()).unwrap();
            tokio::time::timeout(Duration::from_secs(2), cancelled)
                .await
                .expect("the owner observes the request")
                .unwrap();
        }
        let path = writer.path().to_owned();
        writer
            .finish(Event::PhaseChanged {
                phase: Phase::Interrupted,
            })
            .await
            .unwrap();
        assert_eq!(
            RunControl::request(&path).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        let resumed = RunWriter::resume(
            RunFolder::find(scratch.path(), None).unwrap(),
            Redactor::default(),
        )
        .await
        .unwrap();
        let mut fresh = std::pin::pin!(resumed.cancelled());
        assert!(
            tokio::time::timeout(Duration::from_millis(300), fresh.as_mut())
                .await
                .is_err()
        );
    }
}
