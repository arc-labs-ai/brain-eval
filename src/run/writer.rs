use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::mpsc;

use super::control::RunControl;
use super::{now_ms, Event, RunFolder, RunId, RunState, SpaceKey};
use crate::bench::datasets::ContentDigest;
use crate::bench::report::run_report::QuestionRecord;
use crate::config::{OutputEncoding, Redactor};

mod owner;
mod space;

pub use owner::RunWriter;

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

#[cfg(test)]
mod tests;
