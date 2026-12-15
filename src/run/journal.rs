use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::{Event, RunState};

pub const MAX_RECORD_BYTES: usize = 16 * 1024;

/// The on-disk JSON Lines envelope, with one-based sequence and observation time.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JournalRecord {
    seq: u64,
    at_unix_ms: u64,
    #[serde(flatten)]
    event: Event,
}

impl JournalRecord {
    /// Wrap a typed event with its journal position and timestamp.
    pub fn new(seq: u64, at_unix_ms: u64, event: Event) -> Self {
        Self {
            seq,
            at_unix_ms,
            event,
        }
    }

    /// Position of the complete record.
    pub fn sequence(&self) -> u64 {
        self.seq
    }

    /// Time this operation was recorded.
    pub fn at_ms(&self) -> u64 {
        self.at_unix_ms
    }

    /// Operation payload.
    pub fn event(&self) -> &Event {
        &self.event
    }
}

/// Incremental reader that advances over complete records only.
pub struct JournalReader {
    input: BufReader<File>,
    offset: u64,
    line: Vec<u8>,
    torn_tail: bool,
}

impl JournalReader {
    /// Open the journal at its first record.
    pub fn open(path: &Path) -> io::Result<Self> {
        Ok(Self {
            input: BufReader::new(File::open(path)?),
            offset: 0,
            line: Vec::new(),
            torn_tail: false,
        })
    }

    /// Read one record, or return EOF while retaining the start of a partial tail.
    pub fn read_next(&mut self) -> io::Result<Option<JournalRecord>> {
        self.line.clear();
        (&mut self.input)
            .take((MAX_RECORD_BYTES + 1) as u64)
            .read_until(b'\n', &mut self.line)?;
        self.torn_tail = false;
        if self.line.is_empty() {
            return Ok(None);
        }
        if self.line.len() > MAX_RECORD_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "journal record exceeds its size limit",
            ));
        }
        if self.line.last() != Some(&b'\n') {
            self.input.seek(SeekFrom::Start(self.offset))?;
            self.torn_tail = true;
            return Ok(None);
        }
        self.offset += self.line.len() as u64;
        serde_json::from_slice(&self.line)
            .map(Some)
            .map_err(io::Error::from)
    }

    /// Byte position of an unterminated final line, if one was observed.
    pub fn torn_tail(&self) -> Option<u64> {
        self.torn_tail.then_some(self.offset)
    }
}

/// Rebuild work states from the complete prefix, reporting any unterminated tail.
pub fn replay(path: &Path) -> io::Result<(RunState, Option<u64>)> {
    let mut reader = JournalReader::open(path)?;
    let mut state = RunState::default();
    while let Some(record) = reader.read_next()? {
        state.apply(&record)?;
    }
    Ok((state, reader.torn_tail()))
}

#[cfg(test)]
mod tests {
    use std::fs::OpenOptions;
    use std::io::Write;

    use super::*;
    use crate::bench::core::outcome::Verdict;
    use crate::config::Redactor;
    use crate::run::{
        test_fixture::{spec, Scratch},
        Phase, RunFolder, RunWriter, Unit, UnitState,
    };

    #[tokio::test]
    async fn replay_rebuilds_the_committed_snapshot_and_unit_states() {
        let scratch = Scratch::new();
        let config = "top_k = 10\n";
        let writer = RunWriter::start(
            scratch.path().to_owned(),
            spec('a'),
            config.into(),
            Redactor::default(),
        )
        .await
        .unwrap();
        let journal = writer.journal();
        let journal_path = writer.path().join("events.jsonl");
        let key = crate::run::SpaceKey::new(1.try_into().unwrap(), "conv-42".into());
        let space = journal.space(1.try_into().unwrap(), "conv-42");
        space
            .record(|space| Event::SpaceSelected {
                space,
                writes: 1,
                questions: 1,
            })
            .await
            .unwrap();
        space.ack(0, 0, 42).await.unwrap();
        space
            .record(|space| Event::MemorySettled {
                space,
                session: 0,
                turn: 0,
                lag_ms: 125,
            })
            .await
            .unwrap();
        space
            .record(|space| Event::SpaceSettled { space })
            .await
            .unwrap();
        space
            .record(|space| Event::RecallDone {
                space,
                question: 0,
                latency_ms: 11,
            })
            .await
            .unwrap();
        space
            .record(|space| Event::QuestionJudged {
                space,
                question: 0,
                category: "single_hop".into(),
                verdict: Verdict::Correct,
            })
            .await
            .unwrap();
        writer
            .finish(Event::PhaseChanged {
                phase: Phase::Completed,
            })
            .await
            .unwrap();
        let run = RunFolder::find(scratch.path(), None).unwrap();
        let snapshot = run.snapshot().unwrap();
        let as_of = serde_json::to_value(&snapshot).unwrap()["as_of_unix_ms"]
            .as_u64()
            .unwrap();
        let (rebuilt, torn) = replay(&journal_path).unwrap();
        assert_eq!(torn, None);
        assert_eq!(snapshot, rebuilt.snapshot(as_of));
        assert_eq!(
            rebuilt.unit(
                &key,
                Unit::Write {
                    session: 0,
                    turn: 0
                }
            ),
            Some(UnitState::Done)
        );
        assert_eq!(rebuilt.unit(&key, Unit::Judge(0)), Some(UnitState::Done));
        let config_bytes = std::fs::read(run.path().join("config.resolved.toml")).unwrap();
        let identity: serde_json::Value =
            serde_json::from_reader(File::open(run.path().join("run.json")).unwrap()).unwrap();
        assert_eq!(config_bytes, config.as_bytes());
        assert_eq!(
            identity["config_sha256"],
            crate::bench::datasets::ContentDigest::from_bytes(&config_bytes).into_hex()
        );
    }

    #[test]
    fn replay_reports_a_torn_last_line_and_tailing_retries_it() {
        let scratch = Scratch::new();
        let path = scratch.path().join("events.jsonl");
        let first = serde_json::to_string(&JournalRecord::new(
            1,
            1,
            Event::PhaseChanged {
                phase: Phase::Writing,
            },
        ))
        .unwrap();
        let second = serde_json::to_string(&JournalRecord::new(
            2,
            2,
            Event::PhaseChanged {
                phase: Phase::Completed,
            },
        ))
        .unwrap();
        let (head, tail) = second.split_at(second.len() / 2);
        std::fs::write(&path, format!("{first}\n{head}")).unwrap();
        let (state, warning) = replay(&path).unwrap();
        assert_eq!(state.phase(), Phase::Writing);
        assert_eq!(warning, Some(first.len() as u64 + 1));
        let mut reader = JournalReader::open(&path).unwrap();
        assert!(reader.read_next().unwrap().is_some());
        assert!(reader.read_next().unwrap().is_none());
        assert_eq!(reader.torn_tail(), warning);
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        writeln!(file, "{tail}").unwrap();
        assert_eq!(reader.read_next().unwrap().unwrap().sequence(), 2);
        assert!(reader.read_next().unwrap().is_none());
        assert_eq!(reader.torn_tail(), None);
        writeln!(file, "{{corrupt").unwrap();
        assert_eq!(
            reader.read_next().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }
}
