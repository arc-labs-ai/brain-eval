//! Ordered question progress and recoverable per-pass evidence.

mod model;
#[cfg(test)]
mod stress_tests;

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde::Serialize;
use tokio::sync::Mutex;
use tracing::warn;
use uuid::Uuid;

use crate::bench::config::EvalArm;
use crate::bench::report::run_report::QuestionRecord;
use crate::bench::report::shape::BenchmarkMeta;
use crate::config::{OutputEncoding, Redactor};

use model::{Counts, Model, TransitionError};

pub use model::State as ProgressState;

#[derive(Serialize)]
struct Event<'a> {
    version: u8,
    run_id: Uuid,
    seq: u64,
    counts: &'a Counts,
    #[serde(flatten)]
    change: Change<'a>,
}

#[derive(Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum Change<'a> {
    Selected {
        benchmark: &'a str,
        repetition: usize,
        repetitions: usize,
        mode: &'static str,
        list_only: bool,
        progress_arm: Option<EvalArm>,
        question_ids: &'a [String],
    },
    State {
        index: usize,
        state: ProgressState,
    },
    Terminal {
        index: usize,
        state: ProgressState,
        #[serde(skip_serializing_if = "Option::is_none")]
        arm: Option<EvalArm>,
        record: &'a QuestionRecord,
    },
}

#[derive(Serialize)]
struct ConsoleEvent<'a> {
    version: u8,
    run_id: Uuid,
    seq: u64,
    counts: &'a Counts,
    #[serde(flatten)]
    change: ConsoleChange<'a>,
}

#[derive(Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum ConsoleChange<'a> {
    Selected {
        repetition: usize,
        repetitions: usize,
        mode: &'static str,
        list_only: bool,
        progress_arm: Option<EvalArm>,
        question_ids: &'a [String],
        events_path: std::borrow::Cow<'a, str>,
        partial_path: std::borrow::Cow<'a, str>,
    },
    State {
        index: usize,
        state: ProgressState,
    },
    Terminal {
        index: usize,
        state: ProgressState,
        #[serde(skip_serializing_if = "Option::is_none")]
        arm: Option<EvalArm>,
    },
}

#[derive(thiserror::Error, Debug)]
enum PublishError {
    #[error("serialize progress row: {0}")]
    Serialize(#[from] serde_json::Error),
    #[error("write progress artifact: {0}")]
    Io(#[from] io::Error),
}

mod artifact {
    use std::fs::{File, OpenOptions};
    use std::io::{self, Write};
    use std::path::Path;

    #[cfg(test)]
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    pub struct ProgressFile {
        file: File,
        #[cfg(test)]
        sync_attempts: Arc<AtomicUsize>,
        #[cfg(test)]
        fail_sync: bool,
        #[cfg(test)]
        writer: Option<Box<dyn Write + Send>>,
    }

    impl ProgressFile {
        pub fn open(path: &Path) -> io::Result<Self> {
            Ok(Self {
                file: OpenOptions::new().write(true).create_new(true).open(path)?,
                #[cfg(test)]
                sync_attempts: Arc::default(),
                #[cfg(test)]
                fail_sync: false,
                #[cfg(test)]
                writer: None,
            })
        }

        pub fn write_row(&mut self, row: &[u8]) -> io::Result<()> {
            #[cfg(test)]
            if let Some(writer) = &mut self.writer {
                return writer.write_all(row);
            }
            self.file.write_all(row)
        }

        pub fn sync(&self) -> io::Result<()> {
            #[cfg(test)]
            {
                self.sync_attempts.fetch_add(1, Ordering::Relaxed);
                if self.fail_sync {
                    return Err(io::Error::other("injected final sync failure"));
                }
            }
            self.file.sync_data()
        }

        #[cfg(test)]
        pub fn sync_attempts(&self) -> Arc<AtomicUsize> {
            Arc::clone(&self.sync_attempts)
        }

        #[cfg(test)]
        pub fn fail_sync(&mut self) {
            self.fail_sync = true;
        }

        #[cfg(test)]
        pub fn replace_writer(&mut self, writer: impl Write + Send + 'static) {
            self.writer = Some(Box::new(writer));
        }
    }
}

struct Sink {
    path: PathBuf,
    file: Option<artifact::ProgressFile>,
    #[cfg(test)]
    append_count: usize,
}

impl Sink {
    fn new(path: PathBuf) -> Self {
        Self {
            path,
            file: None,
            #[cfg(test)]
            append_count: 0,
        }
    }

    fn open(&mut self) -> io::Result<()> {
        self.file = Some(artifact::ProgressFile::open(&self.path)?);
        Ok(())
    }

    fn append(
        &mut self,
        row: &impl Serialize,
        buffer: &mut Vec<u8>,
        redactor: &Redactor,
    ) -> Result<(), PublishError> {
        let Some(file) = self.file.as_mut() else {
            return Ok(());
        };
        #[cfg(test)]
        {
            self.append_count += 1;
        }
        buffer.clear();
        let result = encode_row(row, buffer, redactor)
            .and_then(|()| file.write_row(buffer).map_err(PublishError::from));
        if result.is_err() {
            self.file = None;
        }
        result
    }

    // Rows are written immediately, so process interruption leaves a
    // kernel-visible prefix. Each open sink attempts one sync at orderly
    // finish. Power loss before that sync may lose rows.
    fn finish(&mut self) -> io::Result<()> {
        if let Some(file) = self.file.take() {
            file.sync()?;
        }
        Ok(())
    }
}

fn encode_row(
    row: &impl Serialize,
    buffer: &mut Vec<u8>,
    redactor: &Redactor,
) -> Result<(), PublishError> {
    let mut output = redactor.writer(&mut *buffer, OutputEncoding::Json);
    serde_json::to_writer(&mut output, row)?;
    output.flush()?;
    buffer.push(b'\n');
    Ok(())
}

#[derive(Default)]
struct PublicationWarning(AtomicBool);

impl PublicationWarning {
    fn emit(&self, path: Option<&Path>, error: &dyn std::error::Error) {
        if !self.0.swap(true, Ordering::Relaxed) {
            warn!(
                path = path.and_then(Path::to_str),
                %error,
                "evaluation progress publication failed"
            );
        }
    }
}

struct Owner {
    model: Model,
    progress_arm: Option<EvalArm>,
    run_id: Uuid,
    seq: u64,
    events: Sink,
    partial: Sink,
    stdout_available: bool,
    buffer: Vec<u8>,
    integrity_warned: bool,
    redactor: Redactor,
    warning: Arc<PublicationWarning>,
}

impl Owner {
    fn refused(&mut self, error: TransitionError) {
        if !std::mem::replace(&mut self.integrity_warned, true) {
            warn!(run_id = %self.run_id, %error, "evaluation progress transition refused");
        }
    }

    fn console(
        available: &mut bool,
        warning: &PublicationWarning,
        row: &ConsoleEvent<'_>,
        buffer: &mut Vec<u8>,
        redactor: &Redactor,
    ) {
        if *available {
            buffer.clear();
            buffer.extend_from_slice(b"eval progress ");
            let result = encode_row(row, buffer, redactor).and_then(|()| {
                let mut stdout = io::stdout().lock();
                stdout.write_all(buffer)?;
                stdout.flush()?;
                Ok(())
            });
            if let Err(error) = result {
                *available = false;
                warning.emit(None, &error);
            }
        }
    }

    fn finish_publication(&mut self) {
        for sink in [&mut self.events, &mut self.partial] {
            if let Err(error) = sink.finish() {
                self.warning.emit(Some(&sink.path), &error);
            }
        }
    }

    fn selected(
        &mut self,
        benchmark: &str,
        repetition: usize,
        repetitions: usize,
        read_only: bool,
        list_only: bool,
    ) {
        for sink in [&mut self.events, &mut self.partial] {
            if let Err(error) = sink.open() {
                self.warning.emit(Some(&sink.path), &error);
            }
        }
        let mode = if read_only {
            "read_only"
        } else {
            "ingest_and_read"
        };
        let question_ids = self.model.question_ids();
        let event = Event {
            version: 1,
            run_id: self.run_id,
            seq: 0,
            counts: self.model.counts(),
            change: Change::Selected {
                benchmark,
                repetition,
                repetitions,
                mode,
                list_only,
                progress_arm: self.progress_arm,
                question_ids,
            },
        };
        if let Err(error) = self.events.append(&event, &mut self.buffer, &self.redactor) {
            self.warning.emit(Some(&self.events.path), &error);
        }
        let row = ConsoleEvent {
            version: event.version,
            run_id: event.run_id,
            seq: event.seq,
            counts: event.counts,
            change: ConsoleChange::Selected {
                repetition,
                repetitions,
                mode,
                list_only,
                progress_arm: self.progress_arm,
                question_ids,
                events_path: self.events.path.to_string_lossy(),
                partial_path: self.partial.path.to_string_lossy(),
            },
        };
        Self::console(
            &mut self.stdout_available,
            &self.warning,
            &row,
            &mut self.buffer,
            &self.redactor,
        );
    }

    fn publish(
        &mut self,
        index: usize,
        state: ProgressState,
        record: Option<(&QuestionRecord, Option<EvalArm>)>,
    ) {
        self.seq += 1;
        let change = match record {
            Some((record, arm)) => Change::Terminal {
                index,
                state,
                record,
                arm,
            },
            None => Change::State { index, state },
        };
        let event = Event {
            version: 1,
            run_id: self.run_id,
            seq: self.seq,
            counts: self.model.counts(),
            change,
        };
        if let Err(error) = self.events.append(&event, &mut self.buffer, &self.redactor) {
            self.warning.emit(Some(&self.events.path), &error);
        }
        if let Some((record, None | Some(EvalArm::Measured))) = record {
            if let Err(error) =
                self.partial
                    .append(&record.result, &mut self.buffer, &self.redactor)
            {
                self.warning.emit(Some(&self.partial.path), &error);
            }
        }
        let row = ConsoleEvent {
            version: event.version,
            run_id: event.run_id,
            seq: event.seq,
            counts: event.counts,
            change: match record {
                Some((_, arm)) => ConsoleChange::Terminal { index, state, arm },
                None => ConsoleChange::State { index, state },
            },
        };
        Self::console(
            &mut self.stdout_available,
            &self.warning,
            &row,
            &mut self.buffer,
            &self.redactor,
        );
    }
}

pub struct LiveProgress {
    owner: Arc<Mutex<Owner>>,
    warning: Arc<PublicationWarning>,
}

impl LiveProgress {
    #[cfg(test)]
    pub async fn start(
        output_dir: &Path,
        meta: &BenchmarkMeta,
        (repetition, repetitions): (usize, usize),
        read_only: bool,
        list_only: bool,
        progress_arm: Option<EvalArm>,
        question_ids: Vec<String>,
    ) -> Self {
        Self::start_redacted(
            output_dir,
            meta,
            (repetition, repetitions),
            read_only,
            list_only,
            (progress_arm, Redactor::default()),
            question_ids,
        )
        .await
    }

    pub async fn start_redacted(
        output_dir: &Path,
        meta: &BenchmarkMeta,
        (repetition, repetitions): (usize, usize),
        read_only: bool,
        list_only: bool,
        (progress_arm, redactor): (Option<EvalArm>, Redactor),
        question_ids: Vec<String>,
    ) -> Self {
        let output_dir = output_dir.to_owned();
        let benchmark = meta.benchmark_id.clone();
        let stem = format!("{}-{}", benchmark, meta.run_started_unix_nanos);
        let run_id = Uuid::now_v7();
        let warning = Arc::new(PublicationWarning::default());
        let owner = Owner {
            model: Model::new(question_ids),
            progress_arm,
            run_id,
            seq: 0,
            events: Sink::new(output_dir.join(format!("{stem}-{run_id}.progress.jsonl"))),
            partial: Sink::new(output_dir.join(format!("{stem}.partial.jsonl"))),
            stdout_available: true,
            buffer: Vec::new(),
            integrity_warned: false,
            redactor,
            warning: Arc::clone(&warning),
        };
        let progress = Self {
            owner: Arc::new(Mutex::new(owner)),
            warning,
        };
        progress
            .apply(move |owner| {
                if let Err(error) = fs::create_dir_all(&output_dir) {
                    owner.warning.emit(Some(&output_dir), &error);
                }
                owner.selected(&benchmark, repetition, repetitions, read_only, list_only);
            })
            .await;
        progress
    }

    async fn apply(&self, action: impl FnOnce(&mut Owner) + Send + 'static) {
        let mut owner = Arc::clone(&self.owner).lock_owned().await;
        let span = tracing::Span::current();
        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        let job = tokio::task::spawn_blocking(move || {
            tracing::dispatcher::with_default(&dispatch, || span.in_scope(|| action(&mut owner)));
            drop(owner);
        });
        if let Err(error) = job.await {
            self.warning.emit(None, &error);
        }
    }

    pub async fn finish_publication(&self) {
        self.apply(Owner::finish_publication).await;
    }

    pub async fn advance(&self, indexes: &[usize], to: ProgressState) {
        let indexes = indexes.to_vec();
        self.apply(move |owner| {
            for index in indexes {
                match owner.model.advance(index, to) {
                    Ok(state) => owner.publish(index, state, None),
                    Err(error) => owner.refused(error),
                }
            }
        })
        .await;
    }

    pub async fn finish(&self, index: usize, record: QuestionRecord) -> QuestionRecord {
        self.finish_record(index, record, None).await
    }

    pub async fn finish_arm(
        &self,
        index: usize,
        record: QuestionRecord,
        arm: EvalArm,
    ) -> QuestionRecord {
        self.finish_record(index, record, Some(arm)).await
    }

    async fn finish_record(
        &self,
        index: usize,
        record: QuestionRecord,
        arm: Option<EvalArm>,
    ) -> QuestionRecord {
        let record = Arc::new(record);
        let evidence = Arc::clone(&record);
        self.apply(move |owner| match owner.model.finish(index, &evidence) {
            Ok(state) => owner.publish(index, state, Some((&evidence, arm))),
            Err(error) => owner.refused(error),
        })
        .await;
        Arc::unwrap_or_clone(record)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::core::instance::EvalInstance;
    use crate::bench::core::outcome::{QuestionResult, Verdict};
    use crate::bench::runner::ingest::{failed_question_result, failed_record};
    use crate::domain::QuestionType;
    use serde_json::{json, Value};
    use tracing::instrument::WithSubscriber;

    pub struct Scratch(PathBuf);
    impl Scratch {
        pub fn new() -> Self {
            let root = Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .join(".work/scratchpad/100-brain-eval-live-progress")
                .join(format!("progress-test-{}", uuid::Uuid::now_v7()));
            std::fs::create_dir_all(&root).unwrap();
            Self(root)
        }

        pub fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn result() -> QuestionResult {
        question_result("q1", Verdict::Incorrect, 0.0, false, true)
    }

    pub fn question_result(
        id: &str,
        verdict: Verdict,
        score: f64,
        ingest_failed: bool,
        retrieval_failed: bool,
    ) -> QuestionResult {
        let mut result = failed_question_result(
            &EvalInstance {
                evidence: crate::bench::datasets::Evidence::Unknown,
                question_id: id.into(),
                question: "where".into(),
                answer: "here".into(),
                question_type: QuestionType::SingleHop,
                dataset_category: None,
                conversation_id: None,
                sessions: Vec::new().into(),
            },
            "read unavailable".into(),
            ingest_failed,
        );
        result.verdict = verdict;
        result.score = score;
        result.retrieval_failed = retrieval_failed;
        result
    }

    #[tokio::test]
    async fn progress_serializes_versioned_header_and_terminal_evidence() {
        let scratch = Scratch::new();
        let meta = BenchmarkMeta::new("test", "Test", "", "heuristic", 3);
        let progress = LiveProgress::start(
            &scratch.0,
            &meta,
            (1, 2),
            true,
            false,
            Some(EvalArm::Measured),
            vec!["q1".into(), "q2".into()],
        )
        .await;
        let (events_path, partial_path) = {
            let owner = progress.owner.lock().await;
            (owner.events.path.clone(), owner.partial.path.clone())
        };
        let header = &rows(&events_path)[0];
        assert_eq!(header["version"], 1);
        assert_eq!(header["event"], "selected");
        assert_eq!(header["seq"], 0);
        assert_eq!(header["question_ids"], json!(["q1", "q2"]));
        assert_eq!(header["mode"], "read_only");
        assert_eq!(header["repetitions"], 2);
        assert_eq!(
            header["counts"],
            json!({
                "selected": 2, "pending": 2, "active": 0, "completed": 0, "failed": 0,
                "done": 0, "graded": 0, "ungraded": 0, "ingest_failed": 0,
                "retrieval_failed": 0, "accuracy": null,
            })
        );
        assert_eq!(
            partial_path,
            scratch.0.join(format!(
                "test-{}.partial.jsonl",
                meta.run_started_unix_nanos,
            ))
        );

        let ungraded = failed_record(question_result("q1", Verdict::NotJudged, 0.5, false, false));
        let evidence = serde_json::to_value(&ungraded).unwrap();
        let summary = serde_json::to_value(&ungraded.result).unwrap();
        progress.advance(&[0], ProgressState::CheckingAccess).await;
        progress.advance(&[0], ProgressState::AwaitingRead).await;
        progress.advance(&[0], ProgressState::Reading).await;
        assert_eq!(
            serde_json::to_value(progress.finish(0, ungraded).await).unwrap(),
            evidence
        );

        let events = rows(&events_path);
        assert_eq!(events.len(), 5);
        for (seq, event) in events.iter().enumerate() {
            assert_eq!(event["seq"], json!(seq));
            assert_eq!(event["run_id"], header["run_id"]);
        }
        let terminal = &events[4];
        assert_eq!(terminal["event"], "terminal");
        assert_eq!(terminal["state"], "completed");
        assert_eq!(terminal["index"], 0);
        assert_eq!(terminal["record"], evidence);
        assert_eq!(terminal["counts"]["ungraded"], 1);
        assert_eq!(terminal["counts"]["accuracy"], Value::Null);
        assert_eq!(rows(&partial_path), vec![summary]);
    }

    #[tokio::test]
    async fn progress_refuses_invalid_transitions_without_changing_counts_or_sequence() {
        let scratch = Scratch::new();
        let meta = BenchmarkMeta::new("test", "Test", "", "heuristic", 2);
        let progress = LiveProgress::start(
            &scratch.0,
            &meta,
            (1, 1),
            false,
            false,
            Some(EvalArm::Measured),
            vec!["q1".into(), "q2".into()],
        )
        .await;
        progress.advance(&[0], ProgressState::Ingesting).await;
        progress.advance(&[0], ProgressState::AwaitingRead).await;
        progress.advance(&[0], ProgressState::Reading).await;
        progress.finish(0, failed_record(result())).await;
        progress.advance(&[1], ProgressState::Ingesting).await;

        let (events_path, partial_path, counts) = {
            let owner = progress.owner.lock().await;
            assert_eq!(owner.seq, 5);
            assert!(!owner.integrity_warned);
            (
                owner.events.path.clone(),
                owner.partial.path.clone(),
                serde_json::to_value(owner.model.counts()).unwrap(),
            )
        };
        assert_eq!(counts["failed"], 1);
        assert_eq!(counts["retrieval_failed"], 1);
        assert_eq!(counts["graded"], 1);
        assert_eq!(counts["accuracy"], json!(0.0));
        let events = std::fs::read(&events_path).unwrap();
        let partial = std::fs::read(&partial_path).unwrap();

        progress.advance(&[2], ProgressState::Ingesting).await;
        progress.advance(&[1], ProgressState::Reading).await;
        progress.finish(1, failed_record(result())).await;
        progress.finish(0, failed_record(result())).await;
        let owner = progress.owner.lock().await;
        assert!(owner.integrity_warned);
        assert_eq!(owner.seq, 5);
        assert_eq!(serde_json::to_value(owner.model.counts()).unwrap(), counts);
        assert_eq!(std::fs::read(events_path).unwrap(), events);
        assert_eq!(std::fs::read(partial_path).unwrap(), partial);
    }

    #[derive(Clone, Default)]
    pub struct WarningCount(Arc<std::sync::atomic::AtomicUsize>);

    impl WarningCount {
        pub fn count(&self) -> usize {
            self.0.load(Ordering::Relaxed)
        }
    }

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for WarningCount {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _: tracing_subscriber::layer::Context<'_, S>,
        ) {
            if *event.metadata().level() == tracing::Level::WARN {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[tokio::test]
    async fn publication_open_failure_keeps_terminal_evidence() {
        use tracing_subscriber::prelude::*;
        let warnings = WarningCount::default();
        let subscriber = tracing_subscriber::registry().with(warnings.clone());

        let scratch = Scratch::new();
        let blocked = scratch.0.join("blocked");
        std::fs::write(&blocked, "regular file").unwrap();
        let meta = BenchmarkMeta::new("test", "Test", "", "heuristic", 1);
        async {
            let progress = LiveProgress::start(
                &blocked.join("output"),
                &meta,
                (1, 1),
                false,
                false,
                Some(EvalArm::Measured),
                vec!["q1".into()],
            )
            .await;
            progress.advance(&[0], ProgressState::Ingesting).await;
            let record = failed_record(question_result("q1", Verdict::Incorrect, 0.0, true, false));
            let evidence = serde_json::to_value(&record).unwrap();
            assert_eq!(
                serde_json::to_value(progress.finish(0, record).await).unwrap(),
                evidence
            );
            let owner = progress.owner.lock().await;
            let counts = serde_json::to_value(owner.model.counts()).unwrap();
            assert_eq!(owner.seq, 2);
            assert_eq!(counts["done"], 1);
            assert_eq!(counts["failed"], 1);
            assert_eq!(counts["ingest_failed"], 1);
            assert!(owner.events.file.is_none());
            assert!(owner.partial.file.is_none());
            assert!(owner.stdout_available);
        }
        .with_subscriber(subscriber)
        .await;
        assert_eq!(warnings.count(), 1);
    }

    fn rows(path: &Path) -> Vec<Value> {
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }
}
