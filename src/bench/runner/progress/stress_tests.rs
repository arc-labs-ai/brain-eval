use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader};
use std::sync::atomic::AtomicUsize;

use serde_json::{json, Value};
use tokio::sync::Notify;
use tracing::instrument::WithSubscriber;
use tracing_subscriber::prelude::*;

use super::tests::{question_result, Scratch, WarningCount};
use super::*;
use crate::bench::core::outcome::Verdict;
use crate::bench::report::run_report::{PlanTrace, RetrievedMemory};
use crate::bench::runner::ingest::failed_record;

async fn paths(progress: &LiveProgress) -> (PathBuf, PathBuf) {
    let owner = progress.owner.lock().await;
    (owner.events.path.clone(), owner.partial.path.clone())
}

fn recover_rows(path: &Path) -> Vec<Value> {
    let mut reader = BufReader::new(File::open(path).unwrap());
    let mut line = Vec::new();
    let mut rows = Vec::new();
    while reader.read_until(b'\n', &mut line).unwrap() != 0 {
        if !line.ends_with(b"\n") {
            break;
        }
        let Ok(row) = serde_json::from_slice::<Value>(&line) else {
            break;
        };
        rows.push(row);
        line.clear();
    }
    rows
}

fn assert_counts(events: &[Value], expected_selected: u64) {
    for (seq, event) in events.iter().enumerate() {
        assert_eq!(event["seq"], json!(seq));
        let counts = &event["counts"];
        let count = |field: &str| counts[field].as_u64().unwrap();
        assert_eq!(count("selected"), expected_selected);
        assert_eq!(
            count("selected"),
            count("pending") + count("active") + count("completed") + count("failed")
        );
        assert_eq!(count("done"), count("completed") + count("failed"));
        assert_eq!(count("done"), count("graded") + count("ungraded"));
        assert_eq!(counts["accuracy"].is_null(), count("graded") == 0);
    }
}

fn record(id: &str, verdict: Verdict, ingest: bool, retrieval: bool) -> QuestionRecord {
    failed_record(question_result(
        id,
        verdict,
        verdict.score(),
        ingest,
        retrieval,
    ))
}

#[tokio::test]
async fn concurrent_completion_and_duplicate_delivery_preserve_counts() {
    let scratch = Scratch::new();
    let meta = BenchmarkMeta::new("stress", "Stress", "", "heuristic", 6);
    let ids = (0..6).map(|index| format!("q{index}")).collect();
    let progress = LiveProgress::start(
        scratch.path(),
        &meta,
        (1, 1),
        false,
        false,
        Some(EvalArm::Measured),
        ids,
    )
    .await;
    let (events_path, partial_path) = paths(&progress).await;
    progress
        .advance(&[0, 1, 2, 3, 4], ProgressState::Ingesting)
        .await;
    progress
        .advance(&[0, 1, 3], ProgressState::AwaitingRead)
        .await;

    let reading = Notify::new();
    let release = Notify::new();
    tokio::join!(
        async {
            progress.advance(&[0], ProgressState::Reading).await;
            reading.notify_one();
            release.notified().await;
            progress
                .finish(0, record("q0", Verdict::Correct, false, false))
                .await;
        },
        async {
            reading.notified().await;
            progress.advance(&[1], ProgressState::Reading).await;
            progress
                .finish(1, record("q1", Verdict::NotJudged, false, false))
                .await;
            let before = recover_rows(&events_path);
            let terminal = before.last().unwrap();
            assert_eq!(terminal["event"], "terminal");
            assert_eq!(terminal["index"], 1);
            assert_eq!(terminal["state"], "completed");
            assert_eq!(terminal["counts"]["active"], 3);
            assert_eq!(terminal["counts"]["accuracy"], Value::Null);
            assert_eq!(
                before.iter().rfind(|row| row["index"] == 0).unwrap()["state"],
                "reading"
            );
            let summaries = recover_rows(&partial_path);
            tokio::join!(
                progress.finish(1, record("q1", Verdict::Correct, false, false)),
                progress.finish(5, record("q5", Verdict::Correct, false, false)),
            );
            {
                let owner = progress.owner.lock().await;
                assert!(owner.integrity_warned);
                assert_eq!(json!(owner.seq), terminal["seq"]);
                assert_eq!(
                    serde_json::to_value(owner.model.counts()).unwrap(),
                    terminal["counts"]
                );
            }
            assert_eq!(recover_rows(&events_path), before);
            assert_eq!(recover_rows(&partial_path), summaries);
            release.notify_one();
        },
    );
    progress
        .finish(2, record("q2", Verdict::Incorrect, true, false))
        .await;
    progress.advance(&[3], ProgressState::Reading).await;
    progress
        .finish(3, record("q3", Verdict::Incorrect, false, true))
        .await;
    progress
        .finish(4, record("q4", Verdict::Incorrect, true, true))
        .await;

    let events = recover_rows(&events_path);
    assert_counts(&events, 6);
    let terminals: Vec<_> = events
        .iter()
        .filter(|row| row["event"] == "terminal")
        .collect();
    let indexes: Vec<_> = terminals
        .iter()
        .map(|row| row["index"].as_u64().unwrap())
        .collect();
    assert_eq!(indexes, [1, 0, 2, 3, 4]);
    for (row, ingest, retrieval) in [
        (terminals[2], 1, 0),
        (terminals[3], 1, 1),
        (terminals[4], 2, 2),
    ] {
        assert_eq!(row["state"], "failed");
        assert_eq!(row["counts"]["ingest_failed"], ingest);
        assert_eq!(row["counts"]["retrieval_failed"], retrieval);
    }
    for event in events
        .iter()
        .take_while(|row| row["seq"] != terminals[1]["seq"])
    {
        assert_eq!(event["counts"]["accuracy"], Value::Null);
    }
    assert_eq!(
        events.last().unwrap()["counts"],
        json!({
            "selected": 6, "pending": 1, "active": 0, "completed": 2, "failed": 3,
            "done": 5, "graded": 4, "ungraded": 1, "ingest_failed": 2,
            "retrieval_failed": 2, "accuracy": 0.25,
        })
    );
}

struct ShortWriteThenError {
    file: File,
    write_calls: Arc<AtomicUsize>,
}

impl Write for ShortWriteThenError {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.write_calls.fetch_add(1, Ordering::Relaxed) == 0 {
            self.file.write(&bytes[..3])
        } else {
            Err(io::Error::other("injected write failure"))
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

async fn read_only_progress(output: &Path, ids: &[&str]) -> LiveProgress {
    let meta = BenchmarkMeta::new("stress-read", "Stress read", "", "heuristic", ids.len());
    LiveProgress::start(
        output,
        &meta,
        (1, 1),
        true,
        false,
        Some(EvalArm::Measured),
        ids.iter().map(|id| (*id).into()).collect(),
    )
    .await
}

async fn begin_reading(progress: &LiveProgress, indexes: &[usize]) {
    progress
        .advance(indexes, ProgressState::CheckingAccess)
        .await;
    progress.advance(indexes, ProgressState::AwaitingRead).await;
    progress.advance(indexes, ProgressState::Reading).await;
}

#[tokio::test]
async fn interruption_and_append_failure_preserve_recoverable_prefix() {
    let scratch = Scratch::new();
    let progress = read_only_progress(&scratch.path().join("interrupted"), &["q0"]).await;
    let (events_path, partial_path) = paths(&progress).await;
    begin_reading(&progress, &[0]).await;
    drop(progress);
    let prefix = recover_rows(&events_path);
    OpenOptions::new()
        .append(true)
        .open(&events_path)
        .unwrap()
        .write_all(b"{\"seq\":")
        .unwrap();
    assert_eq!(recover_rows(&events_path), prefix);
    assert_counts(&prefix, 1);
    assert_eq!(prefix.len(), 4);
    assert_eq!(prefix[3]["state"], "reading");
    assert_eq!(prefix[3]["counts"]["active"], 1);
    assert!(prefix.iter().all(|row| row["event"] != "terminal"));
    assert!(recover_rows(&partial_path).is_empty());

    let warnings = WarningCount::default();
    async {
        let progress =
            read_only_progress(&scratch.path().join("append-fault"), &["q0", "q1"]).await;
        let (events_path, partial_path) = paths(&progress).await;
        begin_reading(&progress, &[0, 1]).await;
        let before = fs::read(&events_path).unwrap();
        let write_calls = Arc::new(AtomicUsize::new(0));
        let writer = ShortWriteThenError {
            file: OpenOptions::new().append(true).open(&events_path).unwrap(),
            write_calls: Arc::clone(&write_calls),
        };
        progress
            .apply(move |owner| owner.events.file.as_mut().unwrap().replace_writer(writer))
            .await;

        let mut summaries = Vec::new();
        for (index, id) in ["q0", "q1"].into_iter().enumerate() {
            let record = record(id, Verdict::NotJudged, false, false);
            let evidence = serde_json::to_value(&record).unwrap();
            summaries.push(serde_json::to_value(&record.result).unwrap());
            assert_eq!(
                serde_json::to_value(progress.finish(index, record).await).unwrap(),
                evidence
            );
            let owner = progress.owner.lock().await;
            assert!(owner.events.file.is_none());
            assert!(owner.partial.file.is_some());
            assert!(owner.stdout_available);
            assert_eq!(owner.seq, 7 + index as u64);
            assert_eq!(
                serde_json::to_value(owner.model.counts()).unwrap()["done"],
                json!(index + 1)
            );
            assert_eq!(write_calls.load(Ordering::Relaxed), 2);
        }
        let torn = fs::read(&events_path).unwrap();
        let fragment = torn.strip_prefix(before.as_slice()).unwrap();
        assert_eq!(fragment.len(), 3);
        assert!(!fragment.contains(&b'\n'));
        let recovered = recover_rows(&events_path);
        assert_eq!(recovered.len(), 7);
        assert_counts(&recovered, 2);
        assert_eq!(recovered[6]["counts"]["done"], 0);
        assert_eq!(recover_rows(&partial_path), summaries);
    }
    .with_subscriber(tracing_subscriber::registry().with(warnings.clone()))
    .await;
    assert_eq!(warnings.count(), 1);

    let blocked = scratch.path().join("blocked");
    fs::write(&blocked, b"regular file").unwrap();
    let warnings = WarningCount::default();
    async {
        let progress = read_only_progress(&blocked.join("output"), &["q0"]).await;
        begin_reading(&progress, &[0]).await;
        let record = record("q0", Verdict::NotJudged, false, false);
        let evidence = serde_json::to_value(&record).unwrap();
        assert_eq!(
            serde_json::to_value(progress.finish(0, record).await).unwrap(),
            evidence
        );
        let owner = progress.owner.lock().await;
        assert!(owner.events.file.is_none());
        assert!(owner.partial.file.is_none());
        assert!(owner.stdout_available);
        assert_eq!(owner.seq, 4);
        assert_eq!(
            serde_json::to_value(owner.model.counts()).unwrap()["done"],
            1
        );
    }
    .with_subscriber(tracing_subscriber::registry().with(warnings.clone()))
    .await;
    assert_eq!(warnings.count(), 1);
}

#[tokio::test]
async fn only_orderly_finish_syncs_open_sinks_and_isolates_sync_failure() {
    let scratch = Scratch::new();
    for (directory, fail_events) in [("finish", false), ("sync-fault", true)] {
        let warnings = WarningCount::default();
        async {
            let progress = read_only_progress(&scratch.path().join(directory), &["q0"]).await;
            let (events_path, partial_path) = paths(&progress).await;
            if fail_events {
                progress
                    .apply(|owner| owner.events.file.as_mut().unwrap().fail_sync())
                    .await;
            }
            let (event_syncs, partial_syncs) = {
                let owner = progress.owner.lock().await;
                (
                    owner.events.file.as_ref().unwrap().sync_attempts(),
                    owner.partial.file.as_ref().unwrap().sync_attempts(),
                )
            };

            begin_reading(&progress, &[0]).await;
            let record = record("q0", Verdict::NotJudged, false, false);
            let evidence = serde_json::to_value(&record).unwrap();
            let summary = serde_json::to_value(&record.result).unwrap();
            let returned = progress.finish(0, record).await;
            assert_eq!(
                event_syncs.load(Ordering::Relaxed),
                0,
                "event append attempted a sync"
            );
            assert_eq!(
                partial_syncs.load(Ordering::Relaxed),
                0,
                "partial append attempted a sync"
            );
            assert_eq!(warnings.count(), 0);
            let events = recover_rows(&events_path);
            assert_eq!(events.len(), 5);
            assert_counts(&events, 1);
            assert_eq!(events[4]["record"], evidence);
            assert_eq!(recover_rows(&partial_path), std::slice::from_ref(&summary));

            progress.finish_publication().await;
            progress.finish_publication().await;
            let owner = progress.owner.lock().await;
            assert_eq!(event_syncs.load(Ordering::Relaxed), 1);
            assert_eq!(partial_syncs.load(Ordering::Relaxed), 1);
            assert!(owner.events.file.is_none());
            assert!(owner.partial.file.is_none());
            assert!(owner.stdout_available);
            assert_eq!(owner.seq, 4);
            assert_eq!(
                serde_json::to_value(owner.model.counts()).unwrap(),
                events[4]["counts"]
            );
            assert_eq!(serde_json::to_value(returned).unwrap(), evidence);
            assert_eq!(recover_rows(&events_path), events);
            assert_eq!(recover_rows(&partial_path), [summary]);
        }
        .with_subscriber(tracing_subscriber::registry().with(warnings.clone()))
        .await;
        assert_eq!(warnings.count(), usize::from(fail_events));
    }
}

async fn work(progress: &LiveProgress) -> (usize, usize, usize) {
    let owner = progress.owner.lock().await;
    (
        owner.model.slot_lookups(),
        owner.events.append_count,
        owner.partial.append_count,
    )
}

#[tokio::test]
async fn inventory_and_drill_down_have_bounded_transition_work() {
    let scratch = Scratch::new();
    let empty = read_only_progress(&scratch.path().join("empty"), &[]).await;
    let (empty_events, empty_partial) = paths(&empty).await;
    let events = recover_rows(&empty_events);
    assert_eq!(events.len(), 1);
    assert_eq!(events[0]["event"], "selected");
    assert_eq!(events[0]["question_ids"], json!([]));
    assert_counts(&events, 0);
    assert!(recover_rows(&empty_partial).is_empty());

    let selected = vec!["dataset-q3".to_owned(), "dataset-q9".to_owned()];
    let mut run_ids = Vec::new();
    for repetition in 1..=2 {
        let meta = BenchmarkMeta::new("filtered", "Filtered", "", "heuristic", selected.len());
        let progress = LiveProgress::start(
            &scratch.path().join(format!("pass-{repetition}")),
            &meta,
            (repetition, 2),
            true,
            false,
            Some(EvalArm::Measured),
            selected.clone(),
        )
        .await;
        let (events_path, partial_path) = paths(&progress).await;
        begin_reading(&progress, &[0]).await;
        let mut record = record(&selected[0], Verdict::NotJudged, false, false);
        record.result.system_answer = "Acme Corporation".into();
        record.result.memories_retrieved = 1;
        record.result.retrieved_memory_contents = vec!["Alice works at Acme".into()];
        record.retrieved.push(RetrievedMemory {
            matched_statements: Vec::new(),
            exchange: Vec::new(),
            memory_id: "42".into(),
            text: "Alice works at Acme".into(),
            created_at: None,
            ingested_at: 1,
            assertion: None,
            similarity_score: 0.75,
            fused_score: 0.5,
            rerank_score: Some(0.25),
            confidence: 1.0,
            contributing_retrievers: vec!["semantic".into()],
            graph: Some(Default::default()),
        });
        record.plan_trace = Some(PlanTrace {
            trace_text: "route: semantic".into(),
            total_latency_ms: 1.0,
        });
        let expected = serde_json::to_value(&record).unwrap();
        let summary = serde_json::to_value(&record.result).unwrap();
        progress.finish(0, record).await;
        let events = recover_rows(&events_path);
        assert_counts(&events, 2);
        let header = &events[0];
        assert_eq!(header["question_ids"], json!(selected));
        assert_eq!(header["repetition"], json!(repetition));
        assert_eq!(header["repetitions"], 2);
        assert_eq!(header["mode"], "read_only");
        let run_id = Uuid::parse_str(header["run_id"].as_str().unwrap()).unwrap();
        run_ids.push(run_id);
        assert!(events.iter().all(|row| row["run_id"] == header["run_id"]));
        let terminal = events
            .iter()
            .find(|row| row["event"] == "terminal" && row["index"] == 0)
            .unwrap();
        assert_eq!(terminal["record"], expected);
        let decoded: QuestionRecord = serde_json::from_value(terminal["record"].clone()).unwrap();
        assert_eq!(serde_json::to_value(decoded).unwrap(), expected);
        assert_eq!(terminal["counts"]["ungraded"], 1);
        assert_eq!(terminal["counts"]["graded"], 0);
        assert_eq!(recover_rows(&partial_path), vec![summary]);
    }
    assert_ne!(run_ids[0], run_ids[1]);

    let mut observed = Vec::new();
    for selected_count in [2, 2048] {
        let meta = BenchmarkMeta::new("work", "Work", "", "heuristic", selected_count);
        let ids = (0..selected_count)
            .map(|index| format!("q{index}"))
            .collect();
        let progress = LiveProgress::start(
            &scratch.path().join(format!("size-{selected_count}")),
            &meta,
            (1, 1),
            false,
            false,
            Some(EvalArm::Measured),
            ids,
        )
        .await;
        let mut samples = vec![work(&progress).await];
        for state in [
            ProgressState::Ingesting,
            ProgressState::AwaitingRead,
            ProgressState::Reading,
        ] {
            progress.advance(&[0], state).await;
            samples.push(work(&progress).await);
        }
        progress
            .finish(0, record("q0", Verdict::Correct, false, false))
            .await;
        samples.push(work(&progress).await);
        let deltas: Vec<_> = samples
            .windows(2)
            .map(|pair| {
                let [(slots, events, summaries), (next_slots, next_events, next_summaries)] = pair
                else {
                    unreachable!("two counter samples");
                };
                (
                    next_slots - slots,
                    next_events - events,
                    next_summaries - summaries,
                )
            })
            .collect();
        observed.push(deltas);
        let (events_path, partial_path) = paths(&progress).await;
        assert_counts(&recover_rows(&events_path), selected_count as u64);
        assert_eq!(recover_rows(&partial_path).len(), 1);
    }
    assert_eq!(observed[0], observed[1]);
    assert_eq!(observed[0], [(1, 1, 0), (1, 1, 0), (1, 1, 0), (2, 1, 1)]);
}

#[tokio::test]
async fn measured_evidence_and_pre_arm_failure_both_publish_partial_rows() {
    let scratch = Scratch::new();
    let progress = read_only_progress(scratch.path(), &["q0", "q1"]).await;
    let (events_path, partial_path) = paths(&progress).await;
    begin_reading(&progress, &[0]).await;

    let mut measured = record("q0", Verdict::Correct, false, false);
    measured.result.system_answer = "measured answer".into();
    measured.plan_trace = Some(PlanTrace {
        trace_text: "measured trace".into(),
        total_latency_ms: 1.0,
    });
    let expected_record = serde_json::to_value(&measured).unwrap();
    let expected_measured = serde_json::to_value(&measured.result).unwrap();
    progress.finish_arm(0, measured, EvalArm::Measured).await;

    let events = recover_rows(&events_path);
    assert_eq!(events[0]["event"], "selected");
    assert_eq!(events[0]["progress_arm"], "measured");
    let [terminal] = events
        .iter()
        .filter(|row| row["event"] == "terminal")
        .collect::<Vec<_>>()[..]
    else {
        panic!("expected one measured terminal event");
    };
    assert_eq!(terminal["index"], 0);
    assert_eq!(terminal["arm"], "measured");
    assert_eq!(terminal["record"], expected_record);
    assert_eq!(
        recover_rows(&partial_path),
        std::slice::from_ref(&expected_measured)
    );

    progress.advance(&[1], ProgressState::CheckingAccess).await;
    let failure = record("q1", Verdict::Incorrect, true, false);
    let expected_failure_record = serde_json::to_value(&failure).unwrap();
    let expected_failure = serde_json::to_value(&failure.result).unwrap();
    progress.finish(1, failure).await;
    progress.finish_publication().await;

    let events = recover_rows(&events_path);
    assert_counts(&events, 2);
    assert_eq!(
        events
            .iter()
            .filter(|row| row["event"] == "terminal")
            .count(),
        2
    );
    let terminal = events.last().unwrap();
    assert_eq!(terminal["event"], "terminal");
    assert_eq!(terminal["index"], 1);
    assert_eq!(terminal["state"], "failed");
    assert!(terminal.get("arm").is_none());
    assert_eq!(terminal["record"], expected_failure_record);
    assert_eq!(
        terminal["counts"],
        json!({
            "selected": 2, "pending": 0, "active": 0, "completed": 1,
            "failed": 1, "done": 2, "graded": 2, "ungraded": 0,
            "ingest_failed": 1, "retrieval_failed": 0, "accuracy": 0.5,
        })
    );
    assert_eq!(
        recover_rows(&partial_path),
        [expected_measured, expected_failure]
    );
}

#[tokio::test]
async fn control_evidence_preserves_full_failed_record_and_skips_partial() {
    let scratch = Scratch::new();
    let meta = BenchmarkMeta::new("control", "Control", "", "heuristic", 1);
    let progress = LiveProgress::start(
        scratch.path(),
        &meta,
        (1, 1),
        true,
        false,
        Some(EvalArm::None),
        vec!["q0".into()],
    )
    .await;
    let (events_path, partial_path) = paths(&progress).await;
    begin_reading(&progress, &[0]).await;
    let mut failed = record("q0", Verdict::Incorrect, false, true);
    failed.result.system_answer = "unavailable".into();
    failed.plan_trace = Some(PlanTrace {
        trace_text: "control trace".into(),
        total_latency_ms: 1.0,
    });
    let expected = serde_json::to_value(&failed).unwrap();
    progress.finish_arm(0, failed, EvalArm::None).await;
    progress.finish_publication().await;

    let events = recover_rows(&events_path);
    assert_counts(&events, 1);
    assert_eq!(events[0]["progress_arm"], "none");
    let [terminal] = events
        .iter()
        .filter(|row| row["event"] == "terminal")
        .collect::<Vec<_>>()[..]
    else {
        panic!("expected one terminal event");
    };
    assert_eq!(terminal["arm"], "none");
    assert_eq!(terminal["record"], expected);
    assert_eq!(terminal["state"], "failed");
    let counts = &terminal["counts"];
    assert_eq!(counts["done"], 1);
    assert_eq!(counts["active"], 0);
    assert_eq!(counts["pending"], 0);
    assert_eq!(counts["retrieval_failed"], 1);
    assert_eq!(counts["ingest_failed"], 0);
    assert_eq!(counts["accuracy"], json!(0.0));
    assert!(recover_rows(&partial_path).is_empty());
}
