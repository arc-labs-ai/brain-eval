use std::num::NonZeroUsize;

use super::*;
use crate::run::test_fixture::{spec, Scratch};
use crate::run::Phase;
use crate::run::{CreatedSpace, Unit, UnitState};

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

/// The spaces a run still holds are the ones it recorded creating and did
/// not record deleting. After the run ended, `cleanup` reopens the journal
/// to record further deletions; an unended run is refused (it resumes).
#[tokio::test]
async fn an_ended_run_records_the_deletion_of_the_spaces_it_left() {
    let scratch = Scratch::new();
    let writer = RunWriter::start(
        scratch.path().to_owned(),
        spec('c'),
        String::new(),
        Redactor::default(),
    )
    .await
    .unwrap();
    let created = |n: usize| CreatedSpace::Delegated {
        selector: format!("eval:run:1:{n}"),
    };
    for n in 0..3 {
        let space = writer
            .journal()
            .space(NonZeroUsize::MIN, &format!("conv-{n}"));
        space
            .record(|space| Event::SpaceCreated {
                space,
                created: created(n),
            })
            .await
            .unwrap();
    }
    writer
        .journal()
        .record(Event::SpaceDeleted {
            selector: "eval:run:1:1".into(),
        })
        .await
        .unwrap();
    let path = writer.path().to_owned();
    writer
        .finish(Event::RunFailed {
            unit: None,
            cause: crate::run::Failure::Run,
        })
        .await
        .unwrap();
    let left = |path: &Path| crate::run::replay(&path.join("events.jsonl")).unwrap().0;
    assert_eq!(left(&path).spaces_left(), [created(0), created(2)]);

    let reopened = RunWriter::reopen_ended(
        RunFolder::find(scratch.path(), None).unwrap(),
        Redactor::default(),
    )
    .await
    .unwrap();
    reopened
        .journal()
        .record(Event::SpaceDeleted {
            selector: "eval:run:1:0".into(),
        })
        .await
        .unwrap();
    reopened.close().await.unwrap();
    let state = left(&path);
    assert_eq!(state.spaces_left(), [created(2)]);
    assert_eq!(state.phase(), Phase::Failed);
}

#[tokio::test]
async fn an_unended_run_is_not_reopened_for_cleanup() {
    let scratch = Scratch::new();
    let writer = RunWriter::start(
        scratch.path().to_owned(),
        spec('d'),
        String::new(),
        Redactor::default(),
    )
    .await
    .unwrap();
    writer.close().await.unwrap();
    let error = RunWriter::reopen_ended(
        RunFolder::find(scratch.path(), None).unwrap(),
        Redactor::default(),
    )
    .await
    .err()
    .expect("an unended run resumes instead");
    assert!(error.to_string().contains("has not ended"), "{error}");
}
