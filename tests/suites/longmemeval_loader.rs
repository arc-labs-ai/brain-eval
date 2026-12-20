//! Golden parser test — runs the [`LongMemEvalS`] loader against a
//! small fixture file shipped in `tests/fixtures/`. Doesn't need a
//! live server, doesn't download anything, runs in milliseconds.
//!
//! The fixture is shaped like the real `longmemeval_s.json`, including the
//! two things that were being thrown away: the parallel `haystack_dates`
//! array, and abstention marked by an `_abs` suffix on the `question_id`
//! rather than by a `question_type`. It is also deliberately *untidy* —
//! `smoke-004` and `smoke-006` list their sessions out of date order — because
//! a fixture whose array order already matches its dates cannot tell a loader
//! that sorts from one that doesn't.
//!
//! What it proves:
//!
//! 1. The loader resolves `longmemeval/longmemeval_s.json` under the
//!    given datasets dir.
//! 2. Every documented `question_type` tag maps to the right
//!    [`QuestionType`] variant, and an `_abs` id outranks the tag.
//! 3. Sessions are ingested in `haystack_dates` order, with turns intact.
//! 4. Each turn carries its session's date as structured source time.
//! 5. A row with no dates keeps its source order.

use std::path::PathBuf;

use brain_db_sdk::wire::types::{CivilDateTime, CreatedAt, TimePoint, TimePrecision};
use brain_eval::bench::core::benchmark::Benchmark;
use brain_eval::bench::core::instance::EvalInstance;
use brain_eval::bench::datasets::longmemeval::LongMemEvalS;
use brain_eval::domain::QuestionType;

/// Stage the smoke fixture under a temp `BRAIN_EVAL_DATASETS_DIR`-shaped
/// directory and return the path. Each test gets its own temp dir.
fn stage_smoke_fixture() -> tempdir::TempDir {
    let dir = tempdir::TempDir::new("brain-eval-lme").expect("temp dir");
    let nested = dir.path().join("longmemeval");
    std::fs::create_dir_all(&nested).expect("mkdir");

    let src = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("longmemeval_smoke.json");
    let dst = nested.join("longmemeval_s.json");
    std::fs::copy(&src, &dst).expect("copy fixture");
    dir
}

/// Load the fixture and return the instance with this `question_id`.
fn instance(instances: &[EvalInstance], question_id: &str) -> EvalInstance {
    instances
        .iter()
        .find(|i| i.question_id == question_id)
        .unwrap_or_else(|| panic!("{question_id} present in fixture"))
        .clone()
}

/// The first turn's content of each session, in ingest order.
fn session_order(inst: &EvalInstance) -> Vec<&str> {
    inst.sessions
        .iter()
        .map(|s| s.turns[0].content.as_str())
        .collect()
}

#[test]
fn loads_smoke_fixture_into_seven_instances() {
    let dir = stage_smoke_fixture();
    let instances = LongMemEvalS
        .load(dir.path())
        .expect("smoke fixture must parse");
    assert_eq!(instances.len(), 7, "fixture has 7 rows");
}

#[test]
fn question_type_tags_map_correctly() {
    let dir = stage_smoke_fixture();
    let instances = LongMemEvalS.load(dir.path()).expect("parse");

    // Lookup by question_id; we don't rely on order beyond the fixture
    // being well-formed.
    let by_id: std::collections::HashMap<&str, QuestionType> = instances
        .iter()
        .map(|i| (i.question_id.as_str(), i.question_type))
        .collect();

    assert_eq!(by_id["smoke-001"], QuestionType::SingleHop);
    assert_eq!(by_id["smoke-002"], QuestionType::Preference);
    assert_eq!(by_id["smoke-003"], QuestionType::MultiHop);
    assert_eq!(by_id["smoke-004"], QuestionType::KnowledgeUpdate);
    assert_eq!(by_id["smoke-006"], QuestionType::Temporal);
    assert_eq!(by_id["smoke-007"], QuestionType::SingleHop);
}

/// An `_abs` suffix on the `question_id` is how the release marks abstention;
/// the row's `question_type` stays set to the dimension it would otherwise
/// have had (`single-session-user` here). Reading the tag alone files the
/// question under single-hop and leaves the abstention dimension empty.
#[test]
fn an_abs_suffix_outranks_the_question_type_tag() {
    let dir = stage_smoke_fixture();
    let instances = LongMemEvalS.load(dir.path()).expect("parse");
    let abstain = instance(&instances, "smoke-005_abs");

    assert_eq!(abstain.question_type, QuestionType::Abstention);
    // The native label is preserved, so the release's own per-type counts
    // remain reproducible from a report.
    assert_eq!(
        abstain.dataset_category.as_deref(),
        Some("single-session-user"),
    );
}

/// LongMemEval ships the refusal itself as the abstention row's `answer`, so
/// it is the grading target verbatim. This is the opposite of LoCoMo's
/// category 5, whose `adversarial_answer` is the distractor you produce when
/// you fall for the false premise.
#[test]
fn abstention_grades_on_the_shipped_refusal() {
    let dir = stage_smoke_fixture();
    let instances = LongMemEvalS.load(dir.path()).expect("parse");
    let abstain = instance(&instances, "smoke-005_abs");

    assert!(
        abstain
            .answer
            .starts_with("You did not mention this information."),
        "the shipped refusal must survive as the grading target, got {:?}",
        abstain.answer,
    );
}

#[test]
fn sessions_and_turns_survive_round_trip() {
    let dir = stage_smoke_fixture();
    let instances = LongMemEvalS.load(dir.path()).expect("parse");

    let multi = instance(&instances, "smoke-003");
    assert_eq!(multi.sessions.len(), 2);
    // The real LongMemEval release ships sessions as bare turn lists with
    // no inline ids, so the loader assigns positional ids — after ordering,
    // so `session-0` is the earliest.
    assert_eq!(multi.sessions[0].session_id, "session-0");
    assert_eq!(multi.sessions[1].session_id, "session-1");

    let first_turn = &multi.sessions[1].turns[0];
    assert_eq!(first_turn.role, "user");
    assert!(first_turn.content.contains("auth-rewrite"));
}

/// Sessions are ingested in `haystack_dates` order, not in the order the
/// release listed them.
///
/// `smoke-006` lists twelve sessions scrambled, labelled by chronological
/// position so a wrong order reads straight off the failure. The labels cross
/// the 9→10 boundary, and the scramble includes a same-day inversion that
/// differs only in clock time (`stop 6` / `stop 7`, both 2023/05/24) — which
/// is the only kind that occurs in the real file, where all 3,167 inverted
/// pairs are inside one day.
///
/// This is *ingest* order, and that is why it matters: the server's
/// space-timeline index is keyed on `created_at`, and the temporal-edge worker
/// walks that index to pick each memory's `FollowedBy` predecessor. The
/// sequence pushed here is the narrative chain the server builds.
#[test]
fn sessions_are_ingested_in_date_order() {
    let dir = stage_smoke_fixture();
    let instances = LongMemEvalS.load(dir.path()).expect("parse");
    let scrambled = instance(&instances, "smoke-006");

    assert_eq!(
        session_order(&scrambled),
        vec![
            "stop 1", "stop 2", "stop 3", "stop 4", "stop 5", "stop 6", "stop 7", "stop 8",
            "stop 9", "stop 10", "stop 11", "stop 12",
        ],
        "sessions must be ingested in haystack_dates order",
    );
}

/// The same ordering, where getting it wrong changes the answer rather than
/// just a label: `smoke-004` states the old employer (Shopify) in the session
/// dated earlier and the new one (Stripe) in the session dated later, but
/// lists Stripe first. Ingested as listed, the corpus claims the user moved
/// from Stripe to Shopify.
#[test]
fn a_knowledge_update_ingests_the_old_value_first() {
    let dir = stage_smoke_fixture();
    let instances = LongMemEvalS.load(dir.path()).expect("parse");
    let update = instance(&instances, "smoke-004");

    let order = session_order(&update);
    assert!(
        order[0].contains("Shopify"),
        "the earlier-dated session must be ingested first, got {order:?}",
    );
    assert!(
        order[1].contains("Stripe"),
        "the later-dated session must be ingested second, got {order:?}",
    );
}

/// Each turn carries its session's civil minute as the anchor for relative
/// references in the utterance.
#[test]
fn turns_carry_their_session_date_as_an_event_time() {
    let dir = stage_smoke_fixture();
    let instances = LongMemEvalS.load(dir.path()).expect("parse");
    let single = instance(&instances, "smoke-001");

    let expected = CreatedAt {
        value: TimePoint::Civil(CivilDateTime {
            year: 2023,
            month: 5,
            day: 20,
            hour: 2,
            minute: 21,
            second: 0,
            nanosecond: 0,
        }),
        precision: TimePrecision::Minute,
        zone: None,
    };
    for turn in &single.sessions[0].turns {
        assert_eq!(
            turn.source_context
                .as_ref()
                .and_then(|context| context.created_at.as_ref()),
            Some(&expected)
        );
    }

    let scrambled = instance(&instances, "smoke-006");
    let stamps: Vec<_> = scrambled
        .sessions
        .iter()
        .map(|session| {
            let Some(CreatedAt {
                value: TimePoint::Civil(dt),
                precision: TimePrecision::Minute,
                ..
            }) = session.turns[0]
                .source_context
                .as_ref()
                .and_then(|context| context.created_at.as_ref())
            else {
                panic!("each session must have a civil minute")
            };
            (dt.year, dt.month, dt.day, dt.hour, dt.minute)
        })
        .collect();
    assert!(
        stamps.windows(2).all(|w| w[0] < w[1]),
        "source times must ascend with ingest order: {stamps:?}",
    );
}

/// A row shipping no `haystack_dates` keeps its source order and gets no source
/// times. Inventing an order from a missing chronology would be worse than
/// losing the anchoring.
#[test]
fn an_undated_row_keeps_its_source_order() {
    let dir = stage_smoke_fixture();
    let instances = LongMemEvalS.load(dir.path()).expect("parse");
    let undated = instance(&instances, "smoke-007");

    assert_eq!(
        session_order(&undated),
        vec!["undated first", "undated second"]
    );
    assert!(undated.sessions.iter().flat_map(|s| &s.turns).all(|t| t
        .source_context
        .as_ref()
        .and_then(|context| context.created_at.as_ref())
        .is_none()));
}

// ---------------------------------------------------------------------------
// In-tree tempdir helper.
//
// brain-eval is a standalone crate; we don't pull in the `tempfile` /
// `tempdir` workspace dependency just for one test. This shim writes
// to `std::env::temp_dir()` with a randomized suffix and cleans up
// on drop.
// ---------------------------------------------------------------------------

mod tempdir {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    pub struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        pub fn new(prefix: &str) -> std::io::Result<Self> {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let suffix = COUNTER.fetch_add(1, Ordering::Relaxed);
            // The process id is load-bearing: `COUNTER` is per-process and so
            // starts at 0 in every one of them, and nextest runs each test in
            // its own process. Without the pid, two tests entering this
            // function in the same nanosecond build the same path,
            // `create_dir_all` succeeds for both, and the first to finish
            // deletes the other's fixture while it is still being read.
            let pid = std::process::id();
            let path = std::env::temp_dir().join(format!("{prefix}-{pid}-{nanos}-{suffix}"));
            std::fs::create_dir_all(&path)?;
            Ok(Self { path })
        }

        pub fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}
