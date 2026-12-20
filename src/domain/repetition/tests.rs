use super::*;
use crate::domain::{
    Answerability, IngestScope, Limit, ManifestPath, Namespace, Provisioning, Selection, TurnCap,
    Window,
};

fn selection(conversation: Option<&str>) -> Selection {
    Selection::new(
        conversation.map(|id| id.parse().expect("conversation id")),
        None,
        None,
        Window::new(0, Limit::All),
        Answerability::Any,
    )
}

fn manifest() -> ManifestPath {
    "runs/m.json".parse().expect("manifest")
}

fn fresh(record: Option<ManifestPath>) -> RunTarget {
    RunTarget::fresh(
        Provisioning::Service,
        record,
        IngestScope::new(TurnCap::All),
        &selection(None),
    )
    .expect("fresh target")
}

fn existing() -> RunTarget {
    let namespace: Namespace = "eval".parse().expect("namespace");
    RunTarget::existing(
        "eval/conv-42".parse().expect("space ref"),
        "SPACE_KEY".parse().expect("key env"),
        None,
        &namespace,
        &selection(Some("conv-42")),
    )
    .expect("existing target")
}

fn recorded() -> RunTarget {
    let namespace: Namespace = "eval".parse().expect("namespace");
    RunTarget::recorded(namespace.clone(), &namespace, &selection(None)).expect("recorded target")
}

fn replay() -> RunTarget {
    RunTarget::replay(manifest(), &selection(None)).expect("replay target")
}

fn repeat(
    count: u16,
    scope: RepeatScope,
    target: &RunTarget,
) -> Result<Repetition, RepetitionError> {
    Repetition::new(count, scope, Tolerance::default(), target)
}

#[test]
fn one_observation_is_a_single_read() {
    let once = Repetition::once();
    assert_eq!(once.count().get(), 1);
    assert_eq!(once.scope(), RepeatScope::Read);
    assert!(once.tolerance().get().abs() < f64::EPSILON);
}

#[test]
fn a_fresh_corpus_repeats_up_to_the_maximum_in_either_scope() {
    let target = fresh(None);
    for scope in [RepeatScope::Read, RepeatScope::Full] {
        for count in [1, 2, MAX_REPETITIONS] {
            let repetition = repeat(count, scope, &target).expect("within bounds");
            assert_eq!(repetition.count().get(), count);
            assert_eq!(repetition.scope(), scope);
        }
    }
}

#[test]
fn a_count_of_zero_or_above_the_maximum_is_refused() {
    for count in [0, MAX_REPETITIONS + 1, u16::MAX] {
        let error = repeat(count, RepeatScope::Read, &fresh(None)).expect_err("out of bounds");
        assert_eq!(error, RepetitionError::Count);
        assert_eq!(error.setting(), "repeat.count");
    }
}

#[test]
fn an_existing_or_recorded_target_is_observed_once() {
    for target in [existing(), recorded()] {
        for scope in [RepeatScope::Read, RepeatScope::Full] {
            repeat(1, scope, &target).expect("one observation");
            let error = repeat(2, scope, &target).expect_err("shared target repeated");
            assert_eq!(error, RepetitionError::SharedTarget);
            assert_eq!(error.setting(), "target");
        }
    }
}

#[test]
fn a_corpus_recorded_to_a_manifest_is_not_rebuilt_by_full_repeats() {
    let target = fresh(Some(manifest()));
    let error = repeat(2, RepeatScope::Full, &target).expect_err("full repeats rebuild");
    assert_eq!(
        error,
        RepetitionError::ManifestRebuilt {
            setting: "target.record"
        }
    );
    assert_eq!(error.setting(), "target.record");
    repeat(1, RepeatScope::Full, &target).expect("one full observation");
    repeat(3, RepeatScope::Read, &target).expect("read repeats keep the corpus");
}

#[test]
fn a_replayed_manifest_is_not_rebuilt_by_full_repeats() {
    let target = replay();
    let error = repeat(2, RepeatScope::Full, &target).expect_err("full repeats rebuild");
    assert_eq!(
        error,
        RepetitionError::ManifestRebuilt { setting: "target" }
    );
    assert_eq!(error.setting(), "target");
    repeat(1, RepeatScope::Full, &target).expect("one full observation");
    repeat(3, RepeatScope::Read, &target).expect("read repeats keep the corpus");
}

#[test]
fn a_scope_is_read_or_full() {
    assert_eq!("read".parse(), Ok(RepeatScope::Read));
    assert_eq!("full".parse(), Ok(RepeatScope::Full));
    assert_eq!(RepeatScope::default(), RepeatScope::Read);
    assert_eq!(RepeatScope::Full.to_string(), "full");
    for text in ["", "Read", "ingest", "all"] {
        let error = text.parse::<RepeatScope>().expect_err(text);
        assert_eq!(error, RepetitionError::Scope);
        assert_eq!(error.setting(), "repeat.scope");
    }
}

#[test]
fn a_tolerance_is_a_nonnegative_finite_spread() {
    for spread in [0.0, 0.02, 1.0, 100.0] {
        let tolerance = Tolerance::new(spread).expect("valid spread");
        assert!((tolerance.get() - spread).abs() < f64::EPSILON);
    }
    for spread in [-0.01, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let error = Tolerance::new(spread).expect_err("invalid spread");
        assert_eq!(error, RepetitionError::Tolerance);
        assert_eq!(error.setting(), "repeat.tolerance");
    }
}

#[test]
fn a_repetition_keeps_its_tolerance() {
    let tolerance = Tolerance::new(0.03).expect("valid spread");
    let repetition =
        Repetition::new(5, RepeatScope::Read, tolerance, &fresh(None)).expect("five reads");
    assert_eq!(repetition.tolerance(), tolerance);
}
