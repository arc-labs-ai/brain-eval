use std::num::NonZeroUsize;

use super::*;
use crate::domain::{ConversationId, Limit, Window};

fn selection(conversation: Option<&str>, answerable: Answerability) -> Selection {
    Selection::new(
        conversation.map(|id| id.parse::<ConversationId>().expect("conversation id")),
        None,
        None,
        Window::new(0, Limit::All),
        answerable,
    )
}

fn namespace(name: &str) -> Namespace {
    name.parse().expect("namespace")
}

fn space(text: &str) -> SpaceRef {
    text.parse().expect("space ref")
}

fn key() -> KeyEnv {
    "SPACE_KEY".parse().expect("key env")
}

fn first(turns: usize) -> IngestScope {
    IngestScope::new(TurnCap::First(NonZeroUsize::new(turns).expect("nonzero")))
}

const ALL: IngestScope = IngestScope::new(TurnCap::All);

#[test]
fn a_space_ref_splits_namespace_and_space() {
    let parsed = space("eval/conv-42");
    assert_eq!(parsed.namespace().as_str(), "eval");
    assert_eq!(parsed.space().as_str(), "conv-42");
    assert_eq!(parsed.to_string(), "eval/conv-42");
}

#[test]
fn a_space_ref_refuses_a_missing_separator_and_reports_the_target() {
    let error = "conv-42".parse::<SpaceRef>().expect_err("no namespace");
    assert_eq!(error, TargetError::SpaceRef);
    assert_eq!(error.setting(), "target");
}

#[test]
fn a_space_ref_refuses_an_invalid_namespace_or_space_and_reports_the_target() {
    for (text, name) in [
        ("Eval/conv", NameError::Namespace),
        ("/conv", NameError::Namespace),
        ("eval/", NameError::Space),
        ("eval/a/b", NameError::Space),
        ("eval/a b", NameError::Space),
    ] {
        let error = text.parse::<SpaceRef>().expect_err(text);
        assert_eq!(error, TargetError::Name(name), "{text}");
        assert_eq!(error.setting(), "target");
    }
}

#[test]
fn a_turn_cap_is_all_or_a_positive_count_of_turns() {
    assert_eq!("all".parse(), Ok(TurnCap::All));
    let five = "turns:5".parse::<TurnCap>().expect("turns:5");
    assert_eq!(five, TurnCap::First(NonZeroUsize::new(5).expect("nonzero")));
    assert_eq!(five.to_string(), "turns:5");
    assert_eq!(TurnCap::All.to_string(), "all");
    assert_eq!(TurnCap::default(), TurnCap::All);
    for count in [1, 10, 120] {
        let text = format!("turns:{count}");
        let cap = text.parse::<TurnCap>().expect(&text);
        assert_eq!(cap.to_string(), text, "a canonical cap round-trips");
    }
}

#[test]
fn a_turn_cap_refuses_zero_turns_and_other_spellings_as_an_ingest_setting() {
    for text in [
        "turns:0", "turns:", "turns:-1", "turns:x", "turns", "5", "ALL", "none", "",
    ] {
        let error = text.parse::<TurnCap>().expect_err(text);
        assert_eq!(error, TargetError::TurnCap, "{text}");
        assert_eq!(error.setting(), "ingest");
    }
}

#[test]
fn a_turn_cap_refuses_a_count_not_written_in_canonical_decimal() {
    for text in [
        "turns:+5",
        "turns:05",
        "turns:007",
        "turns: 5",
        "turns:5 ",
        "turns:٥",
        "turns:5_0",
    ] {
        let error = text.parse::<TurnCap>().expect_err(text);
        assert_eq!(error, TargetError::TurnCap, "{text}");
        assert_eq!(error.setting(), "ingest");
    }
}

#[test]
fn a_fresh_corpus_ingests_every_turn_for_any_selection() {
    for answerable in [Answerability::Any, Answerability::FromIngested] {
        let target = RunTarget::fresh(
            Provisioning::Service,
            None,
            ALL,
            &selection(None, answerable),
        )
        .expect("fresh corpus");
        assert_eq!(target.id(), "fresh");
        assert_eq!(target.ingest(), Some(ALL));
    }
}

#[test]
fn a_fresh_turn_cap_requires_scoring_only_answerable_questions() {
    let error = RunTarget::fresh(
        Provisioning::Service,
        None,
        first(20),
        &selection(None, Answerability::Any),
    )
    .expect_err("a cap would score unanswerable questions");
    assert_eq!(error, TargetError::TurnCapScoresAll);
    assert_eq!(error.setting(), "ingest");

    let target = RunTarget::fresh(
        Provisioning::Service,
        None,
        first(20),
        &selection(None, Answerability::FromIngested),
    )
    .expect("capped and answerable");
    assert_eq!(target.ingest(), Some(first(20)));
}

#[test]
fn a_fresh_corpus_keeps_its_provisioning_and_record() {
    let provisioning = Provisioning::Dashboard {
        namespace_key: "NAMESPACE_KEY".parse().expect("key env"),
    };
    let record: ManifestPath = "runs/m.json".parse().expect("manifest");
    let target = RunTarget::fresh(
        provisioning.clone(),
        Some(record.clone()),
        ALL,
        &selection(None, Answerability::Any),
    )
    .expect("fresh corpus");
    let RunTarget::Fresh(fresh) = target else {
        panic!("fresh target");
    };
    assert_eq!(fresh.provisioning(), &provisioning);
    assert_eq!(fresh.record(), Some(&record));
    assert_eq!(fresh.ingest(), ALL);
}

#[test]
fn an_existing_space_in_the_run_namespace_is_scored_for_one_conversation() {
    let target = RunTarget::existing(
        space("eval/conv-42"),
        key(),
        None,
        &namespace("eval"),
        &selection(Some("conv-42"), Answerability::Any),
    )
    .expect("existing space");
    assert_eq!(target.id(), "existing");
    assert_eq!(target.ingest(), None);
    let RunTarget::Existing(existing) = target else {
        panic!("existing target");
    };
    assert_eq!(existing.space(), &space("eval/conv-42"));
    assert_eq!(existing.key(), &key());
}

#[test]
fn an_existing_space_may_ingest_before_scoring() {
    let target = RunTarget::existing(
        space("eval/conv-42"),
        key(),
        Some(first(3)),
        &namespace("eval"),
        &selection(Some("conv-42"), Answerability::FromIngested),
    )
    .expect("capped ingest into an existing space");
    assert_eq!(target.ingest(), Some(first(3)));
}

#[test]
fn an_existing_space_in_another_namespace_is_refused() {
    let error = RunTarget::existing(
        space("other/conv-42"),
        key(),
        None,
        &namespace("eval"),
        &selection(Some("conv-42"), Answerability::Any),
    )
    .expect_err("another namespace");
    assert_eq!(error, TargetError::OtherNamespace);
    assert_eq!(error.setting(), "target");
}

#[test]
fn an_existing_space_requires_a_selected_conversation() {
    let error = RunTarget::existing(
        space("eval/conv-42"),
        key(),
        Some(ALL),
        &namespace("eval"),
        &selection(None, Answerability::Any),
    )
    .expect_err("no conversation");
    assert_eq!(error, TargetError::ExistingWithoutConversation);
    assert_eq!(error.setting(), "target");
}

#[test]
fn an_existing_turn_cap_requires_scoring_only_answerable_questions() {
    let error = RunTarget::existing(
        space("eval/conv-42"),
        key(),
        Some(first(5)),
        &namespace("eval"),
        &selection(Some("conv-42"), Answerability::Any),
    )
    .expect_err("a cap would score unanswerable questions");
    assert_eq!(error, TargetError::TurnCapScoresAll);
    assert_eq!(error.setting(), "ingest");
}

#[test]
fn an_existing_space_scored_as_it_is_refuses_answerable_only_scoring() {
    let error = RunTarget::existing(
        space("eval/conv-42"),
        key(),
        None,
        &namespace("eval"),
        &selection(Some("conv-42"), Answerability::FromIngested),
    )
    .expect_err("nothing is ingested");
    assert_eq!(error, TargetError::AnswerableWithoutIngest);
    assert_eq!(error.setting(), "select.answerable");
}

#[test]
fn recorded_spaces_are_read_in_the_run_namespace_only() {
    let target = RunTarget::recorded(
        namespace("eval"),
        &namespace("eval"),
        &selection(None, Answerability::Any),
    )
    .expect("recorded corpus");
    assert_eq!(target.id(), "recorded");
    assert_eq!(target.ingest(), None);

    let error = RunTarget::recorded(
        namespace("other"),
        &namespace("eval"),
        &selection(None, Answerability::Any),
    )
    .expect_err("another namespace");
    assert_eq!(error, TargetError::OtherNamespace);
    assert_eq!(error.setting(), "target");
}

#[test]
fn recorded_spaces_refuse_answerable_only_scoring() {
    let error = RunTarget::recorded(
        namespace("eval"),
        &namespace("eval"),
        &selection(None, Answerability::FromIngested),
    )
    .expect_err("nothing is ingested");
    assert_eq!(error, TargetError::AnswerableWithoutIngest);
    assert_eq!(error.setting(), "select.answerable");
}

#[test]
fn a_replayed_manifest_is_read_and_refuses_answerable_only_scoring() {
    let manifest: ManifestPath = "runs/m.json".parse().expect("manifest");
    let target =
        RunTarget::replay(manifest.clone(), &selection(None, Answerability::Any)).expect("replay");
    assert_eq!(target.id(), "replay");
    assert_eq!(target.ingest(), None);

    let error = RunTarget::replay(manifest, &selection(None, Answerability::FromIngested))
        .expect_err("nothing is ingested");
    assert_eq!(error, TargetError::AnswerableWithoutIngest);
    assert_eq!(error.setting(), "select.answerable");
}

fn fresh_deletes(record: Option<&str>, keep: bool) -> bool {
    let target = RunTarget::fresh(
        Provisioning::Service,
        record.map(|path| path.parse::<ManifestPath>().expect("manifest")),
        ALL,
        &selection(None, Answerability::Any),
    )
    .expect("fresh corpus")
    .keeping_spaces(keep)
    .expect("a fresh target keeps its spaces");
    let RunTarget::Fresh(fresh) = target else {
        panic!("fresh target");
    };
    fresh.deletes_spaces()
}

/// A fresh corpus is scratch and is deleted when the run ends, unless it is
/// recorded for later runs or the operator keeps it.
#[test]
fn a_fresh_corpus_is_deleted_unless_recorded_or_kept() {
    assert!(fresh_deletes(None, false));
    assert!(!fresh_deletes(None, true));
    assert!(!fresh_deletes(Some("runs/m.json"), false));
}

/// Only a fresh target creates spaces, so only it can keep them.
#[test]
fn keeping_spaces_refuses_a_target_that_creates_none() {
    let existing = || {
        RunTarget::existing(
            space("eval/conv-42"),
            key(),
            None,
            &namespace("eval"),
            &selection(Some("conv-42"), Answerability::Any),
        )
        .expect("existing space")
    };
    assert!(existing().keeping_spaces(false).is_ok());
    let error = existing()
        .keeping_spaces(true)
        .expect_err("nothing to keep");
    assert_eq!(error, TargetError::KeepWithoutFresh);
    assert_eq!(error.setting(), "target.keep_space");
}
