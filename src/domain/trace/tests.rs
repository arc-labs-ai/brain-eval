use super::*;
use crate::domain::{
    Answerability, IngestScope, Limit, ModelChoice, ModelId, Models, Namespace, ProviderSet,
    Provisioning, Repetition, Role, Scorers, Selection, TurnCap, Window,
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

fn models() -> Models {
    let model = ModelId::parse("gpt-6-mini", Role::Judge).expect("model");
    Models::new(model.clone(), model)
}

fn full_scoring() -> ScoringMode {
    let model = ModelId::parse("gpt-6-mini", Role::Judge).expect("model");
    ScoringMode::full(
        Scorers::resolve(
            ModelChoice::Default(model.clone()),
            ModelChoice::Default(model),
            &ProviderSet::default(),
        )
        .expect("defaults"),
    )
}

fn fresh(record: Option<&str>) -> RunTarget {
    RunTarget::fresh(
        Provisioning::Service,
        record.map(|path| path.parse().expect("manifest")),
        IngestScope::new(TurnCap::All),
        &selection(None),
    )
    .expect("fresh target")
}

fn existing(ingest: Option<IngestScope>) -> RunTarget {
    let namespace: Namespace = "eval".parse().expect("namespace");
    RunTarget::existing(
        "eval/conv-42".parse().expect("space ref"),
        "SPACE_KEY".parse().expect("key env"),
        ingest,
        &namespace,
        &selection(Some("conv-42")),
    )
    .expect("existing target")
}

fn read_only_targets() -> [RunTarget; 3] {
    let namespace: Namespace = "eval".parse().expect("namespace");
    [
        existing(None),
        RunTarget::recorded(namespace.clone(), &namespace, &selection(None)).expect("recorded"),
        RunTarget::replay("runs/m.json".parse().expect("manifest"), &selection(None))
            .expect("replay"),
    ]
}

#[test]
fn a_trace_name_is_write_stages_or_full() {
    assert_eq!("write".parse(), Ok(Trace::Write));
    assert_eq!("stages".parse(), Ok(Trace::Stages));
    assert_eq!("full".parse(), Ok(Trace::Full));
    for text in ["", "none", "Write", "stage", "all"] {
        let error = text.parse::<Trace>().expect_err(text);
        assert_eq!(error, TraceError::Name, "{text:?}");
        assert_eq!(error.setting(), "trace");
    }
}

#[test]
fn a_fully_scored_ingest_requires_stage_evidence() {
    let ingesting = [fresh(None), existing(Some(IngestScope::new(TurnCap::All)))];
    for target in ingesting {
        for traces in [vec![], vec![Trace::Write, Trace::Full]] {
            let error = TraceSet::new(traces, &target, &full_scoring()).expect_err(target.id());
            assert_eq!(error, TraceError::StagesRequired, "{}", target.id());
            assert_eq!(error.setting(), "trace");
        }
        let set = TraceSet::new([Trace::Stages], &target, &full_scoring()).expect("stages on");
        assert!(set.contains(Trace::Stages));
    }
}

#[test]
fn a_run_that_ingests_nothing_needs_no_stage_evidence() {
    for target in read_only_targets() {
        let set = TraceSet::new([], &target, &full_scoring())
            .unwrap_or_else(|error| panic!("{}: {error}", target.id()));
        assert_eq!(set.iter().count(), 0);
    }
}

#[test]
fn an_unscored_ingest_needs_no_stage_evidence() {
    let target = fresh(Some("runs/m.json"));
    let retrieval = ScoringMode::RetrievalOnly(models());
    let list = ScoringMode::list_only(models(), &target, &Repetition::once()).expect("list-only");
    for scoring in [retrieval, list] {
        TraceSet::new([], &target, &scoring)
            .unwrap_or_else(|error| panic!("{}: {error}", scoring.id()));
    }
}

#[test]
fn a_trace_set_lists_its_captures_in_a_fixed_order() {
    let set = TraceSet::new(
        [Trace::Full, Trace::Stages, Trace::Write, Trace::Full],
        &fresh(None),
        &full_scoring(),
    )
    .expect("all captures");
    assert_eq!(
        set.iter().collect::<Vec<_>>(),
        [Trace::Write, Trace::Stages, Trace::Full]
    );
    assert_eq!(set.to_string(), "write,stages,full");

    let stages = TraceSet::new([Trace::Stages], &fresh(None), &full_scoring()).expect("stages");
    assert_eq!(stages.to_string(), "stages");
    assert!(!stages.contains(Trace::Write));
    assert!(!stages.contains(Trace::Full));
}
