use std::num::NonZeroUsize;
use std::sync::Arc;

use super::*;
use crate::bench::core::instance::Session;
use crate::bench::datasets::TurnRef;
use crate::domain::QuestionType;

struct Fixture {
    sessions: Arc<[Session]>,
    standalone_id: &'static str,
    kind: EvidenceKind,
}

/// Questions `a`..`e` and the standalone one, with the evidence reach each
/// cites: `a` the first turn, `b` the fifth, `c` the second (another
/// conversation), `d` nothing, `e` a turn its conversation lacks.
fn reach_of(id: &str) -> Reach {
    match id {
        "a" => Reach::Through(1),
        "b" => Reach::Through(5),
        "c" => Reach::Through(2),
        "d" => Reach::Uncited,
        "e" => Reach::Dangling,
        _ => Reach::Through(3),
    }
}

impl Benchmark for Fixture {
    fn id(&self) -> &'static str {
        "fixture"
    }

    fn display_name(&self) -> &'static str {
        "fixture"
    }

    fn url(&self) -> &'static str {
        ""
    }

    fn evidence(&self) -> EvidenceKind {
        self.kind
    }

    fn load(&self, _: &Path) -> Result<Vec<EvalInstance>, EvalError> {
        panic!("selection must use the visitor")
    }

    fn visit_instances(
        &self,
        _: &Path,
        emit: &mut dyn FnMut(EvalInstance),
    ) -> Result<Vec<DatasetBundle>, EvalError> {
        for (id, conversation, kind) in [
            ("a", Some("c1"), QuestionType::Temporal),
            ("b", Some("c1"), QuestionType::SingleHop),
            ("c", Some("c2"), QuestionType::SingleHop),
            ("d", Some("c1"), QuestionType::SingleHop),
            ("e", Some("c1"), QuestionType::SingleHop),
            (self.standalone_id, None, QuestionType::Temporal),
        ] {
            emit(EvalInstance {
                asked_at: None,
                question_id: id.into(),
                question: String::new(),
                answer: String::new(),
                question_type: kind,
                dataset_category: None,
                conversation_id: conversation.map(str::to_owned),
                sessions: Arc::clone(&self.sessions),
                evidence: Evidence::Turns {
                    refs: vec![TurnRef::new(1, 1)],
                    reach: reach_of(id),
                },
            });
        }
        Ok(Vec::new())
    }
}

fn fixture() -> Fixture {
    Fixture {
        sessions: Arc::from([Session {
            session_id: "history".into(),
            turns: Vec::new(),
        }]),
        standalone_id: "standalone",
        kind: EvidenceKind::Turns,
    }
}

fn first(turns: usize) -> Admission {
    Admission::new(
        TurnCap::First(NonZeroUsize::new(turns).unwrap()),
        Answerability::FromIngested,
    )
}

fn ids(selected: &SelectedInstances) -> Vec<&str> {
    selected
        .instances
        .iter()
        .map(|instance| instance.question_id.as_str())
        .collect()
}

#[test]
fn window_filters_first_preserving_order_complete_history_and_counts() {
    let dataset = fixture();
    let ids = ["e".to_owned(), "d".to_owned(), "b".to_owned()];
    let types = ["single_hop".to_owned()];
    let (selected, _) = SelectedInstances::load(
        &dataset,
        Path::new("."),
        CorpusSelector {
            only_conversation: Some("c1"),
            question_types: Some(&types),
            question_ids: Some(&ids),
            offset: 1,
            max_questions: Some(2),
            ..CorpusSelector::default()
        },
        Admission::EVERY,
    )
    .unwrap();
    assert_eq!(selected.survey.full_count, 6);
    assert_eq!(selected.survey.matched_count, 3);
    assert_eq!(selected.instances[0].question_id, "d");
    assert_eq!(selected.instances[1].question_id, "e");
    assert!(Arc::ptr_eq(
        &selected.instances[0].sessions,
        &dataset.sessions
    ));
    assert!(Arc::ptr_eq(
        &selected.instances[1].sessions,
        &dataset.sessions
    ));
    assert_eq!(selected.concurrency(usize::MAX), 1);
}

#[test]
fn requested_ids_excluded_by_a_filter_are_refused() {
    let ids = ["b".to_owned(), "c".to_owned()];
    let result = SelectedInstances::load(
        &fixture(),
        Path::new("."),
        CorpusSelector {
            only_conversation: Some("c1"),
            question_ids: Some(&ids),
            max_questions: Some(1),
            ..Default::default()
        },
        Admission::EVERY,
    );
    assert!(matches!(result, Err(EvalError::NotAResult(msg)) if msg.contains("\"c\"")));
}

#[test]
fn a_standalone_question_cannot_borrow_another_conversations_history() {
    let dataset = Fixture {
        standalone_id: "c1",
        ..fixture()
    };
    let result = SelectedInstances::load(
        &dataset,
        Path::new("."),
        CorpusSelector::default(),
        Admission::EVERY,
    );
    assert!(matches!(result, Err(EvalError::NotAResult(msg)) if msg.contains("share the key")));
}

/// Under a cap only questions whose evidence lies in the ingested turns are
/// scored; uncited and dangling evidence never fits a cap.
#[test]
fn a_turn_cap_scores_only_the_questions_its_turns_answer() {
    let select = |admission| {
        SelectedInstances::load(
            &fixture(),
            Path::new("."),
            CorpusSelector::default(),
            admission,
        )
        .unwrap()
        .0
    };
    assert_eq!(ids(&select(first(1))), ["a"]);
    assert_eq!(ids(&select(first(3))), ["a", "c", "standalone"]);
    assert_eq!(ids(&select(first(5))), ["a", "b", "c", "standalone"]);
    let whole = select(Admission::new(TurnCap::All, Answerability::FromIngested));
    assert_eq!(ids(&whole), ["a", "b", "c", "d", "e", "standalone"]);
    let capped = select(first(3));
    assert_eq!(capped.survey.matched_count, 3);
    assert_eq!(capped.survey.unanswerable_count, 3);
}

/// The window counts answerable questions, so a limit is a number of
/// questions that can be scored.
#[test]
fn the_window_applies_after_answerability() {
    let (selected, _) = SelectedInstances::load(
        &fixture(),
        Path::new("."),
        CorpusSelector {
            offset: 1,
            max_questions: Some(1),
            ..Default::default()
        },
        first(5),
    )
    .unwrap();
    assert_eq!(ids(&selected), ["b"]);
}

/// The plan learns the smallest cap that answers a question even when the
/// requested cap answers none.
#[test]
fn the_survey_names_the_smallest_cap_that_answers_a_question() {
    let only_b = ["b".to_owned()];
    let selector = CorpusSelector {
        question_ids: Some(&only_b),
        ..Default::default()
    };
    let surveyed = survey(&fixture(), Path::new("."), selector, first(2)).unwrap();
    assert_eq!(surveyed.matched_count, 0);
    assert_eq!(surveyed.unanswerable_count, 1);
    assert_eq!(surveyed.smallest_cap, NonZeroUsize::new(5));
    let refused = SelectedInstances::load(&fixture(), Path::new("."), selector, first(2));
    assert!(matches!(refused, Err(EvalError::NotAResult(msg)) if msg.contains("\"b\"")));
    let empty = SelectedInstances::load(
        &fixture(),
        Path::new("."),
        CorpusSelector {
            only_conversation: Some("c2"),
            ..Default::default()
        },
        first(1),
    );
    assert!(
        matches!(empty, Err(EvalError::NotAResult(msg)) if msg.contains("smallest turn cap that answers one is turns:2"))
    );
}

#[test]
fn answerability_is_refused_on_a_benchmark_without_evidence() {
    let dataset = Fixture {
        kind: EvidenceKind::Unknown,
        ..fixture()
    };
    let refused = survey(
        &dataset,
        Path::new("."),
        CorpusSelector::default(),
        Admission::new(TurnCap::All, Answerability::FromIngested),
    );
    assert!(
        matches!(refused, Err(EvalError::NotAResult(msg)) if msg.contains("records no evidence"))
    );
    assert!(survey(
        &dataset,
        Path::new("."),
        CorpusSelector::default(),
        Admission::EVERY
    )
    .is_ok());
}
