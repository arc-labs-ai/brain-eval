use super::*;

#[test]
fn a_conversation_id_is_kept_as_the_dataset_spells_it() {
    for text in ["conv-42", "locomo_conv-26", "Conv.7:a"] {
        let id: ConversationId = text.parse().expect(text);
        assert_eq!(id.as_str(), text);
        assert_eq!(id.to_string(), text);
    }
}

#[test]
fn a_conversation_id_refuses_empty_text_and_any_whitespace() {
    for text in [
        "",
        " conv-42",
        "conv-42 ",
        "\tconv",
        "conv 42",
        "conv\t42",
        "conv\n42",
        "conv\u{a0}42",
    ] {
        let error = text.parse::<ConversationId>().expect_err(text);
        assert_eq!(error, SelectionError::Conversation);
        assert_eq!(error.setting(), "select.conversation");
    }
}

#[test]
fn question_ids_keep_their_given_order() {
    let ids = IdSet::new(vec!["q3".into(), "q1".into()]).expect("distinct ids");
    assert_eq!(ids.ids(), ["q3", "q1"]);
}

#[test]
fn question_ids_refuse_an_empty_list_an_empty_id_and_a_repeat() {
    for ids in [
        vec![],
        vec![String::new()],
        vec!["q1".into(), String::new()],
        vec!["q1".into(), "q2".into(), "q1".into()],
    ] {
        let error = IdSet::new(ids.clone()).expect_err(&format!("{ids:?}"));
        assert_eq!(error, SelectionError::Ids);
        assert_eq!(error.setting(), "select.ids");
    }
}

#[test]
fn question_types_parse_from_tags_and_drop_repeats_in_order() {
    let types: TypeSet = "temporal, single_hop,temporal".parse().expect("types");
    assert_eq!(
        types.types(),
        [QuestionType::Temporal, QuestionType::SingleHop]
    );
    assert!(types.contains(QuestionType::SingleHop));
    assert!(!types.contains(QuestionType::MultiHop));
}

#[test]
fn every_question_type_tag_selects_that_type() {
    let all = [
        QuestionType::SingleHop,
        QuestionType::MultiHop,
        QuestionType::Temporal,
        QuestionType::KnowledgeUpdate,
        QuestionType::Abstention,
        QuestionType::Preference,
        QuestionType::ContextExecution,
        QuestionType::Adversarial,
        QuestionType::Other,
    ];
    for kind in all {
        let types: TypeSet = kind
            .tag()
            .parse()
            .unwrap_or_else(|error| panic!("{}: {error}", kind.tag()));
        assert_eq!(types.types(), [kind]);
    }
}

#[test]
fn question_types_refuse_an_empty_set_and_unknown_tags() {
    let empty = TypeSet::new(Vec::new()).expect_err("empty set");
    assert_eq!(empty, SelectionError::Types);
    assert_eq!(empty.setting(), "select.types");
    for text in ["", "temporal,", "SingleHop", "single-hop", "unknown"] {
        let error = text.parse::<TypeSet>().expect_err(text);
        assert_eq!(error, SelectionError::Types, "{text:?}");
        assert_eq!(error.setting(), "select.types");
    }
}

#[test]
fn a_limit_is_all_or_a_positive_count() {
    assert_eq!("all".parse(), Ok(Limit::All));
    let five = "5".parse::<Limit>().expect("five");
    assert_eq!(five, Limit::N(NonZeroUsize::new(5).expect("nonzero")));
    assert_eq!(five.to_string(), "5");
    assert_eq!(Limit::All.to_string(), "all");
}

#[test]
fn a_limit_refuses_zero_negative_non_canonical_and_other_text() {
    for text in ["0", "-1", "", "ALL", "five", "1.5", "+5", "05", " 5"] {
        let error = text.parse::<Limit>().expect_err(text);
        assert_eq!(error, SelectionError::Limit, "{text:?}");
        assert_eq!(error.setting(), "select.limit");
    }
}

#[test]
fn a_window_skips_the_offset_then_takes_the_limit() {
    let window = Window::new(10, Limit::N(NonZeroUsize::new(3).expect("nonzero")));
    assert_eq!(window.offset(), 10);
    assert_eq!(
        window.limit(),
        Limit::N(NonZeroUsize::new(3).expect("nonzero"))
    );
}

#[test]
fn a_selection_keeps_each_filter_and_scores_any_question_by_default() {
    let conversation: ConversationId = "conv-42".parse().expect("conversation id");
    let ids = IdSet::new(vec!["q1".into()]).expect("ids");
    let types: TypeSet = "temporal".parse().expect("types");
    let window = Window::new(0, Limit::All);
    let selection = Selection::new(
        Some(conversation.clone()),
        Some(ids.clone()),
        Some(types.clone()),
        window,
        Answerability::default(),
    );
    assert_eq!(selection.conversation(), Some(&conversation));
    assert_eq!(selection.ids(), Some(&ids));
    assert_eq!(selection.types(), Some(&types));
    assert_eq!(selection.window(), window);
    assert_eq!(selection.answerable(), Answerability::Any);
}
