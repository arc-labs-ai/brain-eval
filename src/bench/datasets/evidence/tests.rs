use super::*;

fn refs(text: &[&str]) -> Vec<TurnRef> {
    parse_turn_refs(&text.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>())
}

#[test]
fn plain_and_listed_references_parse_in_order() {
    assert_eq!(refs(&["D1:3"]), [TurnRef::new(1, 3)]);
    assert_eq!(
        refs(&["D1:9", "D1:11"]),
        [TurnRef::new(1, 9), TurnRef::new(1, 11)]
    );
}

#[test]
fn joined_elements_are_one_reference_per_piece() {
    assert_eq!(
        refs(&["D8:6; D9:17"]),
        [TurnRef::new(8, 6), TurnRef::new(9, 17)]
    );
    assert_eq!(
        refs(&["D9:1 D4:4 D4:6"]),
        [TurnRef::new(9, 1), TurnRef::new(4, 4), TurnRef::new(4, 6)]
    );
}

#[test]
fn stray_colon_and_zero_padding_name_the_same_turn() {
    assert_eq!(refs(&["D:11:26"]), [TurnRef::new(11, 26)]);
    let padded = refs(&["D30:05"])[0];
    assert_eq!(padded, TurnRef::new(30, 5));
    assert_eq!(padded.to_string(), "D30:5");
}

#[test]
fn an_element_naming_no_turn_contributes_nothing_and_repeats_collapse() {
    assert!(refs(&["D", ""]).is_empty());
    assert_eq!(refs(&["D1:3", "D1:3"]), [TurnRef::new(1, 3)]);
    assert_eq!(TurnRef::parse("D2:4"), Some(TurnRef::new(2, 4)));
    assert_eq!(TurnRef::parse("D2:4 D2:5"), None);
    assert_eq!(TurnRef::parse("session_3:1"), None);
}

fn turn(role: &str, content: &str) -> TurnRecord {
    TurnRecord {
        session_id: 1,
        role: role.to_owned(),
        content: content.to_owned(),
        source_context: None,
    }
}

/// Session 1: an eligible turn, a blank one and an assistant turn; session 2:
/// two eligible turns.
fn conversation() -> TurnReach {
    let mut reach = TurnReach::new();
    reach.push("s1", TurnRef::new(1, 1), &turn("user", "a"));
    reach.push("s1", TurnRef::new(1, 2), &turn("user", " "));
    reach.push("s1", TurnRef::new(1, 3), &turn("assistant", "b"));
    reach.push("s2", TurnRef::new(2, 1), &turn("user", "c"));
    reach.push("s2", TurnRef::new(2, 2), &turn("user", "d"));
    reach
}

/// The reach counts only the turns a cap ingests, so a cited turn the
/// harness never encodes needs no more turns than the eligible ones before it.
#[test]
fn reach_counts_encode_eligible_turns_through_the_furthest_citation() {
    let reach = conversation();
    assert_eq!(reach.of_turns(&[TurnRef::new(1, 1)]), Reach::Through(1));
    assert_eq!(reach.of_turns(&[TurnRef::new(1, 3)]), Reach::Through(1));
    assert_eq!(
        reach.of_turns(&[TurnRef::new(2, 2), TurnRef::new(1, 1)]),
        Reach::Through(3)
    );
}

#[test]
fn a_session_reaches_through_its_last_turn() {
    let reach = conversation();
    assert_eq!(reach.of_sessions(&["s1".to_owned()]), Reach::Through(1));
    assert_eq!(
        reach.of_sessions(&["s1".to_owned(), "s2".to_owned()]),
        Reach::Through(3)
    );
}

/// A question that cites nothing, or cites something the conversation lacks,
/// has no prefix of the conversation that provably holds its answer.
#[test]
fn uncited_and_dangling_evidence_have_no_reach() {
    let reach = conversation();
    assert_eq!(reach.of_turns(&[]), Reach::Uncited);
    assert_eq!(reach.of_sessions(&[]), Reach::Uncited);
    assert_eq!(
        reach.of_turns(&[TurnRef::new(1, 1), TurnRef::new(9, 9)]),
        Reach::Dangling
    );
    assert_eq!(reach.of_sessions(&["s9".to_owned()]), Reach::Dangling);
}
