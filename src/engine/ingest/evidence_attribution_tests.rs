//! A LongMemEval question's `has_answer` turns resolve, through the memories
//! their turns were acknowledged as, to evidence ranks that place a wrong
//! answer's loss at retrieval or at the answer.

use std::collections::BTreeSet;

use super::turn_memories;
use crate::bench::core::instance::EvalInstance;
use crate::bench::datasets::longmemeval::instance_of;
use crate::bench::datasets::Evidence;
use crate::bench::score::EvidenceRanks;
use crate::client::harness::AcknowledgedTurn;
use crate::client::turn::TurnRecord;
use crate::report::run_report::FailStage;

/// Two haystack sessions whose file order is the reverse of their dates, so
/// ingest order differs from the numbering the `has_answer` marks use. The
/// marked assistant turn is never written and holds no memory.
fn question() -> EvalInstance {
    instance_of(
        r#"{
            "question_id": "lme-evidence", "question_type": "multi-session",
            "question": "How many items do I need to pick up?", "answer": "2",
            "answer_session_ids": ["late", "early"],
            "haystack_session_ids": ["late", "early"],
            "haystack_dates": ["2023/02/15 (Wed) 10:00", "2023/02/14 (Tue) 09:00"],
            "haystack_sessions": [
                [{"role": "user", "content": "I still need to pick up the new boots.", "has_answer": true},
                 {"role": "assistant", "content": "Noted."}],
                [{"role": "user", "content": "Hello there."},
                 {"role": "assistant", "content": "Hi."},
                 {"role": "user", "content": "I need to pick up my blazer from the cleaners.", "has_answer": true},
                 {"role": "assistant", "content": "The blazer, got it.", "has_answer": true}]
            ]
        }"#,
    )
}

/// Acknowledge every written (user) turn in ingest order: the earlier
/// session's turns become memories 10 and 12, the later session's first turn
/// memory 20.
fn evidence_memories(instance: &EvalInstance) -> BTreeSet<u128> {
    let sessions: Vec<&[TurnRecord]> = instance
        .sessions
        .iter()
        .map(|session| session.turns.as_slice())
        .collect();
    assert_eq!(
        sessions[0][2].content,
        "I need to pick up my blazer from the cleaners."
    );
    let ack = |session, turn, memory_id| AcknowledgedTurn {
        session,
        turn,
        memory_id,
    };
    turn_memories(&sessions, &[ack(0, 0, 10), ack(0, 2, 12), ack(1, 0, 20)])
        .holding(instance.evidence.turn_refs())
}

fn stage(evidence: Option<&EvidenceRanks>, recalled: usize) -> Option<FailStage> {
    FailStage::attribute(false, recalled, evidence)
}

#[test]
fn has_answer_turns_resolve_to_the_memories_their_turns_were_written_as() {
    assert_eq!(evidence_memories(&question()), BTreeSet::from([12, 20]));
}

#[test]
fn a_wrong_answer_with_every_has_answer_memory_in_context_was_dropped_by_the_answer() {
    let recalled = [10, 20, 12];
    let ranks = EvidenceRanks::rank(&evidence_memories(&question()), recalled).expect("cited");
    assert_eq!(ranks.ranks(), [2, 3]);
    assert!((ranks.reciprocal_rank() - 0.5).abs() < f64::EPSILON);
    assert_eq!(
        stage(Some(&ranks), recalled.len()),
        Some(FailStage::AnswerDroppedIt)
    );
}

#[test]
fn a_wrong_answer_missing_a_has_answer_memory_was_lost_by_retrieval() {
    let evidence = evidence_memories(&question());
    let partial = EvidenceRanks::rank(&evidence, [10, 20]).expect("cited");
    assert_eq!(partial.ranks(), [2]);
    assert_eq!(
        stage(Some(&partial), 2),
        Some(FailStage::RetrievalMissedGold)
    );
    let absent = EvidenceRanks::rank(&evidence, [10]).expect("cited");
    assert!(absent.reciprocal_rank().abs() < f64::EPSILON);
    assert!(absent.ndcg_at(10).abs() < f64::EPSILON);
    assert_eq!(
        stage(Some(&absent), 1),
        Some(FailStage::RetrievalMissedGold)
    );
}

#[test]
fn a_wrong_answer_to_a_question_without_evidence_is_unattributed() {
    let mut instance = question();
    instance.evidence = Evidence::Unknown;
    let ranks = EvidenceRanks::rank(&evidence_memories(&instance), [10, 20, 12]);
    assert_eq!(ranks, None);
    assert_eq!(stage(ranks.as_ref(), 3), Some(FailStage::Unattributed));
}
