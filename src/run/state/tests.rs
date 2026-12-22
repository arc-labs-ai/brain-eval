use super::*;
use crate::bench::core::outcome::Verdict;

#[test]
fn read_events_require_successful_space_settlement() {
    let mut state = RunState::default();
    let space = SpaceKey::new(std::num::NonZeroUsize::MIN, "conversation".into());
    state
        .apply(&JournalRecord::new(
            1,
            1,
            Event::SpaceSelected {
                space: space.clone(),
                questions: 1,
                writes: 0,
            },
        ))
        .unwrap();
    let read = Event::UnitStarted {
        space: space.clone(),
        unit: Unit::Read(0),
    };
    let recalled = Event::RecallDone {
        space: space.clone(),
        question: 0,
        latency_ms: 1,
    };
    assert!(state
        .apply(&JournalRecord::new(2, 2, read.clone()))
        .is_err());
    assert!(state
        .apply(&JournalRecord::new(2, 2, recalled.clone()))
        .is_err());
    state
        .apply(&JournalRecord::new(
            2,
            2,
            Event::SpaceSettled {
                space: space.clone(),
            },
        ))
        .unwrap();
    state.apply(&JournalRecord::new(3, 3, read)).unwrap();
    state.apply(&JournalRecord::new(4, 4, recalled)).unwrap();
    assert_eq!(state.unit(&space, Unit::Read(0)), Some(UnitState::Done));
}

#[test]
fn judging_waits_for_the_question_answer() {
    let mut state = RunState::default();
    let space = SpaceKey::new(std::num::NonZeroUsize::MIN, "conversation".into());
    let setup = [
        Event::SpaceSelected {
            space: space.clone(),
            questions: 1,
            writes: 0,
        },
        Event::SpaceSettled {
            space: space.clone(),
        },
    ];
    for (index, event) in setup.into_iter().enumerate() {
        let at = index as u64 + 1;
        state.apply(&JournalRecord::new(at, at, event)).unwrap();
    }
    let judge = Event::UnitStarted {
        space: space.clone(),
        unit: Unit::Judge(0),
    };
    assert!(state
        .apply(&JournalRecord::new(3, 3, judge.clone()))
        .is_err());
    state
        .apply(&JournalRecord::new(
            3,
            3,
            Event::UnitDone {
                space: space.clone(),
                unit: Unit::Answer(0),
            },
        ))
        .unwrap();
    state.apply(&JournalRecord::new(4, 4, judge)).unwrap();
    assert_eq!(state.unit(&space, Unit::Judge(0)), Some(UnitState::Running));
}

#[test]
fn resume_clears_a_failed_read_before_a_question_outcome_has_arrived() {
    let mut state = RunState::default();
    let space = SpaceKey::new(std::num::NonZeroUsize::MIN, "conversation".into());
    let events = [
        Event::SpaceSelected {
            space: space.clone(),
            questions: 1,
            writes: 0,
        },
        Event::SpaceSettled {
            space: space.clone(),
        },
        Event::UnitFailed {
            space: space.clone(),
            unit: Unit::Read(0),
            cause: Failure::Recall,
        },
        Event::RunResumed,
        Event::UnitStarted {
            space: space.clone(),
            unit: Unit::Read(0),
        },
        Event::RecallDone {
            space: space.clone(),
            question: 0,
            latency_ms: 1,
        },
    ];
    for (index, event) in events.into_iter().enumerate() {
        state
            .apply(&JournalRecord::new(
                index as u64 + 1,
                index as u64 + 1,
                event,
            ))
            .unwrap();
    }
    assert_eq!(state.unit(&space, Unit::Read(0)), Some(UnitState::Done));
}

#[test]
fn a_write_the_space_status_settled_frees_its_slot_and_counts_as_settled_unobserved() {
    let mut state = RunState::default();
    let space = SpaceKey::new(1.try_into().unwrap(), "conversation".into());
    let key = || space.clone();
    let write = |session| Unit::Write { session, turn: 0 };
    for (i, event) in [
        Event::SpaceSelected {
            space: key(),
            questions: 0,
            writes: 2,
        },
        Event::WriteWindowOpened {
            space: key(),
            capacity: 1,
        },
        Event::WriteAcked {
            space: key(),
            session: 0,
            turn: 0,
            lsn: 10,
        },
        Event::WriteSettledUnobserved {
            space: key(),
            session: 0,
            turn: 0,
            memory_id: "0000000000000000000000000000000a".into(),
        },
        Event::WriteAcked {
            space: key(),
            session: 1,
            turn: 0,
            lsn: 11,
        },
    ]
    .into_iter()
    .enumerate()
    {
        state
            .apply(&JournalRecord::new(i as u64 + 1, 100, event))
            .unwrap();
    }
    assert_eq!(state.unit(&space, write(0)), Some(UnitState::Done));
    let snapshot = state.snapshot(100);
    assert!(snapshot.render().contains("window 1/1  unobserved 1"));
    assert_eq!(snapshot.spaces[0].settled, 1);
    assert!(state
        .apply(&JournalRecord::new(
            6,
            100,
            Event::MemorySettled {
                space: key(),
                session: 0,
                turn: 0,
                lag_ms: 5,
            },
        ))
        .is_err());
    assert!(state
        .apply(&JournalRecord::new(
            6,
            100,
            Event::SpaceSettled { space: key() }
        ))
        .is_err());
    state
        .apply(&JournalRecord::new(
            6,
            100,
            Event::MemorySettled {
                space: key(),
                session: 1,
                turn: 0,
                lag_ms: 700,
            },
        ))
        .unwrap();
    let snapshot = state.snapshot(100);
    assert_eq!(snapshot.spaces[0].settled, 2);
    assert_eq!(snapshot.mean_settle_lag_ms, Some(700.0));
    state
        .apply(&JournalRecord::new(7, 100, Event::SpaceSettled { space }))
        .unwrap();
}

#[test]
fn rolling_rates_expire_old_buckets_and_average_over_elapsed_seconds() {
    let mut state = RunState::default();
    let mut push = |seq, ms, event| state.apply(&JournalRecord::new(seq, ms, event)).unwrap();
    let space = SpaceKey::new(1.try_into().unwrap(), "conv-42".into());
    push(
        1,
        1_000,
        Event::SpaceSelected {
            space: space.clone(),
            questions: 3,
            writes: 2,
        },
    );
    push(
        2,
        1_100,
        Event::WriteAcked {
            space: space.clone(),
            session: 0,
            turn: 0,
            lsn: 0,
        },
    );
    push(
        3,
        3_000,
        Event::WriteAcked {
            space: space.clone(),
            session: 0,
            turn: 1,
            lsn: 0,
        },
    );
    push(
        4,
        3_000,
        Event::SpaceSettled {
            space: space.clone(),
        },
    );
    push(
        5,
        3_000,
        Event::RecallDone {
            space: space.clone(),
            question: 0,
            latency_ms: 5,
        },
    );
    push(
        6,
        3_000,
        Event::QuestionJudged {
            space,
            question: 0,
            category: "single_hop".into(),
            verdict: Verdict::Correct,
        },
    );
    let snapshot = state.snapshot(3_000);
    assert_eq!(
        snapshot.rates_60s,
        Rates {
            writes_per_sec: 1.0,
            reads_per_sec: 0.5,
            judged_per_sec: 0.5
        }
    );
    assert_eq!(snapshot.eta_seconds, Some(4));
    let snapshot = state.snapshot(61_000);
    assert_eq!(snapshot.rates_60s.writes_per_sec, 1.0 / 60.0);
    assert_eq!(
        state.snapshot(63_000).rates_60s,
        Rates {
            writes_per_sec: 0.0,
            reads_per_sec: 0.0,
            judged_per_sec: 0.0
        }
    );
}

#[test]
fn confidence_bounds_handle_ungraded_binary_and_partial_scores() {
    assert!(Grades::default().accuracy().is_none());
    let binary = Grades {
        correct: 8,
        partial: 0,
        incorrect: 2,
    }
    .accuracy()
    .unwrap();
    assert!((binary.point - 0.8).abs() < 1e-12);
    assert!((binary.lower - 0.490_162_472_3).abs() < 1e-8);
    assert!((binary.upper - 0.943_317_848_5).abs() < 1e-8);
    let extremes = Grades {
        correct: 10,
        partial: 0,
        incorrect: 0,
    }
    .accuracy()
    .unwrap();
    assert!(extremes.lower < 0.73);
    assert!((extremes.upper - 1.0).abs() < 1e-12);
    let partial = Grades {
        correct: 30,
        partial: 40,
        incorrect: 30,
    }
    .accuracy()
    .unwrap();
    assert!((partial.point - 0.5).abs() < 1e-12);
    assert!((partial.lower - 0.364_189_848).abs() < 1e-7);
    assert!((partial.upper - 0.635_810_152).abs() < 1e-7);
}
