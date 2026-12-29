use super::*;

#[test]
fn lifecycle_stage_verdicts_keep_their_exact_serialized_outcomes() {
    let write_lsn = 5;
    let mut write = lifecycle_from_response(1, write_lsn, "note", 0, 0, Vec::new(), None);
    let obligation = |stage| brain_db_sdk::wire::types::LifecycleObligation {
        stage,
        item: [0; 16],
        token: write_lsn,
    };
    let verdicts = [
        LifecycleState::Completed {
            obligation: obligation(LifecycleStage::Embedding),
            count: 1,
            extracted: None,
        },
        LifecycleState::Skipped {
            obligation: obligation(LifecycleStage::TemporalEdges),
        },
        LifecycleState::Failed {
            stage: LifecycleStage::Extraction,
            cause: brain_db_sdk::wire::types::LifecycleFailureCause::InvalidData,
        },
    ];
    for (position, state) in (1..).zip(verdicts) {
        record_stage_event(
            &mut write,
            LifecycleEvent {
                cursor: SubscriptionCursor {
                    generation: [0; 16],
                    position,
                },
                memory_id: Some(1),
                write_lsn,
                member: 0,
                attempt: 0,
                state,
            },
        );
    }
    let completion = serde_json::to_value(&write.observed_completions).unwrap();
    let actual: Vec<_> = completion
        .as_array()
        .unwrap()
        .iter()
        .map(|row| (&row["stage_kind"], &row["outcome"]))
        .collect();
    let embedding = serde_json::to_value(StageKind::Embedding).unwrap();
    let temporal = serde_json::to_value(StageKind::TemporalEdge).unwrap();
    let extraction = serde_json::to_value(StageKind::Extractor).unwrap();
    assert_eq!(
        actual,
        [
            (&embedding, &serde_json::json!("ok")),
            (&temporal, &serde_json::json!("empty")),
            (&extraction, &serde_json::json!("failed")),
        ],
    );
}
