use super::*;
use crate::client::harness::ConversationIdentity;
use brain_db_sdk::wire::types::{EncodeTraceArtifacts, EncodeTraceDedup, SourceContext};

fn user_turn() -> TurnRecord {
    TurnRecord {
        session_id: 0,
        role: "user".into(),
        content: "benchmark turn".into(),
        source_context: Some(SourceContext::default()),
    }
}

#[test]
fn source_context_preserves_identified_repeats_and_absent_creation_time() {
    let identity = HarnessIdentity::Direct([0; 16]);
    let requests = ["record-6", "record-7"].map(|id| {
        let turn = TurnRecord {
            source_context: Some(
                serde_json::from_value(serde_json::json!({
                    "creator": "Nate",
                    "audience": [],
                    "source": { "id": id, "title": "Observations", "part_of": "journal-7" },
                    "attachments": [],
                    "segments": []
                }))
                .unwrap(),
            ),
            ..user_turn()
        };
        let request = encode_request(&turn, &identity, WaitMode::Ack, false);
        assert!(request.allow_duplicates);
        assert_eq!(request.text, turn.content);
        assert_eq!(request.source_context, turn.source_context);
        assert!(request
            .source_context
            .as_ref()
            .unwrap()
            .created_at
            .is_none());
        assert_eq!(turn.source_turn_id(), Some(id));
        request
    });
    assert_eq!(requests[0].text, requests[1].text);
    assert_ne!(requests[0].source_context, requests[1].source_context);

    let turn = user_turn();
    let replay = encode_request(&turn, &identity, WaitMode::Ack, true);
    assert!(replay.allow_duplicates);
    assert_eq!(replay.source_context, turn.source_context);
}

#[test]
fn delegated_ingest_uses_explicit_observation_options() {
    let trace = EncodeTrace {
        stages: Vec::new(),
        artifacts: EncodeTraceArtifacts {
            entities: Vec::new(),
            statements: Vec::new(),
            relations: Vec::new(),
            indexes: Vec::new(),
            dedup: EncodeTraceDedup {
                was_deduplicated: false,
                matched_memory_id: None,
            },
        },
        total_latency_us: 15,
    };

    for (write_trace, stage_subscribe) in
        [(false, false), (false, true), (true, false), (true, true)]
    {
        let identity = HarnessIdentity::Delegated(
            ConversationIdentity::new("eval", "conversation".into()).unwrap(),
            HarnessOptions::new(write_trace, stage_subscribe),
        );
        let options = identity.ingest_options();
        assert_eq!(options.captured_trace(Some(&trace)).is_some(), write_trace);
        let turn = user_turn();
        let encode = encode_request(&turn, &identity, WaitMode::Ack, false);
        assert_eq!(encode.wait, WaitMode::Ack);
        assert!(serde_json::to_value(&encode).unwrap().get("wait").is_none());
        assert_eq!(encode.source_context, turn.source_context);
        assert!(!encode.allow_duplicates);
        let act_as = encode.act_as.unwrap();
        assert_eq!(act_as.namespace, "eval");
        assert_eq!(act_as.space, "conversation");
        assert_eq!(act_as.grant, permissions::ENCODE);
        let request = options.stage_subscription_request(&identity);
        assert_eq!(request.is_some(), stage_subscribe);
        if let Some(request) = request {
            assert_eq!(request.from_cursor, None);
            assert!(!request.include_history);
            assert_eq!(request.filter.spaces, Some(vec![identity.space_id()]));
            let act_as = request.act_as.unwrap();
            assert_eq!(act_as.namespace, "eval");
            assert_eq!(act_as.space, "conversation");
            assert_eq!(act_as.grant, permissions::RECALL);
        }
    }
}

#[test]
fn direct_ingest_traces_writes_and_subscribes_to_its_space() {
    let identity = HarnessIdentity::Direct([0; 16]);
    let options = identity.ingest_options();
    assert!(options.write_trace);
    let request = options.stage_subscription_request(&identity).unwrap();
    assert!(request.act_as.is_none());
    assert_eq!(request.filter.spaces, Some(vec![identity.space_id()]));
    for configured in [WaitMode::Ack, WaitMode::Derived] {
        let encode = encode_request(&user_turn(), &identity, configured, false);
        assert_eq!(encode.wait, configured);
        assert!(encode.act_as.is_none());
    }
}
