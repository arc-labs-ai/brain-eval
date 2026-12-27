use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tokio::io::AsyncWriteExt as _;

use super::{ReaderAnswer, ReaderInput, Scoring};
use crate::bench::core::instance::EvalInstance;
use crate::bench::datasets::Evidence;
use crate::bench::synthesize::{ReplayError, TypedAnswer};
use crate::domain::QuestionType;

fn instance(answer: &str) -> EvalInstance {
    EvalInstance {
        question_id: "station-reading".into(),
        question: "Which measurements were published?".into(),
        answer: answer.into(),
        question_type: QuestionType::SingleHop,
        dataset_category: None,
        conversation_id: None,
        sessions: [].into(),
        evidence: Evidence::Unknown,
        asked_at: None,
    }
}

fn domain() -> Value {
    json!({
        "namespace":"00000000000000000000000000000007",
        "space":"00000000-0000-0000-0000-000000000001",
        "generation":"00000000-0000-0000-0000-000000000003",
        "record":["31","6",0],"valid":null,
    })
}

fn page(ordinal: usize, pending: usize, proofs: Vec<Value>, status: Value) -> Value {
    json!({
        "binding":"station-reading", "domain":domain(), "ordinal":ordinal,
        "pending_bundles":pending, "proofs":proofs, "status":status,
    })
}

fn fixture(pages: Vec<Value>) -> Value {
    json!({"schema":"typed-recall", "binding":"station-reading", "domain":domain(),
        "pages":pages, "passages":[]})
}

fn proof(key: usize, hops: usize) -> Value {
    let occurrences: Vec<_> = (0..hops)
        .map(|id| json!({
            "id":id,
            "roles":[{"role":"terminal","value":{"kind":"identity","type":"entity","value":"cafe"}}],
            "witnesses":[{"claim":format!("{:032x}", id + 1),
                "source":"00000000000000000000000000000007",
                "claim_record":["13","2",0],"source_record":["9","1",0],
                "predicate":2,"polarity":"positive","modality":"actual",
                "valid":[null,null],"event_at":"17","said_at":"-23","span":[2,5]}],
        }))
        .collect();
    json!({"key":key,"branch":key,"record":[{"kind":"integer","value":"42"}],
        "occurrences":occurrences})
}

fn complete(kind: &str, atoms: Vec<Value>) -> Value {
    json!({"kind":"complete","value":{"kind":kind,"records":atoms}})
}

async fn replay(bytes: &[u8]) -> Result<TypedAnswer, ReplayError> {
    TypedAnswer::replay(bytes, Instant::now() + Duration::from_secs(5), bytes.len()).await
}

#[tokio::test]
async fn typed_recall_results_control_answer_dispatch() {
    let scorer = Scoring::from_bindings(None, None).unwrap();
    #[cfg(feature = "live-llm")]
    let (provider, configured) = {
        use crate::llm::{ProviderBinding, ValidatedModel};
        let provider = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let binding = ProviderBinding::new(
            ValidatedModel::parse("gpt-6.2-sol").unwrap(),
            &format!("http://{}/v1", provider.local_addr().unwrap()),
            "unspent-test-key",
        )
        .unwrap();
        (
            provider,
            Scoring::from_bindings(None, Some(&binding)).unwrap(),
        )
    };
    let readers = [
        &scorer,
        #[cfg(feature = "live-llm")]
        &configured,
    ];

    let scalar_cases = [
        (
            json!({"kind":"integer","value":i128::MIN.to_string()}),
            i128::MIN.to_string(),
        ),
        (
            json!({"kind":"unsigned","value":u128::MAX.to_string()}),
            u128::MAX.to_string(),
        ),
        (
            json!({"kind":"float","value":"3ff0000000000001"}),
            "1.0000000000000002".into(),
        ),
        (json!({"kind":"bytes","value":"00ffd3"}), "0x00ffd3".into()),
        (json!({"kind":"null","type":"integer"}), "null".into()),
        (
            json!({"kind":"identity","type":"entity","value":"cafe"}),
            "entity:cafe".into(),
        ),
        (
            json!({"kind":"time","axis":"said_at","value":"-23"}),
            "said_at -23".into(),
        ),
        (json!({"kind":"text","value":"Ϟμέτρηση"}), "Ϟμέτρηση".into()),
    ];
    for (atom, expected) in scalar_cases {
        let mut input = fixture(vec![page(
            0,
            0,
            vec![proof(0, 2)],
            complete("single", vec![json!([atom])]),
        )]);
        for optional in [json!([]), json!(["higher-ranked unrelated text"])] {
            input["passages"] = optional;
            for reader in readers {
                let bytes = serde_json::to_vec(&input).unwrap();
                let instance = instance(&expected);
                let answer = reader
                    .synthesize_read(&instance, ReaderInput::Typed(replay(&bytes).await), 0)
                    .await;
                assert_eq!(answer.answer(), Some(expected.as_str()));
                let ReaderAnswer::Typed(Ok(typed)) = &answer else {
                    panic!("typed answer")
                };
                let saved = serde_json::to_value(typed).unwrap();
                assert_eq!(saved["fixture"]["pages"], input["pages"]);
                assert!(reader.judge_read_answer(&instance, &answer).await.is_some());
            }
        }
    }
    let empty = fixture(vec![page(0, 0, vec![], complete("set", vec![]))]);
    let empty = replay(&serde_json::to_vec(&empty).unwrap()).await.unwrap();
    assert_eq!(empty.answer(), Some("[]"));

    let pending = page(0, 1, vec![proof(0, 1)], json!({"kind":"pending"}));
    let last = page(
        1,
        0,
        vec![proof(1, 3)],
        complete("aggregate", vec![json!([{"kind":"unsigned","value":"2"}])]),
    );
    let full = fixture(vec![pending.clone(), last.clone()]);
    let bytes = serde_json::to_vec(&full).unwrap();
    let (mut writer, reader) = tokio::io::duplex(bytes.len());
    let split = bytes.len() / 2;
    writer.write_all(&bytes[..split]).await.unwrap();
    let input = TypedAnswer::replay(reader, Instant::now() + Duration::from_secs(5), bytes.len());
    tokio::pin!(input);
    assert!(futures::poll!(&mut input).is_pending());
    writer.write_all(&bytes[split..]).await.unwrap();
    writer.shutdown().await.unwrap();
    assert_eq!(input.await.unwrap().answer(), Some("2"));

    let mut wrong_pin = last.clone();
    wrong_pin["domain"]["generation"] = json!("00000000-0000-0000-0000-000000000004");
    let mut wrong_key = last.clone();
    wrong_key["proofs"][0]["key"] = json!(0);
    let mut unsupported = last.clone();
    unsupported["status"]["value"]["kind"] = json!("unsupported");
    let mut false_completion = pending.clone();
    false_completion["status"] = last["status"].clone();
    for (pages, check) in [
        (vec![pending.clone()], "missing a mandatory page"),
        (vec![pending.clone(), wrong_pin], "binding or read domain"),
        (vec![pending.clone(), wrong_key], "mandatory key sequence"),
        (
            vec![pending.clone(), unsupported],
            "unsupported typed recall",
        ),
        (vec![false_completion], "disposition and evidence disagree"),
    ] {
        let bytes = serde_json::to_vec(&fixture(pages)).unwrap();
        let answer = scorer
            .synthesize_read(&instance(""), ReaderInput::Typed(replay(&bytes).await), 0)
            .await;
        let ReaderAnswer::Typed(Err(error)) = &answer else {
            panic!("typed replay failure")
        };
        assert!(error.to_string().contains(check), "{error}");
        assert!(scorer
            .judge_read_answer(&instance(""), &answer)
            .await
            .is_none());
    }
    assert!(matches!(
        TypedAnswer::replay(
            bytes.as_slice(),
            Instant::now() + Duration::from_secs(5),
            bytes.len() - 1
        )
        .await,
        Err(ReplayError::ByteGrant)
    ));
    let (_writer, reader) = tokio::io::duplex(1);
    assert!(matches!(
        TypedAnswer::replay(reader, Instant::now(), 1).await,
        Err(ReplayError::Deadline)
    ));

    for (kind, reason, expected) in [
        (
            "supported_abstention",
            "scoped_absence",
            Some("I don't know. scoped_absence"),
        ),
        ("ambiguous", "competing bindings", None),
        ("insufficient", "required branch unopened", None),
        ("expired", "lease expired", None),
        ("failed", "required source unavailable", None),
    ] {
        let input = fixture(vec![page(
            0,
            0,
            vec![],
            json!({"kind":kind,"reason":reason}),
        )]);
        for reader in readers {
            let bytes = serde_json::to_vec(&input).unwrap();
            let answer = reader
                .synthesize_read(&instance(""), ReaderInput::Typed(replay(&bytes).await), 0)
                .await;
            assert_eq!(answer.answer(), expected);
            let ReaderAnswer::Typed(Ok(typed)) = &answer else {
                panic!("typed disposition")
            };
            assert_eq!(
                serde_json::to_value(typed).unwrap()["fixture"]["pages"][0]["status"]["reason"],
                reason
            );
        }
    }

    #[cfg(feature = "live-llm")]
    assert!(futures::poll!(std::pin::pin!(provider.accept())).is_pending());
    replay_observed_fixtures().await;
}

async fn replay_observed_fixtures() {
    let Some(directory) = std::env::var_os("CARGO_READ_PATH_TYPED_FIXTURES") else {
        return;
    };
    let grant: usize = std::env::var("CARGO_READ_PATH_REPLAY_BYTES")
        .unwrap()
        .parse()
        .unwrap();
    let seconds: u64 = std::env::var("CARGO_READ_PATH_REPLAY_SECONDS")
        .unwrap()
        .parse()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(seconds);
    let scorer = Scoring::from_bindings(None, None).unwrap();
    let mut entries = tokio::fs::read_dir(directory).await.unwrap();
    let mut replayed = 0;
    while let Some(entry) = entries.next_entry().await.unwrap() {
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        let file = tokio::fs::File::open(&path).await.unwrap();
        let answer = scorer
            .synthesize_read(
                &instance(""),
                ReaderInput::Typed(TypedAnswer::replay(file, deadline, grant).await),
                0,
            )
            .await;
        let ReaderAnswer::Typed(Ok(_)) = answer else {
            panic!("{}: {answer:?}", path.display())
        };
        replayed += 1;
    }
    assert!(replayed > 0, "expected published typed recall fixtures");
}
