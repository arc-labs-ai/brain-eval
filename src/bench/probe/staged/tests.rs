//! Judge preflight, extractor health scrapes, grouping and the read rollup.

use super::extraction::extraction_health;
use super::read::ReadRecord;
use super::rollup::ReadRollup;
use super::run::group_by_conversation;
#[cfg(feature = "live-llm")]
use super::{Environment, PreparedStagedProbe, ProbeError};
use crate::bench::core::instance::EvalInstance;
use crate::bench::core::outcome::Verdict;
use crate::domain::QuestionType;

#[cfg(feature = "live-llm")]
#[test]
fn staged_probe_refuses_invalid_judge_configuration() {
    use crate::llm::{LlmClientConfigError, ModelPolicyError};

    let env = Environment::from_pairs(&[("BRAIN_EVAL_JUDGE_MODEL", "gpt-4o-mini")]);
    assert!(matches!(
        PreparedStagedProbe::from_environment(&env),
        Err(ProbeError::JudgeConfiguration(LlmClientConfigError::Model(
            ModelPolicyError::InvalidModel
        )))
    ));
}

#[tokio::test]
async fn extraction_observation_availability_uses_real_scrapes() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    for (body, marker, measured) in [
        ("", "unobserved", false),
        ("process_memory_resident_bytes 42\n", "unobserved", false),
        ("brain_extractor_apply_dropped_total 2\n", "partial", false),
        (
            r#"brain_extractor_tier_runs_total{tier="pattern",status="ran"} 0
brain_extractor_tier_runs_total{tier="classifier",status="ran"} 0
brain_extractor_tier_runs_total{tier="llm",status="ran"} 0
brain_extractor_tier_runs_total{tier="llm",status="failed"} 0
brain_extractor_apply_dropped_total 0
brain_extractor_drops_total 0
brain_extractor_schema_filtered_total 0
brain_extractor_items_written_total{item_kind="entity"} 0
brain_extractor_items_written_total{item_kind="statement"} 0
brain_extractor_items_written_total{item_kind="relation"} 0
"#,
            "failed=0 | dropped=0",
            true,
        ),
    ] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind fixture");
        let address = listener.local_addr().expect("fixture address");
        let serve = async move {
            let (mut stream, _) = listener.accept().await.expect("accept scrape");
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n") {
                let byte = stream.read_u8().await.expect("read scrape request");
                request.push(byte);
                assert!(request.len() <= 1024, "bounded metrics request");
            }
            assert!(request.starts_with(b"GET /metrics HTTP/1.1"));
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream
                .write_all(response.as_bytes())
                .await
                .expect("write scrape");
            stream.shutdown().await.expect("close scrape");
        };
        let (_, tag) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            tokio::join!(serve, extraction_health(address))
        })
        .await
        .expect("bounded fixture roundtrip");
        assert!(tag.contains(marker), "{tag}");
        if !measured {
            assert!(!tag.contains("failed=0"), "{tag}");
            assert!(!tag.contains("dropped=0"), "{tag}");
        }
    }
}

#[tokio::test]
async fn extraction_observation_availability_rejects_invalid_multiseries() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let controls = r#"brain_extractor_tier_runs_total{tier="pattern",status="ran"} 0
brain_extractor_tier_runs_total{tier="classifier",status="ran"} 0
brain_extractor_tier_runs_total{tier="llm",status="ran"} 0
brain_extractor_tier_runs_total{tier="llm",status="failed"} 0
brain_extractor_apply_dropped_total 0
brain_extractor_drops_total 0
brain_extractor_schema_filtered_total 0
brain_extractor_items_written_total{item_kind="entity"} 0
brain_extractor_items_written_total{item_kind="statement"} 0
brain_extractor_items_written_total{item_kind="relation"} 0
"#;
    for selector in [
        "brain_extractor_drops_total",
        "brain_extractor_tier_runs_total{tier=\"llm\",status=\"failed\"}",
        "brain_extractor_items_written_total{item_kind=\"entity\"}",
        "brain_extractor_apply_dropped_total{reason=\"<invalid>&\"}",
    ] {
        for (first, second) in [("-1", "1"), ("0.5", "0.5")] {
            let body = format!("{controls}{selector} {first}\n{selector} {second}\n");
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind fixture");
            let address = listener.local_addr().expect("fixture address");
            let serve = async move {
                let (mut stream, _) = listener.accept().await.expect("accept scrape");
                let mut request = Vec::new();
                while !request.ends_with(b"\r\n\r\n") {
                    request.push(stream.read_u8().await.expect("read request"));
                    assert!(request.len() <= 1024);
                }
                assert!(request.starts_with(b"GET /metrics HTTP/1.1"));
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream
                    .write_all(response.as_bytes())
                    .await
                    .expect("write scrape");
                stream.shutdown().await.expect("close scrape");
            };
            let (_, tag) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
                tokio::join!(serve, extraction_health(address))
            })
            .await
            .expect("bounded fixture roundtrip");
            assert!(
                tag.contains("extraction metrics partial"),
                "{selector} {first}/{second}: {tag}"
            );
        }
    }
}

fn instance(question_id: &str, conversation_id: Option<&str>) -> EvalInstance {
    EvalInstance {
        asked_at: None,
        evidence: crate::bench::datasets::Evidence::Unknown,
        question_id: question_id.to_owned(),
        question: "question".to_owned(),
        answer: "gold".to_owned(),
        question_type: QuestionType::SingleHop,
        dataset_category: None,
        conversation_id: conversation_id.map(str::to_owned),
        sessions: Vec::new().into(),
    }
}

#[test]
fn grouping_keeps_shared_conversations_and_question_order() {
    let groups = group_by_conversation(vec![
        instance("q2", Some("conversation")),
        instance("standalone", None),
        instance("q1", Some("conversation")),
    ]);
    assert_eq!(groups.len(), 2);
    assert_eq!(
        groups["conversation"]
            .iter()
            .map(|q| q.question_id.as_str())
            .collect::<Vec<_>>(),
        ["q2", "q1"]
    );
    assert_eq!(groups["standalone"][0].question_id, "standalone");
}

#[test]
fn rollup_keeps_verdict_scores_and_failure_stage_counts() {
    let mut rollup = ReadRollup::default();
    assert_eq!(rollup.score(), 0.0);
    for (verdict, fail_stage) in [
        (Verdict::Correct, None),
        (Verdict::Partial, None),
        (Verdict::Incorrect, Some("retrieval")),
        (Verdict::Incorrect, Some("abstention")),
        (Verdict::Incorrect, Some("answer dropped")),
        (Verdict::Incorrect, Some("wrong")),
    ] {
        rollup.record(&ReadRecord {
            r8_answered: true,
            verdict,
            fail_stage,
        });
    }
    assert_eq!(rollup.total, 6);
    assert_eq!(rollup.correct, 1);
    assert_eq!(rollup.partial, 1);
    assert_eq!(rollup.score(), 0.25);
    assert_eq!(
        (
            rollup.fail_retrieval,
            rollup.fail_abstention,
            rollup.fail_answer_drop,
            rollup.fail_wrong
        ),
        (1, 1, 1, 1)
    );
}
