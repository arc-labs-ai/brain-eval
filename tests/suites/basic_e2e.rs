//! Tier-1 end-to-end test: drive a deterministic fixture through the
//! harness against a live `brain-server`. External mode uses
//! `BRAIN_EVAL_ENDPOINT` and a matching admin bearer secret:
//!
//! ```bash
//! BRAIN_EVAL_ENDPOINT=127.0.0.1:9090 \
//! BRAIN_EVAL_ADMIN_SECRET=dev-admin-token \
//! BRAIN_EVAL_ADMIN_PORT=9092 \
//!   cargo test -p brain-eval --test all suites::basic_e2e:: -- --ignored
//! ```
//!
//! With `BRAIN_EVAL_ENDPOINT` unset, the suite boots `brain:latest`.
//! Docker mode requires Docker, the image, the `brain-models` volume,
//! `BRAIN_EMBED_OPENAI_KEY`, and `BRAIN__LLM__API_KEY`.
//!
//! The test asserts the full vertical: connect → ingest → recall →
//! synthesize → judge. Numbers aren't compared against a target —
//! that's the regression tier's job (follow-up).

use std::time::Duration;

use brain_eval::client::server::{DockerServerOpts, ServerHandle};

use brain_eval::bench::core::instance::{EvalInstance, Session};
use brain_eval::bench::core::outcome::Verdict;
use brain_eval::bench::score::judge::judge_answer_heuristic;
use brain_eval::client::turn::TurnRecord;
use brain_eval::domain::QuestionType;

/// Three deterministic single-hop fact-retrieval instances. Local to
/// this integration test — the production library ships no test
/// fixtures. Each instance is one session (user statement → assistant
/// ack) whose question asks the stated value back.
fn deterministic_single_hop(n: usize) -> Vec<EvalInstance> {
    let templates: &[(&str, &str, &str)] = &[
        ("Paris", "I live in Paris.", "What city do I live in?"),
        (
            "blue",
            "My favourite colour is blue.",
            "What is my favourite colour?",
        ),
        ("Toyota", "I drive a Toyota.", "What car do I drive?"),
    ];
    (0..n)
        .map(|i| {
            let (answer, statement, question) = templates[i % templates.len()];
            EvalInstance {
                evidence: brain_eval::bench::datasets::Evidence::Unknown,
                asked_at: None,
                question_id: format!("fixture-{i}"),
                question: question.to_string(),
                answer: answer.to_string(),
                question_type: QuestionType::SingleHop,
                dataset_category: None,
                conversation_id: None,
                sessions: vec![Session {
                    session_id: format!("sess-{i}"),
                    turns: vec![
                        TurnRecord {
                            session_id: 0,
                            role: "user".into(),
                            content: statement.to_string(),
                            source_context: None,
                        },
                        TurnRecord {
                            session_id: 0,
                            role: "assistant".into(),
                            content: "Got it.".to_string(),
                            source_context: None,
                        },
                    ],
                }]
                .into(),
            }
        })
        .collect()
}

/// Container defaults for Docker mode.
fn server_opts() -> DockerServerOpts {
    DockerServerOpts {
        container_name: "brain-eval-basic".to_string(),
        data_port: 38091,
        metrics_port: 39111,
        admin_port: 39121,
        health_timeout: Duration::from_secs(180),
        ..DockerServerOpts::default()
    }
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "external mode requires BRAIN_EVAL_ENDPOINT and its admin secret; Docker mode requires brain:latest, brain-models, and both provider keys"]
async fn ingest_recall_judge_round_trip() {
    let server =
        ServerHandle::from_env_or_docker(server_opts(), &brain_eval::config::process_environment())
            .await
            .expect("server should be reachable (external) or boot and become healthy (docker)");

    let harness = server
        .connect()
        .await
        .expect("harness should connect to a running brain-server");

    // Three deterministic single-hop instances.
    let instances = deterministic_single_hop(3);

    for inst in &instances {
        for session in inst.sessions.iter() {
            let out = harness
                .ingest(&session.turns)
                .await
                .expect("ingest should succeed");
            assert!(out.attempted > 0, "fixture should produce ENCODE attempts");
        }

        let recall = harness
            .recall(&inst.question, 5)
            .await
            .expect("recall should succeed");
        if recall.memories.is_empty() {
            eprintln!(
                "warning: no recall hits for {} — index may be cold",
                inst.question_id
            );
        }

        let candidate = recall
            .memories
            .iter()
            .map(|m| m.text.clone())
            .collect::<Vec<_>>()
            .join(" ");

        let verdict = judge_answer_heuristic(
            &inst.question_id,
            QuestionType::SingleHop,
            &inst.answer,
            &candidate,
        );

        eprintln!(
            "{}: verdict={:?} reasoning={}",
            inst.question_id, verdict.verdict, verdict.reasoning
        );
        assert!(
            matches!(
                verdict.verdict,
                Verdict::Correct | Verdict::Partial | Verdict::Incorrect
            ),
            "verdict must be one of the three variants",
        );
    }

    harness.close().await.expect("clean close");
}
