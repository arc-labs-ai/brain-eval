use super::reply::{parse_support, parse_verdict, render_support_prompt, render_verdict_prompt};
use super::*;
use crate::bench::core::outcome::Verdict;
use crate::domain::QuestionType;

use std::io::Write;
use std::sync::Mutex;
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;

use crate::llm::ValidatedModel;

const FAKE_KEY: &str = "scoring-key-sentinel";
/// Marker embedded in test replies to check that response content stays out of logs.
pub const REPLY_SENTINEL: &str = "scoring-reply-sentinel";

struct WarningWriter(Arc<Mutex<Vec<u8>>>);

impl Write for WarningWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        Write::write(&mut *self.0.lock().unwrap(), bytes)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Run a scoring callback against a loopback OpenAI-compatible endpoint
/// that serves one response with the supplied HTTP status and body.
///
/// Returns the callback result and captured logs after checking that the
/// logs contain neither the test API key nor the reply marker.
pub async fn with_scoring_reply<T, F>(
    status: &str,
    body: &str,
    score: impl FnOnce(ProviderBinding) -> F,
) -> (T, String)
where
    F: std::future::Future<Output = T>,
{
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/proxy/v1", listener.local_addr().unwrap());
    let binding = ProviderBinding::new(
        ValidatedModel::parse("gpt-6.2-sol").unwrap(),
        &base,
        FAKE_KEY,
    )
    .unwrap();
    let logs = Arc::new(Mutex::new(Vec::new()));
    let writer_logs = Arc::clone(&logs);
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_max_level(tracing::Level::WARN)
        .with_writer(move || WarningWriter(Arc::clone(&writer_logs)))
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    let serve = async {
        let (socket, _) = listener.accept().await.unwrap();
        let mut stream = BufReader::new(socket);
        let mut line = String::new();
        stream.read_line(&mut line).await.unwrap();
        assert_eq!(line, "POST /proxy/v1/chat/completions HTTP/1.1\r\n");
        let mut length = None;
        let mut has_expected_auth = false;
        loop {
            line.clear();
            assert_ne!(stream.read_line(&mut line).await.unwrap(), 0);
            if line == "\r\n" {
                break;
            }
            let (name, value) = line.split_once(':').unwrap();
            if name.eq_ignore_ascii_case("content-length") {
                length = Some(value.trim().parse::<usize>().unwrap());
            }
            if name.eq_ignore_ascii_case("authorization") {
                has_expected_auth = value.trim().strip_prefix("Bearer ") == Some(FAKE_KEY);
            }
        }
        assert!(has_expected_auth);
        stream
            .read_exact(&mut vec![0; length.unwrap()])
            .await
            .unwrap();
        let response = format!(
            "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        stream
            .get_mut()
            .write_all(response.as_bytes())
            .await
            .unwrap();
    };
    let (result, ()) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(score(binding), serve)
    })
    .await
    .unwrap();
    let logs = String::from_utf8(logs.lock().unwrap().clone()).unwrap();
    assert!(!logs.contains(REPLY_SENTINEL));
    assert!(!logs.contains(FAKE_KEY));
    (result, logs)
}

#[tokio::test]
async fn malformed_scoring_reply_is_classified_and_preserves_usage() {
    assert!(LlmJudge::from_binding(None).unwrap().is_none());
    let body = serde_json::json!({
        "choices": [{"message": {"content": REPLY_SENTINEL}}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3},
    })
    .to_string();
    let ((verdict, fallbacks), logs) = with_scoring_reply("200 OK", &body, |binding| async move {
        let judge = LlmJudge::from_binding(Some(&binding)).unwrap().unwrap();
        let verdict = judge
            .judge("q", QuestionType::SingleHop, "Where?", "Berlin", "Berlin")
            .await;
        (verdict, judge.heuristic_fallback_count())
    })
    .await;
    assert_eq!(verdict.verdict, Verdict::Correct);
    assert_eq!(verdict.grading_tokens, Some(5));
    assert_eq!(fallbacks, 1);
    assert!(logs.contains("unparseable verdict reply"));

    let (support, logs) = with_scoring_reply("200 OK", &body, |binding| async move {
        let judge = LlmJudge::from_binding(Some(&binding)).unwrap().unwrap();
        judge
            .judge_support("Where?", "Berlin", &["Berlin".to_owned()])
            .await
    })
    .await;
    assert_eq!(support.supported, None);
    assert_eq!(support.grading_tokens, Some(5));
    assert!(logs.contains("unparseable support reply"));
}

#[tokio::test]
async fn provider_rejection_leaves_scoring_usage_unknown() {
    let body = serde_json::json!({"error": REPLY_SENTINEL}).to_string();
    let ((verdict, fallbacks), logs) =
        with_scoring_reply("401 Unauthorized", &body, |binding| async move {
            let judge = LlmJudge::from_binding(Some(&binding)).unwrap().unwrap();
            let verdict = judge
                .judge("q", QuestionType::SingleHop, "Where?", "Berlin", "Berlin")
                .await;
            (verdict, judge.heuristic_fallback_count())
        })
        .await;
    assert_eq!(verdict.verdict, Verdict::Correct);
    assert_eq!(verdict.grading_tokens, None);
    assert_eq!(fallbacks, 1);
    assert!(logs.contains("HTTP 401"));

    let (support, logs) = with_scoring_reply("401 Unauthorized", &body, |binding| async move {
        let judge = LlmJudge::from_binding(Some(&binding)).unwrap().unwrap();
        judge
            .judge_support("Where?", "Berlin", &["Berlin".to_owned()])
            .await
    })
    .await;
    assert_eq!(support.supported, None);
    assert_eq!(support.grading_tokens, None);
    assert!(logs.contains("HTTP 401"));
}

#[test]
fn evaluator_model_configuration() {
    use crate::bench::synthesize::LlmSynthesizer;
    use crate::bench::Judge;

    let missing_key = Environment::from_pairs(&[
        ("BRAIN_EVAL_JUDGE_MODEL", "gpt-6.2-sol"),
        ("BRAIN_EVAL_SYNTH_MODEL", "claude-sonnet-4-6"),
    ]);
    assert!(matches!(
        Judge::from_environment(&missing_key),
        Ok(Judge::Heuristic)
    ));
    assert!(matches!(
        LlmSynthesizer::from_environment(&missing_key),
        Ok(None)
    ));

    let judge = Environment::from_pairs(&[
        ("BRAIN_EVAL_JUDGE_MODEL", "gpt-5-2025-08-07"),
        ("BRAIN_EVAL_SYNTH_MODEL", "gpt-6.2-sol"),
    ]);
    assert!(matches!(
        Judge::from_environment(&judge).map(|_| ()),
        Err(LlmClientConfigError::Model(_))
    ));

    let synth = Environment::from_pairs(&[
        ("BRAIN_EVAL_JUDGE_MODEL", "gpt-6.2-sol"),
        ("BRAIN_EVAL_SYNTH_MODEL", "gpt-4o-mini"),
    ]);
    assert!(matches!(
        LlmSynthesizer::from_environment(&synth).map(|_| ()),
        Err(LlmClientConfigError::Model(_))
    ));
}

#[test]
fn parses_clean_json() {
    let r = parse_verdict("q1", r#"{"reasoning":"matches","correct":true}"#, Some(120)).unwrap();
    assert_eq!(r.verdict, Verdict::Correct);
    assert_eq!(r.reasoning, "matches");
    assert_eq!(r.question_id, "q1");
}

#[test]
fn parses_json_wrapped_in_prose() {
    let reply = "Here is my grade:\n{\"reasoning\": \"missing date\", \"correct\": false}\nThanks.";
    let r = parse_verdict("q2", reply, Some(7)).unwrap();
    assert_eq!(r.verdict, Verdict::Incorrect);
    assert!(r.score.abs() < f64::EPSILON);
}

#[test]
fn incorrect_maps_to_zero() {
    let r = parse_verdict("q3", r#"{"reasoning":"wrong","correct":false}"#, None).unwrap();
    assert_eq!(r.verdict, Verdict::Incorrect);
    assert!(r.score.abs() < f64::EPSILON);
}

#[test]
fn unknown_or_garbage_is_none() {
    assert!(parse_verdict("q", "no json here", Some(10)).is_none());
    // Missing the required `correct` boolean.
    assert!(parse_verdict("q", r#"{"reasoning":"maybe"}"#, Some(10)).is_none());
    // Wrong type for `correct`.
    assert!(parse_verdict("q", r#"{"correct":"maybe"}"#, Some(10)).is_none());
}

#[test]
fn missing_reasoning_defaults_empty() {
    let r = parse_verdict("q", r#"{"correct":true}"#, Some(0)).unwrap();
    assert_eq!(r.verdict, Verdict::Correct);
    assert_eq!(r.reasoning, "");
}

/// What an LLM-graded question cost is what its verdict call cost, and it
/// survives the parse rather than being recoverable only from the run
/// total.
#[test]
fn a_graded_verdict_carries_the_calls_cost() {
    let r =
        parse_verdict("q-cost", r#"{"reasoning":"ok","correct":true}"#, Some(1234)).expect("parse");
    assert_eq!(r.grading_tokens, Some(1234));
}

/// A metered call that genuinely cost nothing stays distinguishable from a
/// call whose cost could not be read — the whole point of the three states.
#[test]
fn an_unreadable_verdict_cost_is_not_zero() {
    let measured = parse_verdict("q", r#"{"reasoning":"ok","correct":true}"#, Some(0));
    let unknown = parse_verdict("q", r#"{"reasoning":"ok","correct":true}"#, None);
    assert_eq!(measured.expect("parse").grading_tokens, Some(0));
    assert_eq!(unknown.expect("parse").grading_tokens, None);
}

#[test]
fn parses_support_yes() {
    let r = parse_support(r#"{"supported": true, "reasoning": "memory [2] states it"}"#)
        .expect("parse");
    assert!(r.supported);
    assert_eq!(r.reasoning, "memory [2] states it");
}

#[test]
fn parses_support_no_wrapped_in_prose() {
    let reply = "Verdict:\n{\"supported\": false, \"reasoning\": \"fact absent\"}\nDone.";
    let r = parse_support(reply).expect("parse");
    assert!(!r.supported);
}

#[test]
fn support_garbage_is_none() {
    assert!(parse_support("no json").is_none());
    assert!(parse_support(r#"{"supported":"maybe"}"#).is_none());
}

#[test]
fn verdict_template_renders_without_leftover_braces() {
    let p = render_verdict_prompt(QuestionType::Temporal, "Q?", "A", "B");
    assert!(p.contains("Question: Q?"));
    assert!(!p.contains("{{"));
    assert!(!p.contains("{question}"));
    assert!(!p.contains("{type_guidance}"));
    // Temporal guidance is spliced in.
    assert!(p.contains("off-by-one"));
    // A default type leaves no guidance block behind.
    let plain = render_verdict_prompt(QuestionType::SingleHop, "Q?", "A", "B");
    assert!(!plain.contains("{type_guidance}"));
    assert!(!plain.contains("Type-specific"));
}

#[test]
fn support_template_numbers_memories() {
    let p = render_support_prompt("Q?", "A", &["mem one".into(), "mem two".into()]);
    assert!(p.contains("[1] mem one"));
    assert!(p.contains("[2] mem two"));
    assert!(!p.contains("{retrieved}"));
}
