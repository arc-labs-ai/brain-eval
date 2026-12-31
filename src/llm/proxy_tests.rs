use std::{collections::BTreeMap, time::Duration};

use serde_json::{json, Value};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::TcpListener,
    time::timeout,
};

use super::{
    LlmClient, LlmClientConfigError, ProviderBinding, ValidatedModel, DEFAULT_OPENAI_MODEL,
};

const OPENAI_MODEL: &str = DEFAULT_OPENAI_MODEL;
const ANTHROPIC_MODEL: &str = "claude-sonnet";
const TEST_TIMEOUT: Duration = Duration::from_secs(5);

struct RecordedRequest {
    start_line: String,
    headers: BTreeMap<String, String>,
    body: Value,
}

async fn exchange(listener: &TcpListener, response: &str) -> RecordedRequest {
    let (socket, _) = listener.accept().await.unwrap();
    let mut stream = BufReader::new(socket);
    let mut start_line = String::new();
    stream.read_line(&mut start_line).await.unwrap();
    let mut headers = BTreeMap::new();
    loop {
        let mut line = String::new();
        assert_ne!(stream.read_line(&mut line).await.unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        let (name, value) = line.split_once(':').unwrap();
        headers.insert(name.to_ascii_lowercase(), value.trim().to_owned());
    }
    let mut body = vec![0; headers["content-length"].parse().unwrap()];
    stream.read_exact(&mut body).await.unwrap();
    stream
        .get_mut()
        .write_all(response.as_bytes())
        .await
        .unwrap();
    RecordedRequest {
        start_line,
        headers,
        body: serde_json::from_slice(&body).unwrap(),
    }
}

fn response(status: &str, extra_headers: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra_headers}\r\n{body}",
        body.len()
    )
}

fn client(listener: &TcpListener, base_path: &str, model: &str, key: &str) -> LlmClient {
    let base = format!("http://{}{base_path}", listener.local_addr().unwrap());
    let binding = ProviderBinding::new(ValidatedModel::parse(model).unwrap(), &base, key).unwrap();
    LlmClient::from_binding(binding).unwrap()
}

#[test]
fn binding_rejects_invalid_base_urls_without_echoing_input() {
    for base in [
        "invalid-url-secret",
        "ftp://localhost/v1",
        "http:///v1",
        "http://localhost:0/v1",
        "http://user:url-secret@localhost/v1",
        "http://@localhost/v1",
        "http://localhost/v1?secret=value",
        "http://localhost/v1#secret",
        "http://local\nhost/v1",
        "http://localhost/v1/chat/completions/",
        "http://localhost/v1/messages",
    ] {
        for model in [OPENAI_MODEL, ANTHROPIC_MODEL] {
            let model = ValidatedModel::parse(model).unwrap();
            let error = ProviderBinding::new(model, base, "fake-key").unwrap_err();
            assert!(matches!(error, LlmClientConfigError::InvalidBaseUrl));
            assert_eq!(error.to_string(), "invalid Eval LLM base URL");
        }
    }
}

#[test]
fn binding_requires_a_header_safe_credential_and_redacts_debug() {
    for model in [OPENAI_MODEL, ANTHROPIC_MODEL] {
        let model = ValidatedModel::parse(model).unwrap();
        let base = "https://example.test/private-proxy-path";
        for key in ["", " \t"] {
            let error = ProviderBinding::new(model.clone(), base, key).unwrap_err();
            assert!(matches!(error, LlmClientConfigError::MissingCredential));
        }
        let error = ProviderBinding::new(model.clone(), base, "key-secret\r\n").unwrap_err();
        assert!(matches!(error, LlmClientConfigError::InvalidCredential));
        assert_eq!(error.to_string(), "invalid Eval LLM credential");
        let binding = ProviderBinding::new(model, base, "key-secret").unwrap();
        let debug = format!("{binding:?}");
        assert!(!debug.contains("key-secret"));
        assert!(!debug.contains("private-proxy-path"));
        assert!(binding.credential.is_sensitive());
    }
}

#[tokio::test]
async fn shared_gateway_routes_and_decodes_both_dialects() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    for (model, route, body) in [
        (
            OPENAI_MODEL,
            "chat/completions",
            r#"{"choices":[{"message":{"content":"Berlin"}}],"usage":{"prompt_tokens":3,"completion_tokens":2}}"#,
        ),
        (
            ANTHROPIC_MODEL,
            "messages",
            r#"{"content":[{"type":"text","text":"Ber"},{"type":"text","text":"lin"}],"usage":{"input_tokens":3,"output_tokens":2}}"#,
        ),
    ] {
        let client = client(&listener, "/v1///", model, "shared-key");
        let reply = response("200 OK", "", body);
        let (request, output) = timeout(TEST_TIMEOUT, async {
            tokio::join!(exchange(&listener, &reply), client.complete("Capital?", 32))
        })
        .await
        .unwrap();
        assert_eq!(request.start_line, format!("POST /v1/{route} HTTP/1.1\r\n"));
        assert_eq!(request.headers["content-type"], "application/json");
        assert_auth(&request, model, "shared-key");
        let expected_body = if model == OPENAI_MODEL {
            json!({
                "model": "gpt-6.2-sol",
                "max_completion_tokens": 32,
                "messages": [{"role": "user", "content": "Capital?"}],
                "seed": 42
            })
        } else {
            json!({
                "model": model,
                "max_tokens": 32,
                "temperature": 0,
                "messages": [{"role": "user", "content": "Capital?"}]
            })
        };
        assert_eq!(request.body, expected_body);
        let output = output.unwrap();
        assert_eq!(output.text, "Berlin");
        assert_eq!(output.usage.total(), Some(5));
    }
}

fn assert_auth(request: &RecordedRequest, model: &str, key: &str) {
    if model == OPENAI_MODEL {
        assert_eq!(request.headers["authorization"], format!("Bearer {key}"));
        assert!(!request.headers.contains_key("x-api-key"));
        assert!(!request.headers.contains_key("anthropic-version"));
    } else {
        assert_eq!(request.headers["x-api-key"], key);
        assert_eq!(request.headers["anthropic-version"], "2023-06-01");
        assert!(!request.headers.contains_key("authorization"));
    }
}

#[tokio::test]
async fn provider_overrides_route_structured_requests() {
    let openai = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let anthropic = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let schema = json!({"type": "object", "required": ["answer"]});
    for (listener, model, key, base, path, body) in [
        (
            &openai,
            OPENAI_MODEL,
            "openai-key",
            "/openai/v1",
            "/openai/v1/chat/completions",
            r#"{"choices":[{"message":{"content":"{\"answer\":true}"}}]}"#,
        ),
        (
            &anthropic,
            ANTHROPIC_MODEL,
            "anthropic-key",
            "/anthropic/v1/",
            "/anthropic/v1/messages",
            r#"{"content":[{"type":"text","text":"ignored"},{"type":"tool_use","input":{"answer":true}}]}"#,
        ),
    ] {
        let client = client(listener, base, model, key);
        let reply = response("200 OK", "", body);
        let (request, output) = timeout(TEST_TIMEOUT, async {
            tokio::join!(
                exchange(listener, &reply),
                client.complete_json("Answer?", 32, schema.clone())
            )
        })
        .await
        .unwrap();
        assert_eq!(request.start_line, format!("POST {path} HTTP/1.1\r\n"));
        assert_auth(&request, model, key);
        assert_eq!(
            client.request_temperature(),
            request.body.get("temperature").and_then(Value::as_f64)
        );
        if model == OPENAI_MODEL {
            assert_eq!(
                request.body,
                json!({
                    "model": "gpt-6.2-sol",
                    "max_completion_tokens": 32,
                    "messages": [{"role": "user", "content": "Answer?"}],
                    "response_format": {"type": "json_object"}
                })
            );
        } else {
            assert_eq!(request.body["model"], ANTHROPIC_MODEL);
            assert_eq!(request.body["max_tokens"], 32);
            assert_eq!(request.body["temperature"], 0);
            assert!(request.body.get("max_completion_tokens").is_none());
            assert!(request.body.get("response_format").is_none());
            assert_eq!(
                request.body["messages"],
                json!([{"role": "user", "content": "Answer?"}])
            );
            assert_eq!(request.body["tools"][0]["input_schema"], schema);
            assert_eq!(request.body["tools"][0]["name"], "emit_json");
            assert_eq!(
                request.body["tool_choice"],
                json!({"type": "tool", "name": "emit_json"})
            );
        }
        assert_eq!(output.unwrap().text, r#"{"answer":true}"#);
    }
}

#[tokio::test]
async fn openai_sampling_respects_model_capabilities() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    for (model, expected_temperature) in [
        ("gpt-6-fixture", Some(0.0)),
        ("gpt-6.2-sol-2026-12-04", None),
    ] {
        let client = client(&listener, "/v1", model, "test-key");
        let reply = response(
            "200 OK",
            "",
            r#"{"choices":[{"message":{"content":"ok"}}]}"#,
        );
        let (request, output) = timeout(TEST_TIMEOUT, async {
            tokio::join!(exchange(&listener, &reply), client.complete("test", 32))
        })
        .await
        .unwrap();
        assert_eq!(output.unwrap().text, "ok");
        assert_eq!(client.request_temperature(), expected_temperature);
        assert_eq!(
            request.body.get("temperature").and_then(Value::as_f64),
            expected_temperature
        );
        assert_eq!(request.body["seed"], 42);
    }
}

#[tokio::test]
async fn provider_errors_redact_response_text() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    for (model, provider) in [(OPENAI_MODEL, "openai"), (ANTHROPIC_MODEL, "anthropic")] {
        let client = client(&listener, "/v1", model, "key-secret");
        for (status, expected) in [
            ("401 Unauthorized", format!("{provider} HTTP 401")),
            ("200 OK", "malformed Eval LLM response JSON".to_owned()),
        ] {
            let reply = response(
                status,
                "",
                r#"{"choices":"key-secret","content":"body-secret"}"#,
            );
            let (_, result) = timeout(TEST_TIMEOUT, async {
                tokio::join!(exchange(&listener, &reply), client.complete("prompt", 32))
            })
            .await
            .unwrap();
            assert_eq!(result.unwrap_err(), expected);
        }
    }
}

#[tokio::test]
async fn redirects_never_reach_the_same_origin_target() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    for (model, provider) in [(OPENAI_MODEL, "openai"), (ANTHROPIC_MODEL, "anthropic")] {
        let client = client(&listener, "/v1", model, "key-secret");
        let reply = response(
            "307 Temporary Redirect",
            "Location: /redirect-target\r\n",
            "body-secret",
        );
        let (request, result) = timeout(TEST_TIMEOUT, async {
            tokio::join!(exchange(&listener, &reply), client.complete("prompt", 32))
        })
        .await
        .expect("provider redirect must return without contacting its target");
        assert_auth(&request, model, "key-secret");
        assert_eq!(result.unwrap_err(), format!("{provider} HTTP 307"));
        assert!(timeout(Duration::from_millis(100), listener.accept())
            .await
            .is_err());
    }
}

#[tokio::test]
async fn disconnected_provider_retries_and_redacts_the_endpoint() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let client = client(&listener, "/private-path/v1", OPENAI_MODEL, "key-secret");
    let (_, result) = timeout(TEST_TIMEOUT, async {
        tokio::join!(
            async {
                for _ in 0..super::MAX_RETRIES {
                    exchange(&listener, "").await;
                }
            },
            client.complete("prompt", 32)
        )
    })
    .await
    .unwrap();
    assert_eq!(result.unwrap_err(), "Eval LLM transport failed");
}

#[tokio::test]
async fn shared_budget_clients_stream_openai_usage_and_anthropic_tool_arguments() {
    use std::num::NonZeroUsize;
    let limiter =
        super::ProviderLimiter::new(super::ProviderBudget::new(NonZeroUsize::MIN, None, None));
    let cases = [
        (OPENAI_MODEL, concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"é\"}}]}\r\n\r\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":4}}\n\n",
            "data: [DONE]\n\n",
        ), "é"),
        (ANTHROPIC_MODEL, concat!(
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":7}}}\n\n",
            "data: {\"type\":\"content_block_start\",\"content_block\":{\"type\":\"tool_use\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"partial_json\":\"{\\\"ok\\\":\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"partial_json\":\"true}\"}}\n\n",
            "data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":4}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        ), "{\"ok\":true}"),
    ];
    for (model, body, expected) in cases {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let reply = response("200 OK", "", body).replace("application/json", "text/event-stream");
        let client =
            client(&listener, "/v1", model, "synthetic-stream-key").limited(limiter.clone());
        let (request, result) = timeout(TEST_TIMEOUT, async {
            tokio::join!(
                exchange(&listener, &reply),
                client.complete_json("prompt", 32, json!({"type":"object"}))
            )
        })
        .await
        .unwrap();
        let result = result.unwrap();
        assert_eq!(request.body["stream"], true);
        assert_eq!(result.text, expected);
        assert_eq!(result.usage.total(), Some(11));
    }
}

#[tokio::test]
async fn shared_budget_client_times_out_if_provider_stalls_response_headers() {
    use std::num::NonZeroUsize;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let client = client(&listener, "/v1", OPENAI_MODEL, "synthetic-stream-key").limited(
        super::ProviderLimiter::new(super::ProviderBudget::new(NonZeroUsize::MIN, None, None)),
    );
    let request = client.client.post(client.binding.endpoint.clone());
    let peer = async {
        let (socket, _) = timeout(TEST_TIMEOUT, listener.accept())
            .await
            .unwrap()
            .unwrap();
        let mut stream = BufReader::new(socket);
        let mut line = String::new();
        assert_ne!(
            timeout(TEST_TIMEOUT, stream.read_line(&mut line))
                .await
                .unwrap()
                .unwrap(),
            0
        );
        tokio::time::pause();
        tokio::time::advance(super::STREAM_ATTEMPT_DEADLINE + Duration::from_millis(1)).await;
        stream
    };
    let (outcome, _peer) = tokio::join!(
        client.response(request, super::openai::parse_openai_body),
        peer,
    );
    assert!(matches!(
        outcome.unwrap_err().kind,
        super::CallErrorKind::Timeout
    ));
}

#[tokio::test]
async fn shared_budget_client_refuses_an_oversized_nonstreaming_reply() {
    use std::num::NonZeroUsize;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let client = client(&listener, "/v1", OPENAI_MODEL, "synthetic-stream-key").limited(
        super::ProviderLimiter::new(super::ProviderBudget::new(NonZeroUsize::MIN, None, None)),
    );
    let reply = response(
        "200 OK",
        "",
        &" ".repeat(super::MAX_JSON_RESPONSE_BYTES + 1),
    );
    let (request, result) = timeout(TEST_TIMEOUT, async {
        tokio::join!(exchange(&listener, &reply), client.complete("prompt", 32))
    })
    .await
    .unwrap();
    assert_eq!(request.body["stream"], true);
    assert_eq!(result.unwrap_err(), "malformed Eval LLM response JSON");
}
