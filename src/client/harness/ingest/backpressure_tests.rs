//! Overloaded ENCODE refusals are backpressure: the refused turn is re-sent
//! in order once the space can admit it, and only a run that stops
//! progressing while a turn is held gives the turn up.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use brain_db_sdk::wire::cbor::{from_cbor_bytes, from_cbor_prefix, to_cbor_bytes};
use brain_db_sdk::wire::envelope::ReceiptOutcome;
use brain_db_sdk::wire::frame::{FLAG_EOS, HEADER_SIZE, OFF_PAYLOAD_LEN};
use brain_db_sdk::wire::types::{
    EncodeResponse, ErrorCategoryWire, ErrorCodeWire, ErrorResponse, SourceContext,
    SpaceStatusResponse,
};
use brain_db_sdk::wire::{Frame, Opcode};
use brain_db_sdk::{
    Auth, BrainClient, ClientConfig, Receipt, RequestEnvelope, ResponseEnvelope, RetryPolicy,
    ServerRequestId,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use super::*;
use crate::client::harness::{BrainEvalHarness, ConversationIdentity, HarnessError};

/// What the fake space answers to one ENCODE, by its text and how often
/// that text was sent before.
#[derive(Clone, Copy)]
enum Answer {
    Accept,
    Overloaded { retry_after_ms: u32 },
    Refuse(ErrorCodeWire, ErrorCategoryWire),
}

/// The space's processing lag and budget every SPACE_STATUS reports.
#[derive(Clone, Copy)]
struct Lag {
    lag: u64,
    budget: u64,
}

type Script = fn(&str, usize) -> Answer;

#[derive(Default)]
struct Seen {
    /// Every ENCODE text in arrival order, with whether it was accepted.
    encodes: Vec<(String, bool)>,
    status_reads: usize,
}

/// A one-connection Brain that answers the handshake, ENCODE by `script`
/// and SPACE_STATUS with `lag`.
async fn fake_space(script: Script, lag: Lag) -> (SocketAddr, Arc<Mutex<Seen>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind fake");
    let addr = listener.local_addr().expect("fake address");
    let seen = Arc::new(Mutex::new(Seen::default()));
    let record = Arc::clone(&seen);
    tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept harness");
        let mut lsn = 0u64;
        while let Some(frame) = read_frame(&mut stream).await {
            let opcode = [
                Opcode::Hello,
                Opcode::Auth,
                Opcode::EncodeReq,
                Opcode::SpaceStatusReq,
            ]
            .into_iter()
            .find(|opcode| opcode.as_u16() == frame.opcode);
            let reply = match opcode {
                Some(Opcode::Hello) => (
                    Opcode::Welcome,
                    0,
                    include_bytes!("../../../../../brain-sdk/conformance/corpus/resp_welcome.bin")
                        .to_vec(),
                ),
                Some(Opcode::Auth) => (
                    Opcode::AuthOk,
                    0,
                    include_bytes!(
                        "../../../../../brain-sdk/conformance/corpus/resp_auth_ok_act_as.bin"
                    )
                    .to_vec(),
                ),
                Some(Opcode::EncodeReq) => {
                    let (_, consumed) = from_cbor_prefix::<RequestEnvelope>(&frame.payload)
                        .expect("request envelope");
                    let request: brain_db_sdk::wire::types::EncodeRequest =
                        from_cbor_bytes(&frame.payload[consumed..]).expect("encode request");
                    let mut seen = record.lock().expect("fake record");
                    let before = seen
                        .encodes
                        .iter()
                        .filter(|(text, _)| *text == request.text)
                        .count();
                    let answer = script(&request.text, before);
                    seen.encodes
                        .push((request.text, matches!(answer, Answer::Accept)));
                    drop(seen);
                    match answer {
                        Answer::Accept => {
                            lsn += 1;
                            let mut response: EncodeResponse = from_cbor_bytes(
                                ResponseEnvelope::decode_prefix(include_bytes!(
                                    "../../../../../brain-sdk/conformance/corpus/resp_encode.bin"
                                ))
                                .expect("corpus encode")
                                .1,
                            )
                            .expect("corpus encode body");
                            response.lsn = lsn;
                            response.memory_id = u128::from(lsn);
                            response.pending_stages.clear();
                            response.trace = None;
                            (Opcode::EncodeResp, FLAG_EOS, to_cbor_bytes(&response))
                        }
                        Answer::Overloaded { retry_after_ms } => refusal(
                            ErrorCodeWire::Overloaded,
                            ErrorCategoryWire::ResourceExhausted,
                            Some(retry_after_ms),
                        ),
                        Answer::Refuse(code, category) => refusal(code, category, None),
                    }
                }
                Some(Opcode::SpaceStatusReq) => {
                    record.lock().expect("fake record").status_reads += 1;
                    let mut status: SpaceStatusResponse = from_cbor_bytes(
                        ResponseEnvelope::decode_prefix(include_bytes!(
                            "../../../../../brain-sdk/conformance/corpus/resp_space_status.bin"
                        ))
                        .expect("corpus status")
                        .1,
                    )
                    .expect("corpus status body");
                    status.processing_lag = lag.lag;
                    status.processing_lag_budget = lag.budget;
                    (Opcode::SpaceStatusResp, FLAG_EOS, to_cbor_bytes(&status))
                }
                _ => return,
            };
            let (opcode, flags, body) = reply;
            let payload = if matches!(opcode, Opcode::Welcome | Opcode::AuthOk) {
                body
            } else {
                let outcome = if opcode == Opcode::Error {
                    let error: ErrorResponse = from_cbor_bytes(&body).expect("fake refusal");
                    ReceiptOutcome::Refused {
                        code: error.code as u16,
                    }
                } else {
                    ReceiptOutcome::Ok
                };
                let mut payload = to_cbor_bytes(&envelope(frame.opcode, frame.stream_id, outcome));
                payload.extend(body);
                payload
            };
            let reply = Frame::new(opcode.as_u16(), flags, frame.stream_id, payload);
            if stream
                .write_all(&reply.encode().expect("encode fake frame"))
                .await
                .is_err()
            {
                return;
            }
        }
    });
    (addr, seen)
}

fn refusal(
    code: ErrorCodeWire,
    category: ErrorCategoryWire,
    retry_after_ms: Option<u32>,
) -> (Opcode, u8, Vec<u8>) {
    let body = to_cbor_bytes(&ErrorResponse {
        code,
        category,
        message: "fake refusal".to_owned(),
        details: None,
        retry_after_ms,
    });
    (Opcode::Error, FLAG_EOS, body)
}

fn envelope(op: u16, stream_id: u32, outcome: ReceiptOutcome) -> ResponseEnvelope {
    let server_request_id = ServerRequestId(u128::from(stream_id));
    ResponseEnvelope {
        server_request_id,
        trace_id: None,
        receipt: Receipt {
            op,
            namespace: None,
            space: None,
            server_request_id,
            replayed: false,
            stages_us: Default::default(),
            total_us: 0,
            memories_read: None,
            memories_written: None,
            rows_scanned: None,
            bytes_read: None,
            bytes_written: None,
            provider_calls: None,
            embed_tokens: None,
            cache_hits: None,
            cache_misses: None,
            provider_usage: Vec::new(),
            schema_version: None,
            schema_decl: None,
            outcome,
        },
    }
}

async fn read_frame(stream: &mut TcpStream) -> Option<Frame> {
    let mut header = [0; HEADER_SIZE];
    stream.read_exact(&mut header).await.ok()?;
    let [a, b, c] = header[OFF_PAYLOAD_LEN..OFF_PAYLOAD_LEN + 3]
        .try_into()
        .expect("wire length field");
    let size = u32::from_be_bytes([0, a, b, c]) as usize;
    let mut bytes = Vec::from(header);
    bytes.resize(HEADER_SIZE + size, 0);
    stream.read_exact(&mut bytes[HEADER_SIZE..]).await.ok()?;
    Some(Frame::decode(&bytes).expect("valid harness frame").0)
}

/// A delegated harness without a lifecycle subscription, whose run stalls
/// after `stall` without progress. The client never retries on its own, so
/// every refusal reaches the ingest.
async fn harness(addr: SocketAddr, stall: Duration) -> BrainEvalHarness {
    let mut config = ClientConfig::new(Auth::Token(b"fake".to_vec()));
    config.retry = RetryPolicy::none();
    let client = BrainClient::connect_with(addr, config)
        .await
        .expect("connect to fake space");
    let options = HarnessOptions::new(false, false)
        .with_ingest_policy(IngestPolicy::new(IngestWindow::default(), stall));
    BrainEvalHarness {
        client,
        identity: HarnessIdentity::Delegated(
            ConversationIdentity::new("acme", "conversation".into()).expect("selector"),
            options,
        ),
    }
}

fn turn(content: &str) -> TurnRecord {
    TurnRecord {
        session_id: 0,
        role: "user".into(),
        content: content.into(),
        source_context: Some(SourceContext::default()),
    }
}

/// Records what the ingest reported to the space scheduler and the journal.
#[derive(Default)]
struct Recorder {
    failed: Mutex<Vec<(usize, usize)>>,
    overloads: Mutex<Vec<Option<Duration>>>,
}

impl WriteObserver for Recorder {
    async fn observe(&self, observation: WriteObservation<'_>) -> std::io::Result<()> {
        if let WriteObservation::Failed(session, turn) = observation {
            self.failed.lock().expect("recorder").push((session, turn));
        }
        Ok(())
    }

    fn overloaded(&self, delay: Option<Duration>) {
        self.overloads.lock().expect("recorder").push(delay);
    }
}

const RETRY_AFTER_MS: u32 = 60_000;

#[tokio::test]
async fn ingest_resends_an_overloaded_turn_once_the_space_lag_is_within_budget_in_order() {
    let script: Script = |text, before| match (text, before) {
        ("s0 t1", 0) => Answer::Overloaded {
            retry_after_ms: RETRY_AFTER_MS,
        },
        _ => Answer::Accept,
    };
    let (addr, seen) = fake_space(script, Lag { lag: 3, budget: 8 }).await;
    let harness = harness(addr, Duration::from_secs(4)).await;
    let first = [turn("s0 t0"), turn("s0 t1"), turn("s0 t2")];
    let second = [turn("s1 t0")];
    let recorder = Recorder::default();

    let started = std::time::Instant::now();
    let (outcome, errors) = harness
        .replay_conversation([&first[..], &second[..]], WaitMode::Ack, &recorder)
        .await
        .expect("ingest");

    assert!(errors.is_empty(), "an overloaded refusal is not a failure");
    assert!(
        started.elapsed() < Duration::from_millis(u64::from(RETRY_AFTER_MS)),
        "a status within budget re-sends before retry_after passes"
    );
    let seen = seen.lock().expect("fake record");
    let sent: Vec<_> = seen
        .encodes
        .iter()
        .map(|(text, accepted)| (text.as_str(), *accepted))
        .collect();
    assert_eq!(
        sent,
        [
            ("s0 t0", true),
            ("s0 t1", false),
            ("s0 t1", true),
            ("s0 t2", true),
            ("s1 t0", true),
        ],
        "the refused turn is re-sent before any later turn"
    );
    assert!(
        seen.status_reads >= 1,
        "the re-send waited on the space status"
    );
    let order: Vec<_> = outcome
        .acknowledged
        .iter()
        .map(|ack| (ack.session, ack.turn))
        .collect();
    assert_eq!(order, [(0, 0), (0, 1), (0, 2), (1, 0)]);
    assert_eq!(outcome.attempted, 4, "a re-sent turn is attempted once");
    assert_eq!(outcome.stored_ids.len(), 4, "each turn lands once");
    assert_eq!(outcome.overloaded_retries, 1);
    assert!(outcome.stall.is_none());
    assert!(recorder.failed.lock().expect("recorder").is_empty());
    assert_eq!(
        *recorder.overloads.lock().expect("recorder"),
        [Some(Duration::from_millis(u64::from(RETRY_AFTER_MS)))],
        "the scheduler hears each refusal's retry window"
    );
}

#[tokio::test]
async fn ingest_resends_an_overloaded_turn_after_retry_after_while_the_space_still_lags() {
    let script: Script = |text, before| match (text, before) {
        ("s0 t0", 0) => Answer::Overloaded { retry_after_ms: 50 },
        _ => Answer::Accept,
    };
    let (addr, seen) = fake_space(script, Lag { lag: 9, budget: 8 }).await;
    let harness = harness(addr, Duration::from_secs(4)).await;
    let turns = [turn("s0 t0"), turn("s0 t1")];

    let (outcome, errors) = harness
        .replay_conversation([&turns[..]], WaitMode::Ack, &Recorder::default())
        .await
        .expect("ingest");

    assert!(errors.is_empty());
    assert_eq!(outcome.overloaded_retries, 1);
    let texts: Vec<_> = seen
        .lock()
        .expect("fake record")
        .encodes
        .iter()
        .map(|(text, _)| text.clone())
        .collect();
    assert_eq!(texts, ["s0 t0", "s0 t0", "s0 t1"]);
}

#[tokio::test]
async fn ingest_names_a_backpressure_stall_when_overload_outlasts_the_stall_window() {
    let script: Script = |_, _| Answer::Overloaded { retry_after_ms: 50 };
    let (addr, seen) = fake_space(script, Lag { lag: 20, budget: 8 }).await;
    let stall = Duration::from_millis(600);
    let harness = harness(addr, stall).await;
    let first = [turn("s0 t0"), turn("s0 t1")];
    let second = [turn("s1 t0")];
    let recorder = Recorder::default();

    let (outcome, errors) = harness
        .replay_conversation([&first[..], &second[..]], WaitMode::Ack, &recorder)
        .await
        .expect("ingest");

    assert_eq!(errors.len(), 1, "{errors:?}");
    let (session, error) = &errors[0];
    assert_eq!(*session, 0);
    assert!(
        matches!(error, HarnessError::BackpressureStalled(_)),
        "{error}"
    );
    let message = error.to_string();
    assert!(message.contains("overloaded"), "{message}");
    assert!(message.contains("retry_after 50 ms"), "{message}");
    assert!(outcome.acknowledged.is_empty());
    assert_eq!(outcome.attempted, 1);
    assert!(outcome.overloaded_retries >= 1);
    assert_eq!(*recorder.failed.lock().expect("recorder"), [(0, 0)]);
    let seen = seen.lock().expect("fake record");
    assert!(
        seen.encodes.iter().all(|(text, _)| text == "s0 t0"),
        "no later turn is sent while one is held"
    );
    assert_eq!(
        u64::try_from(seen.encodes.len()).expect("count"),
        outcome.overloaded_retries + 1
    );
}

#[tokio::test]
async fn ingest_stops_every_session_when_the_llm_credential_is_missing() {
    let script: Script = |_, _| {
        Answer::Refuse(
            ErrorCodeWire::LlmCredentialMissing,
            ErrorCategoryWire::Conflict,
        )
    };
    let (addr, seen) = fake_space(script, Lag { lag: 0, budget: 8 }).await;
    let harness = harness(addr, Duration::from_secs(4)).await;
    let first = [turn("s0 t0"), turn("s0 t1")];
    let second = [turn("s1 t0")];
    let recorder = Recorder::default();

    let (outcome, errors) = harness
        .replay_conversation([&first[..], &second[..]], WaitMode::Ack, &recorder)
        .await
        .expect("ingest");

    assert_eq!(errors.len(), 1);
    assert!(
        matches!(&errors[0].1, HarnessError::Sdk(error) if error.is_llm_credential_missing()),
        "{}",
        errors[0].1
    );
    assert_eq!(seen.lock().expect("fake record").encodes.len(), 1);
    assert_eq!(outcome.overloaded_retries, 0);
    assert_eq!(*recorder.failed.lock().expect("recorder"), [(0, 0)]);
}

#[tokio::test]
async fn ingest_drops_the_rest_of_a_session_after_a_refusal_that_is_not_backpressure() {
    let script: Script = |text, _| match text {
        "s0 t0" => Answer::Refuse(
            ErrorCodeWire::InvalidArgument,
            ErrorCategoryWire::Validation,
        ),
        _ => Answer::Accept,
    };
    let (addr, seen) = fake_space(script, Lag { lag: 0, budget: 8 }).await;
    let harness = harness(addr, Duration::from_secs(4)).await;
    let first = [turn("s0 t0"), turn("s0 t1")];
    let second = [turn("s1 t0")];
    let recorder = Recorder::default();

    let (outcome, errors) = harness
        .replay_conversation([&first[..], &second[..]], WaitMode::Ack, &recorder)
        .await
        .expect("ingest");

    assert_eq!(errors.len(), 1);
    assert!(matches!(&errors[0], (0, HarnessError::Sdk(_))));
    let texts: Vec<_> = seen
        .lock()
        .expect("fake record")
        .encodes
        .iter()
        .map(|(text, _)| text.clone())
        .collect();
    assert_eq!(texts, ["s0 t0", "s1 t0"], "the refused session stops");
    assert_eq!(outcome.overloaded_retries, 0);
    assert!(recorder.overloads.lock().expect("recorder").is_empty());
    assert_eq!(*recorder.failed.lock().expect("recorder"), [(0, 0)]);
}
