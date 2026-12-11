use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use brain_db_sdk::wire::cbor::{from_cbor_bytes, from_cbor_prefix, to_cbor_bytes};
use brain_db_sdk::wire::envelope::ReceiptOutcome;
use brain_db_sdk::wire::frame::{FLAG_EOS, HEADER_SIZE, OFF_PAYLOAD_LEN};
use brain_db_sdk::wire::types::{
    permissions, ActAs, AuthCredentials, AuthOkPayload, AuthPayload, EncodeRequest, EncodeResponse,
    EncodeTraceStageStatus, ErrorCategoryWire, ErrorCodeWire, ErrorResponse,
    LlmCredentialVerifyResponse, MemoryKindWire, MemoryResult, RecallRequest, RecallResponseFrame,
    SchemaGetRequest, SpaceCreateResponse, StageKind, VerifyOutcome, WaitMode,
};
use brain_db_sdk::wire::{Frame, Opcode};
use brain_db_sdk::{CallOptions, Receipt, ResponseEnvelope, ServerRequestId};
use serde::Deserialize;

use super::TOKEN;

pub const Q1_ORACLE_CUE: &str = "Color 1 is blue.";
pub const Q1_ORACLE_MEMORY: &str = "q1 oracle-only fixture memory";

const IO_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_CONNECTIONS: usize = 16;
const MAX_SCRAPES: usize = 64;
const MAX_FRAMES: usize = 8;
const MAX_PAYLOAD: usize = 8192;

#[derive(Clone, Copy)]
pub enum Scenario {
    IdentityMismatch,
    DelegationDenied,
    SchemaMissing,
    CredentialMissing,
    SpaceCreateDenied,
    SpaceAlreadyExists,
    Normal,
    Direct,
    WriteEvidence(WaitMode),
    AckWithoutPending,
}

#[derive(Debug)]
pub struct Event {
    opcode: Opcode,
    identity: Option<ActAs>,
    accepted_write: bool,
    wait: Option<WaitMode>,
}

impl Event {
    pub fn opcode(&self) -> Opcode {
        self.opcode
    }

    pub fn identity(&self) -> &ActAs {
        self.identity.as_ref().expect("delegated fixture request")
    }

    pub fn wait(&self) -> Option<WaitMode> {
        self.wait
    }

    pub fn accepted_write(&self) -> bool {
        self.accepted_write
    }
}

pub struct Peer {
    worker: Worker<Vec<Event>>,
    observations: Arc<Observations>,
}

#[derive(Default)]
struct Observations {
    recalls: AtomicUsize,
    scrapes: AtomicUsize,
    ingest_byes: IngestByes,
}

#[derive(Clone, Default)]
pub struct IngestByes(Arc<Mutex<Vec<Option<usize>>>>);

impl IngestByes {
    fn record_encode(&self) -> usize {
        let mut byes = self.0.lock().expect("recording ingest connections");
        let index = byes.len();
        byes.push(None);
        index
    }

    fn record_bye(&self, index: usize, scrapes: usize) {
        self.0.lock().expect("recording ingest BYE")[index] = Some(scrapes);
    }

    pub fn scrapes_at_bye(&self) -> Vec<Option<usize>> {
        self.0.lock().expect("reading ingest BYEs").clone()
    }
}

pub struct RecallGate {
    entered: Receiver<()>,
    release: SyncSender<()>,
}

impl RecallGate {
    pub fn release_if_entered(
        &self,
        before_release: impl FnOnce() -> Result<(), String>,
    ) -> Result<bool, String> {
        match self.entered.try_recv() {
            Ok(()) => {}
            Err(TryRecvError::Empty) => return Ok(false),
            Err(error) => return Err(format!("observe recall gate: {error}")),
        }
        before_release()?;
        self.release
            .try_send(())
            .map_err(|error| format!("release gated recall: {error}"))?;
        Ok(true)
    }
}

enum RecallTiming {
    Immediate,
    Gate {
        cue: String,
        entered: SyncSender<()>,
        release: Mutex<Option<Receiver<()>>>,
    },
    #[cfg(target_os = "macos")]
    Delay(Duration),
}

impl RecallTiming {
    fn before_reply(&self, payload: &[u8]) -> bool {
        match self {
            Self::Immediate => {}
            #[cfg(target_os = "macos")]
            Self::Delay(delay) => thread::sleep(*delay),
            Self::Gate {
                cue,
                entered,
                release,
            } => {
                let (request, _): (RecallRequest, _) =
                    from_cbor_prefix(payload).expect("decode fixture recall cue");
                if request.cue_text == *cue {
                    let receiver = release.lock().expect("recall gate").take();
                    if let Some(receiver) = receiver {
                        return entered.try_send(()).is_ok()
                            && receiver.recv_timeout(IO_TIMEOUT).is_ok();
                    }
                }
            }
        }
        true
    }
}

impl Peer {
    pub fn start(scenario: Scenario) -> Self {
        Self::start_with_timing(scenario, RecallTiming::Immediate)
    }

    pub fn start_with_recall_gate(scenario: Scenario, cue: &str) -> (Self, RecallGate) {
        let (signal, entered) = mpsc::sync_channel(1);
        let (release, receiver) = mpsc::sync_channel(1);
        let peer = Self::start_with_timing(
            scenario,
            RecallTiming::Gate {
                cue: cue.to_owned(),
                entered: signal,
                release: Mutex::new(Some(receiver)),
            },
        );
        (peer, RecallGate { entered, release })
    }

    #[cfg(target_os = "macos")]
    pub fn start_with_recall_delay(delay: Duration) -> Self {
        Self::start_with_timing(Scenario::Normal, RecallTiming::Delay(delay))
    }

    fn start_with_timing(scenario: Scenario, timing: RecallTiming) -> Self {
        let observations = Arc::new(Observations::default());
        let observed = Arc::clone(&observations);
        let worker = Worker::start(move |listener, stop| {
            record(listener, stop, scenario, &observed, &timing)
        });
        Self {
            worker,
            observations,
        }
    }

    pub fn endpoint(&self) -> SocketAddr {
        self.worker.endpoint
    }

    pub fn finish(self) -> Vec<Event> {
        self.worker.finish()
    }

    pub fn ingest_byes(&self) -> IngestByes {
        self.observations.ingest_byes.clone()
    }

    pub fn metrics(&self, body: &'static str) -> MetricsPeer {
        self.metrics_sequence(body, 0, body)
    }

    pub fn metrics_sequence(
        &self,
        pending: &'static str,
        pending_scrapes: usize,
        quiet: &'static str,
    ) -> MetricsPeer {
        let observations = Arc::clone(&self.observations);
        MetricsPeer(Worker::start(move |listener, stop| {
            let deadline = Instant::now() + Duration::from_secs(25);
            while let Some(mut stream) = accept_until(&listener, stop, deadline) {
                let scrapes = observations.scrapes.fetch_add(1, Ordering::AcqRel) + 1;
                assert!(scrapes <= MAX_SCRAPES, "too many fixture scrapes");
                let body = if scrapes <= pending_scrapes {
                    pending
                } else {
                    quiet
                };
                serve_metrics(&mut stream, &observations.recalls, body);
            }
            observations.scrapes.load(Ordering::Acquire)
        }))
    }
}

pub struct MintPeer(Worker<()>);

impl MintPeer {
    pub fn start() -> Self {
        Self(Worker::start(|listener, stop| {
            let deadline = Instant::now() + Duration::from_secs(25);
            for _ in 0..3 {
                let Some(stream) = accept_until(&listener, stop, deadline) else {
                    return;
                };
                serve_mint(stream).expect("serve fixture mint request");
            }
        }))
    }

    pub fn port(&self) -> u16 {
        self.0.endpoint.port()
    }
}

fn serve_mint(mut stream: TcpStream) -> io::Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(IO_TIMEOUT))?;
    stream.set_write_timeout(Some(IO_TIMEOUT))?;
    let mut input = BufReader::new(&mut stream).take(MAX_PAYLOAD as u64);
    let mut line = String::new();
    input.read_line(&mut line)?;
    assert_eq!(line, "POST /v1/api-keys HTTP/1.1\r\n");
    let mut content_length = None;
    loop {
        line.clear();
        assert!(
            input.read_line(&mut line)? > 0,
            "incomplete mint request headers"
        );
        if line == "\r\n" {
            break;
        }
        let (name, value) = line.split_once(':').expect("mint header");
        if name.eq_ignore_ascii_case("content-length") {
            content_length = Some(value.trim().parse::<usize>().expect("mint body length"));
        }
    }
    let content_length = content_length.expect("mint content length");
    assert!(content_length <= MAX_PAYLOAD);
    input.read_exact(&mut vec![0; content_length])?;

    let body = serde_json::json!({"secret": TOKEN}).to_string();
    write!(
        stream,
        "HTTP/1.1 201 Created\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

pub struct MetricsPeer(Worker<usize>);

impl MetricsPeer {
    pub fn url(&self) -> String {
        format!("http://{}/custom-metrics", self.0.endpoint)
    }

    pub fn finish(self) -> usize {
        let scrapes = self.0.finish();
        assert!(scrapes > 0, "missing configured metrics scrape");
        scrapes
    }
}

struct Worker<T> {
    endpoint: SocketAddr,
    stopping: Arc<AtomicBool>,
    worker: Option<JoinHandle<T>>,
}

impl<T: Send + 'static> Worker<T> {
    fn start(serve: impl FnOnce(TcpListener, &AtomicBool) -> T + Send + 'static) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind recording peer");
        listener.set_nonblocking(true).expect("set bounded accept");
        let endpoint = listener.local_addr().expect("recording peer address");
        let stopping = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&stopping);
        let worker = thread::spawn(move || serve(listener, &stop));
        Self {
            endpoint,
            stopping,
            worker: Some(worker),
        }
    }

    fn finish(mut self) -> T {
        self.stopping.store(true, Ordering::Release);
        self.worker
            .take()
            .expect("recording worker")
            .join()
            .expect("recording peer failed")
    }
}

impl<T> Drop for Worker<T> {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let result = worker.join();
            if !thread::panicking() {
                result.expect("recording peer failed");
            }
        }
    }
}

fn accept_until(listener: &TcpListener, stop: &AtomicBool, deadline: Instant) -> Option<TcpStream> {
    loop {
        assert!(Instant::now() < deadline, "recording peer accept deadline");
        let stopping = stop.load(Ordering::Acquire);
        match listener.accept() {
            Ok((stream, _)) => return Some(stream),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock && stopping => return None,
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(5));
            }
            Err(error) => panic!("recording peer accept failed: {error}"),
        }
    }
}

fn serve_metrics(stream: &mut TcpStream, recalls: &AtomicUsize, body: &str) {
    stream
        .set_nonblocking(false)
        .expect("use timed metrics reads");
    let deadline = Instant::now() + IO_TIMEOUT;
    let mut request = Vec::new();
    while !request.ends_with(b"\r\n\r\n") {
        assert!(request.len() < MAX_PAYLOAD, "oversized metrics request");
        let mut byte = [0];
        assert!(
            read_exact_until(stream, &mut byte, deadline),
            "truncated metrics request"
        );
        request.push(byte[0]);
    }
    assert!(request.starts_with(b"GET /custom-metrics HTTP/1.1\r\n"));
    assert_eq!(
        recalls.load(Ordering::Acquire),
        0,
        "metrics barrier must precede every recall"
    );
    stream
        .set_write_timeout(Some(IO_TIMEOUT))
        .expect("bound metrics writes");
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .expect("send metrics fixture response");
}

fn record(
    listener: TcpListener,
    stop: &AtomicBool,
    scenario: Scenario,
    observations: &Observations,
    timing: &RecallTiming,
) -> Vec<Event> {
    let events = Mutex::new(Vec::new());
    let deadline = Instant::now() + Duration::from_secs(25);
    thread::scope(|scope| {
        let mut connections = 0;
        while let Some(stream) = accept_until(&listener, stop, deadline) {
            connections += 1;
            assert!(connections <= MAX_CONNECTIONS, "too many peer connections");
            let events = &events;
            scope.spawn(move || serve(stream, events, scenario, observations, timing));
        }
    });
    events.into_inner().expect("recording peer events")
}

fn serve(
    mut stream: TcpStream,
    events: &Mutex<Vec<Event>>,
    scenario: Scenario,
    observations: &Observations,
    timing: &RecallTiming,
) {
    let mut deadline = Instant::now() + IO_TIMEOUT;
    stream.set_nonblocking(false).expect("use timed peer reads");
    stream
        .set_write_timeout(Some(IO_TIMEOUT))
        .expect("bound peer writes");
    let mut expected_handshake = Some(Opcode::Hello);
    let mut refused = false;
    let mut ingest_connection = None;
    const ALLOWED: [Opcode; 10] = [
        Opcode::Hello,
        Opcode::Auth,
        Opcode::Bye,
        Opcode::GetCapabilitiesReq,
        Opcode::SchemaGetReq,
        Opcode::SpaceCreateReq,
        Opcode::EncodeReq,
        Opcode::RecallReq,
        Opcode::LlmCredentialGetReq,
        Opcode::LlmCredentialVerifyReq,
    ];
    for _ in 0..MAX_FRAMES {
        let Some(frame) = read_frame(&mut stream, deadline) else {
            assert!(
                expected_handshake.is_none(),
                "connection closed during fixture handshake"
            );
            return;
        };
        let opcode = ALLOWED
            .into_iter()
            .find(|opcode| opcode.as_u16() == frame.opcode)
            .unwrap_or_else(|| panic!("unexpected wire opcode {:#06x}", frame.opcode));
        match expected_handshake {
            Some(expected) => assert_eq!(opcode, expected, "fixture handshake order"),
            None => assert!(!matches!(opcode, Opcode::Hello | Opcode::Auth)),
        }
        assert!(!refused || opcode == Opcode::Bye, "request after refusal");

        if opcode == Opcode::EncodeReq && ingest_connection.is_none() {
            ingest_connection = Some(observations.ingest_byes.record_encode());
            deadline = Instant::now() + Duration::from_secs(25);
        }

        let carries_envelope = !matches!(opcode, Opcode::Hello | Opcode::Auth | Opcode::Bye);
        let payload = frame.payload.as_slice();
        let body = if carries_envelope {
            let (_, consumed) =
                from_cbor_prefix::<CallOptions>(payload).expect("decode fixture request envelope");
            &payload[consumed..]
        } else {
            payload
        };
        let identity = match opcode {
            _ if matches!(scenario, Scenario::Direct) => None,
            Opcode::GetCapabilitiesReq => {
                Some(delegation(body, permissions::ENCODE | permissions::RECALL))
            }
            Opcode::SchemaGetReq | Opcode::RecallReq => Some(delegation(body, permissions::RECALL)),
            Opcode::SpaceCreateReq | Opcode::EncodeReq => {
                Some(delegation(body, permissions::ENCODE))
            }
            _ => None,
        };
        let expected_wait = match scenario {
            Scenario::WriteEvidence(wait) => Some(wait),
            Scenario::AckWithoutPending => Some(WaitMode::Ack),
            _ => None,
        };
        let wait = match (opcode, expected_wait) {
            (Opcode::EncodeReq, Some(expected)) => {
                let (request, _): (EncodeRequest, _) =
                    from_cbor_prefix(body).expect("decode fixture ENCODE wait");
                assert_eq!(request.wait, expected, "fixture ENCODE wait");
                Some(request.wait)
            }
            _ => None,
        };
        let reply = match opcode {
            Opcode::Hello => {
                expected_handshake = Some(Opcode::Auth);
                (
                    Opcode::Welcome,
                    0,
                    include_bytes!("../../../../brain-sdk/conformance/corpus/resp_welcome.bin")
                        .to_vec(),
                )
            }
            Opcode::Auth => {
                expected_handshake = None;
                let auth: AuthPayload = decode(body);
                assert!(
                    matches!(auth.credentials, AuthCredentials::Token(token) if token.as_slice() == TOKEN.as_bytes()),
                    "peer expected the synthetic data token"
                );
                let mut principal: AuthOkPayload = decode(include_bytes!(
                    "../../../../brain-sdk/conformance/corpus/resp_auth_ok_act_as.bin"
                ));
                if matches!(scenario, Scenario::IdentityMismatch) {
                    principal.namespace = "other".to_owned();
                    refused = true;
                }
                (Opcode::AuthOk, 0, to_cbor_bytes(&principal))
            }
            Opcode::GetCapabilitiesReq if matches!(scenario, Scenario::DelegationDenied) => {
                refusal(ErrorCodeWire::ActAsDenied, ErrorCategoryWire::Authorization)
            }
            Opcode::GetCapabilitiesReq => (
                Opcode::GetCapabilitiesResp,
                FLAG_EOS,
                include_bytes!(
                    "../../../../brain-sdk/conformance/corpus/resp_get_capabilities.bin"
                )
                .to_vec(),
            ),
            Opcode::SchemaGetReq if matches!(scenario, Scenario::SchemaMissing) => {
                let request: SchemaGetRequest = decode(body);
                assert_eq!(request.namespace, "acme");
                assert_eq!(request.version, 0, "request the active schema");
                refusal(ErrorCodeWire::MemoryNotFound, ErrorCategoryWire::NotFound)
            }
            Opcode::LlmCredentialGetReq if matches!(scenario, Scenario::Direct) => (
                Opcode::LlmCredentialGetResp,
                FLAG_EOS,
                include_bytes!(
                    "../../../../brain-sdk/conformance/corpus/resp_llm_credential_get.bin"
                )
                .to_vec(),
            ),
            Opcode::LlmCredentialVerifyReq if matches!(scenario, Scenario::Direct) => {
                let mut response: LlmCredentialVerifyResponse = decode(include_bytes!(
                    "../../../../brain-sdk/conformance/corpus/resp_llm_credential_verify.bin"
                ));
                response.outcome = VerifyOutcome::Ok;
                (
                    Opcode::LlmCredentialVerifyResp,
                    FLAG_EOS,
                    to_cbor_bytes(&response),
                )
            }
            Opcode::SpaceCreateReq if matches!(scenario, Scenario::SpaceCreateDenied) => refusal(
                ErrorCodeWire::PermissionDenied,
                ErrorCategoryWire::Authorization,
            ),
            Opcode::SpaceCreateReq => (
                Opcode::SpaceCreateResp,
                FLAG_EOS,
                to_cbor_bytes(&SpaceCreateResponse {
                    space: identity
                        .as_ref()
                        .expect("delegated SPACE_CREATE")
                        .space
                        .clone(),
                    created: !matches!(scenario, Scenario::SpaceAlreadyExists),
                    created_at_unix_nanos: 1,
                    last_active_unix_nanos: 1,
                    memory_count: 0,
                    session_count: 0,
                }),
            ),
            Opcode::EncodeReq if matches!(scenario, Scenario::CredentialMissing) => refusal(
                ErrorCodeWire::LlmCredentialMissing,
                ErrorCategoryWire::Conflict,
            ),
            Opcode::EncodeReq
                if matches!(
                    scenario,
                    Scenario::Normal | Scenario::Direct | Scenario::SpaceAlreadyExists
                ) || wait.is_some() =>
            {
                let mut response: EncodeResponse = decode(include_bytes!(
                    "../../../../brain-sdk/conformance/corpus/resp_encode.bin"
                ));
                response.pending_stages.clear();
                match wait {
                    Some(WaitMode::Ack) => {
                        if matches!(scenario, Scenario::WriteEvidence(_)) {
                            response.pending_stages.push(StageKind::Extractor);
                        }
                        response.trace = None;
                    }
                    Some(WaitMode::Derived) => {
                        let traced: EncodeResponse = decode(include_bytes!(
                            "../../../../brain-sdk/conformance/corpus/resp_encode_trace.bin"
                        ));
                        let mut trace = traced.trace.expect("fixture derived trace");
                        trace
                            .stages
                            .retain(|stage| stage.status == EncodeTraceStageStatus::Ok);
                        response.trace = Some(trace);
                    }
                    None => {}
                }
                response.has_active_schema = false;
                (Opcode::EncodeResp, FLAG_EOS, to_cbor_bytes(&response))
            }
            Opcode::RecallReq
                if matches!(
                    scenario,
                    Scenario::Normal | Scenario::Direct | Scenario::SpaceAlreadyExists
                ) || expected_wait.is_some() =>
            {
                let empty = &include_bytes!(
                    "../../../../brain-sdk/conformance/corpus/frame_recall_eos.bin"
                )[HEADER_SIZE..];
                let payload = if matches!(
                    (scenario, timing),
                    (Scenario::Direct, RecallTiming::Gate { .. })
                ) {
                    let request: RecallRequest = decode(body);
                    if request.cue_text == Q1_ORACLE_CUE {
                        q1_oracle_reply(empty)
                    } else {
                        empty.to_vec()
                    }
                } else {
                    empty.to_vec()
                };
                (Opcode::RecallResp, FLAG_EOS, payload)
            }
            Opcode::Bye => {
                if let Some(index) = ingest_connection {
                    observations
                        .ingest_byes
                        .record_bye(index, observations.scrapes.load(Ordering::Acquire));
                }
                return;
            }
            _ => panic!("unexpected {opcode:?} for recording peer scenario"),
        };
        refused |= reply.0 == Opcode::Error;
        events.lock().expect("recording peer events").push(Event {
            opcode,
            identity,
            accepted_write: reply.0 == Opcode::EncodeResp,
            wait,
        });
        if opcode == Opcode::RecallReq {
            if !timing.before_reply(body) {
                return;
            }
            if !matches!(timing, RecallTiming::Immediate) {
                deadline = Instant::now() + IO_TIMEOUT;
            }
            observations.recalls.fetch_add(1, Ordering::Release);
        }
        let (reply_opcode, flags, body) = reply;
        let payload = if carries_envelope {
            enveloped_reply(opcode, reply_opcode, body)
        } else {
            body
        };
        let reply = Frame::new(reply_opcode.as_u16(), flags, frame.stream_id, payload);
        stream
            .write_all(&reply.encode().expect("encode fixture frame"))
            .expect("send fixture response");
    }
    panic!("peer connection exceeded its frame budget");
}

fn q1_oracle_reply(empty: &[u8]) -> Vec<u8> {
    let mut response: RecallResponseFrame = decode(empty);
    response.memories.push(MemoryResult {
        memory_id: 1,
        text: Q1_ORACLE_MEMORY.to_owned(),
        similarity_score: 0.875,
        confidence: 0.75,
        salience: 0.5,
        kind: MemoryKindWire::Semantic,
        space_id: [1; 16],
        session_id: 0,
        created_at_unix_nanos: 1,
        last_accessed_at_unix_nanos: 1,
        edges: None,
        contributing_retrievers: vec![],
        fused_score: 0.625,
        rerank_score: None,
        salience_initial: 0.5,
        access_count: 0,
        lsn: 1,
        flags: 0,
        consolidated_at_unix_nanos: None,
        occurred_at_unix_nanos: None,
        edges_out_count: 0,
        edges_in_count: 0,
        graph: None,
    });
    response.cumulative_count = 1;
    to_cbor_bytes(&response)
}

#[derive(Deserialize)]
struct DelegatedRequest {
    act_as: ActAs,
}

fn delegation(body: &[u8], grant: u32) -> ActAs {
    let request: DelegatedRequest =
        from_cbor_bytes(body).expect("decode delegated fixture request");
    assert_eq!(request.act_as.namespace, "acme");
    assert_eq!(request.act_as.grant, grant);
    assert!(
        !request.act_as.space.is_empty(),
        "missing delegated selector"
    );
    request.act_as
}

fn enveloped_reply(opcode: Opcode, reply_opcode: Opcode, body: Vec<u8>) -> Vec<u8> {
    let id = ServerRequestId(uuid::Uuid::now_v7().as_u128());
    let outcome = if reply_opcode == Opcode::Error {
        let error: ErrorResponse = decode(&body);
        ReceiptOutcome::Refused {
            code: error.code as u16,
        }
    } else {
        ReceiptOutcome::Ok
    };
    let mut payload = to_cbor_bytes(&ResponseEnvelope {
        server_request_id: id,
        receipt: Receipt {
            op: opcode.as_u16(),
            namespace: None,
            space: None,
            server_request_id: id,
            replayed: false,
            stages_us: BTreeMap::new(),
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
        trace_id: None,
    });
    payload.extend(body);
    payload
}

fn refusal(code: ErrorCodeWire, category: ErrorCategoryWire) -> (Opcode, u8, Vec<u8>) {
    let payload = to_cbor_bytes(&ErrorResponse {
        code,
        category,
        message: "fixture refusal".to_owned(),
        details: None,
        retry_after_ms: None,
    });
    (Opcode::Error, FLAG_EOS, payload)
}

fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> T {
    from_cbor_bytes(bytes).unwrap_or_else(|_| panic!("invalid fixture CBOR"))
}

fn read_frame(stream: &mut TcpStream, deadline: Instant) -> Option<Frame> {
    let mut header = [0; HEADER_SIZE];
    if !read_exact_until(stream, &mut header, deadline) {
        return None;
    }
    let [a, b, c] = header[OFF_PAYLOAD_LEN..OFF_PAYLOAD_LEN + 3]
        .try_into()
        .expect("wire length field");
    let size = u32::from_be_bytes([0, a, b, c]) as usize;
    assert!(size <= MAX_PAYLOAD, "oversized fixture request");
    let mut bytes = Vec::from(header);
    bytes.resize(HEADER_SIZE + size, 0);
    assert!(
        read_exact_until(stream, &mut bytes[HEADER_SIZE..], deadline),
        "fixture request is missing its payload"
    );
    Some(Frame::decode(&bytes).expect("validate fixture frame").0)
}

fn read_exact_until(stream: &mut TcpStream, mut bytes: &mut [u8], deadline: Instant) -> bool {
    let initial = bytes.len();
    while !bytes.is_empty() {
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(!remaining.is_zero(), "recording peer read deadline");
        stream
            .set_read_timeout(Some(remaining))
            .expect("bound peer reads");
        match stream.read(bytes) {
            Ok(0) if bytes.len() == initial => return false,
            Ok(0) => panic!("truncated fixture frame"),
            Ok(count) => bytes = &mut bytes[count..],
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => panic!("recording peer read failed: {error}"),
        }
    }
    true
}
