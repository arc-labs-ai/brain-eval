use std::io::{self, Read, Write};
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
    ErrorCategoryWire, ErrorCodeWire, ErrorResponse, EventType, Known, LaggedEvent, LifecycleEvent,
    LifecycleFailureCause, LifecycleObligation, LifecycleStage, LifecycleState, LiveLaggedEvent,
    MemoryKindWire, MemoryLifecycleWire, MemoryListResponseFrame, MemoryPipelineWire, MemoryResult,
    RecallRequest, RecallResponseFrame, SchemaGetRequest, SchemaRederivationState,
    SchemaRederivationStatus, SpaceCreateResponse, SpaceDeleteResponse, SpaceStatusFailure,
    SpaceStatusResponse, StageKind, SubscribeRequest, SubscriptionCursor, SubscriptionEvent,
    SubscriptionJournalEvent, UnknownReason, UnsubscribeRequest, UnsubscribeResponse, WaitMode,
};
use brain_db_sdk::wire::{Frame, Opcode};
use brain_db_sdk::{Receipt, RequestEnvelope, ResponseEnvelope, ServerRequestId};
use serde::Deserialize;

use super::TOKEN;

pub const Q1_ORACLE_CUE: &str = "Color 1 is blue.";
pub const Q1_ORACLE_MEMORY: &str = "q1 oracle-only fixture memory";

const IO_TIMEOUT: Duration = Duration::from_secs(18);
const MAX_CONNECTIONS: usize = 16;
const MAX_SCRAPES: usize = 64;
const MAX_FRAMES: usize = 10;
/// Writes the slow-settlement fixture acknowledges before settling any.
const SLOW_WRITES: u64 = 6;
pub const WRITE_LSN: u64 = 1;
const MAX_PAYLOAD: usize = 8192;

#[derive(Clone, Copy)]
pub enum Scenario {
    IdentityMismatch,
    DelegationDenied,
    SchemaMissing,
    CredentialMissing,
    Normal,
    FirstRecallRefused,
    OracleArm,
    Existing,
    PendingThenSettled,
    ReplayWatermarkAdvances,
    SettlementDeadline,
    SettlementDenied,
    FailedPendingAck,
    FailedAckWithoutPending,
    EncodeRefused,
    StageAck,
    StageAckLagged,
    /// A `live_lagged` notice (lost live business events) precedes the
    /// write's lifecycle events on the one subscription.
    StageAckLiveLagged,
    StageAckFailed,
    /// The lifecycle stream ends after the first ACK; events arrive only on
    /// the subscription that replaces it.
    StageAckClosed,
    /// The lifecycle stream stays open and silent and the space never settles.
    StageAckStalled,
    SlidingWindow {
        stuck: bool,
    },
    /// Six writes settle one by one, 400 ms apart, after the sixth ACK.
    SlowSettlement,
    /// Writes stay unsettled, with no lifecycle event, until the next space
    /// status read, which settles every acknowledged write and reports
    /// this processing-lag budget.
    Backlog {
        lag_budget: u64,
    },
    AckWithoutPending,
}

impl Scenario {
    fn streams_lifecycle(self) -> bool {
        matches!(
            self,
            Self::StageAck
                | Self::StageAckLagged
                | Self::StageAckLiveLagged
                | Self::StageAckFailed
                | Self::StageAckClosed
                | Self::StageAckStalled
                | Self::SlidingWindow { .. }
                | Self::SlowSettlement
                | Self::Backlog { .. }
        )
    }
}

#[derive(Debug)]
pub struct Event {
    opcode: Opcode,
    identity: Option<ActAs>,
    settled_through_lsn: Option<u64>,
    accepted_write: bool,
    encode: Option<EncodeRequest>,
}

impl Event {
    pub fn opcode(&self) -> Opcode {
        self.opcode
    }

    pub fn identity(&self) -> &ActAs {
        self.identity.as_ref().expect("delegated fixture request")
    }

    pub fn settled_through_lsn(&self) -> Option<u64> {
        self.settled_through_lsn
    }

    pub fn wait(&self) -> Option<WaitMode> {
        self.encode().map(|request| request.wait)
    }

    pub fn encode(&self) -> Option<&EncodeRequest> {
        self.encode.as_ref()
    }

    pub fn accepted_write(&self) -> bool {
        self.accepted_write
    }
}

pub struct Peer {
    worker: Worker<Vec<Event>>,
    recalls: Arc<AtomicUsize>,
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
        let recalls = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&recalls);
        let worker = Worker::start(move |listener, stop| {
            record(listener, stop, scenario, &observed, &timing)
        });
        Self { worker, recalls }
    }

    pub fn endpoint(&self) -> SocketAddr {
        self.worker.endpoint
    }

    pub fn finish(self) -> Vec<Event> {
        self.worker.finish()
    }

    pub fn metrics(&self, body: &'static str, expected_recalls: Option<usize>) -> MetricsPeer {
        self.serve_metrics(body, expected_recalls, expected_recalls.is_some())
    }

    pub fn diagnostic_metrics(&self, body: &'static str) -> MetricsPeer {
        self.serve_metrics(body, None, true)
    }

    fn serve_metrics(
        &self,
        body: &'static str,
        expected_recalls: Option<usize>,
        custom_path: bool,
    ) -> MetricsPeer {
        let recalls = Arc::clone(&self.recalls);
        MetricsPeer(Worker::start(move |listener, stop| {
            let mut scrapes = 0;
            let deadline = Instant::now() + Duration::from_secs(25);
            while let Some(mut stream) = accept_until(&listener, stop, deadline) {
                scrapes += 1;
                assert!(scrapes <= MAX_SCRAPES, "too many fixture scrapes");
                serve_metrics(&mut stream, &recalls, expected_recalls, custom_path, body);
            }
            scrapes
        }))
    }
}

pub struct MetricsPeer(Worker<usize>);

impl MetricsPeer {
    pub fn url(&self) -> String {
        format!("http://{}/custom-metrics", self.0.endpoint)
    }

    pub fn finish(self) {
        assert!(self.0.finish() > 0, "missing configured metrics scrape");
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

fn serve_metrics(
    stream: &mut TcpStream,
    recalls: &AtomicUsize,
    expected_recalls: Option<usize>,
    custom_path: bool,
    body: &str,
) {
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
    let expected_request = if custom_path {
        b"GET /custom-metrics HTTP/1.1\r\n".as_slice()
    } else {
        b"GET /metrics HTTP/1.1\r\n".as_slice()
    };
    assert!(request.starts_with(expected_request));
    if let Some(expected_recalls) = expected_recalls {
        assert_eq!(
            recalls.load(Ordering::Acquire),
            expected_recalls,
            "recall count at metrics scrape"
        );
    }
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
    recalls: &AtomicUsize,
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
            scope.spawn(move || serve(stream, events, scenario, recalls, timing));
        }
    });
    events.into_inner().expect("recording peer events")
}

fn serve(
    mut stream: TcpStream,
    events: &Mutex<Vec<Event>>,
    scenario: Scenario,
    recalls: &AtomicUsize,
    timing: &RecallTiming,
) {
    let mut deadline = Instant::now() + IO_TIMEOUT;
    stream.set_nonblocking(false).expect("use timed peer reads");
    stream
        .set_write_timeout(Some(IO_TIMEOUT))
        .expect("bound peer writes");
    let mut expected_handshake = Some(Opcode::Hello);
    let mut refused = false;
    let mut subscription = None;
    let mut status_polls = 0;
    let mut stream_ended = false;
    let mut slow_settled = 0u64;
    let mut writes = 0;
    let mut journal_position = 0;
    let mut settled_through_lsn = None;
    const ALLOWED: [Opcode; 13] = [
        Opcode::Hello,
        Opcode::Auth,
        Opcode::Bye,
        Opcode::GetCapabilitiesReq,
        Opcode::SchemaGetReq,
        Opcode::SpaceCreateReq,
        Opcode::SpaceDeleteReq,
        Opcode::SubscribeReq,
        Opcode::UnsubscribeReq,
        Opcode::EncodeReq,
        Opcode::RecallReq,
        Opcode::SpaceStatusReq,
        Opcode::MemoryListReq,
    ];
    let frame_budget = MAX_FRAMES
        + match scenario {
            Scenario::StageAckLagged | Scenario::StageAckClosed => 2,
            Scenario::StageAckStalled | Scenario::SettlementDeadline => 64,
            Scenario::SlidingWindow { .. } => 5,
            Scenario::SlowSettlement => 16,
            Scenario::Existing => 16,
            Scenario::Backlog { .. } => 512,
            _ => 0,
        };
    for _ in 0..frame_budget {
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

        let body = match opcode {
            Opcode::Hello | Opcode::Auth | Opcode::Bye => frame.payload.as_slice(),
            _ => {
                let (_, consumed) = from_cbor_prefix::<RequestEnvelope>(&frame.payload)
                    .expect("decode fixture request envelope");
                &frame.payload[consumed..]
            }
        };
        let identity = match opcode {
            Opcode::GetCapabilitiesReq => {
                Some(delegation(body, permissions::ENCODE | permissions::RECALL))
            }
            Opcode::SchemaGetReq
            | Opcode::RecallReq
            | Opcode::SubscribeReq
            | Opcode::SpaceStatusReq
            | Opcode::MemoryListReq => Some(delegation(body, permissions::RECALL)),
            Opcode::SpaceCreateReq | Opcode::EncodeReq => {
                Some(delegation(body, permissions::ENCODE))
            }
            Opcode::SpaceDeleteReq => Some(delegation(body, permissions::FORGET)),
            _ => None,
        };
        let encode = if opcode == Opcode::EncodeReq {
            let request: EncodeRequest = decode(body);
            assert_eq!(request.wait, WaitMode::Ack);
            let observed = events.lock().expect("recording peer events");
            let write_scope = identity
                .as_ref()
                .map(|actor| (&actor.namespace, &actor.space));
            // A run writes only into a space it created, or into the
            // existing space it was given, which it never creates.
            assert!(
                matches!(scenario, Scenario::Existing)
                    || observed.iter().any(|event| {
                        event.opcode == Opcode::SpaceCreateReq
                            && event
                                .identity
                                .as_ref()
                                .map(|actor| (&actor.namespace, &actor.space))
                                == write_scope
                    })
            );
            Some(request)
        } else {
            None
        };
        let mut resumed = false;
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
                response_body(include_bytes!(
                    "../../../../brain-sdk/conformance/corpus/resp_get_capabilities.bin"
                ))
                .to_vec(),
            ),
            Opcode::SchemaGetReq if matches!(scenario, Scenario::SchemaMissing) => {
                let request: SchemaGetRequest = decode(body);
                assert_eq!(request.namespace, "acme");
                assert_eq!(request.version, 0, "request the active schema");
                refusal(ErrorCodeWire::MemoryNotFound, ErrorCategoryWire::NotFound)
            }
            Opcode::SubscribeReq if scenario.streams_lifecycle() => {
                let request: SubscribeRequest = decode(body);
                if let Some(cursor) = request.from_cursor {
                    assert!(matches!(scenario, Scenario::StageAckLagged));
                    assert_eq!(cursor, fixture_cursor(1));
                    resumed = true;
                }
                if stream_ended {
                    assert!(matches!(scenario, Scenario::StageAckClosed));
                    assert_eq!(request.from_cursor, None, "no event preceded the end");
                    resumed = true;
                }
                assert!(subscription.replace(frame.stream_id).is_none());
                (Opcode::SubscribeEvent, 0, Vec::new())
            }
            Opcode::UnsubscribeReq if scenario.streams_lifecycle() => {
                let request: UnsubscribeRequest = decode(body);
                assert_eq!(subscription.take(), Some(request.target_stream_id));
                let response = UnsubscribeResponse {
                    target_stream_id: request.target_stream_id,
                    final_cursor: None,
                };
                (Opcode::UnsubscribeResp, FLAG_EOS, to_cbor_bytes(&response))
            }
            Opcode::SpaceDeleteReq => {
                let existed = events
                    .lock()
                    .expect("recording peer events")
                    .iter()
                    .any(|event| {
                        event.opcode == Opcode::SpaceCreateReq && event.identity == identity
                    });
                let space = identity
                    .as_ref()
                    .map_or("direct", |scope| scope.space.as_str());
                let response = SpaceDeleteResponse {
                    space: space.to_owned(),
                    existed,
                    memories_forgotten: 0,
                };
                (Opcode::SpaceDeleteResp, FLAG_EOS, to_cbor_bytes(&response))
            }
            Opcode::SpaceCreateReq => {
                let created = !events
                    .lock()
                    .expect("recording peer events")
                    .iter()
                    .any(|event| {
                        event.opcode == Opcode::SpaceCreateReq && event.identity == identity
                    });
                let space = identity
                    .as_ref()
                    .map_or("direct", |scope| scope.space.as_str());
                let response = SpaceCreateResponse {
                    space: space.to_owned(),
                    created,
                    created_at_unix_nanos: 1,
                    last_active_unix_nanos: 1,
                    memory_count: 0,
                    session_count: 0,
                };
                (Opcode::SpaceCreateResp, FLAG_EOS, to_cbor_bytes(&response))
            }
            Opcode::EncodeReq if matches!(scenario, Scenario::EncodeRefused) => refusal(
                ErrorCodeWire::InvalidArgument,
                ErrorCategoryWire::Validation,
            ),
            Opcode::EncodeReq if matches!(scenario, Scenario::CredentialMissing) => refusal(
                ErrorCodeWire::LlmCredentialMissing,
                ErrorCategoryWire::Conflict,
            ),
            Opcode::EncodeReq
                if matches!(
                    scenario,
                    Scenario::Normal
                        | Scenario::FirstRecallRefused
                        | Scenario::OracleArm
                        | Scenario::Existing
                ) || encode.is_some() =>
            {
                let mut response: EncodeResponse = decode(response_body(include_bytes!(
                    "../../../../brain-sdk/conformance/corpus/resp_encode.bin"
                )));
                writes += 1;
                response.lsn = if matches!(
                    scenario,
                    Scenario::SlidingWindow { .. }
                        | Scenario::SlowSettlement
                        | Scenario::Backlog { .. }
                ) {
                    response.memory_id = u128::from(writes);
                    writes
                } else {
                    WRITE_LSN
                };
                response.pending_stages.clear();
                if matches!(scenario, Scenario::FailedPendingAck) || scenario.streams_lifecycle() {
                    response.pending_stages.push(StageKind::Extractor);
                }
                response.trace = None;
                response.has_active_schema = false;
                (Opcode::EncodeResp, FLAG_EOS, to_cbor_bytes(&response))
            }
            Opcode::SpaceStatusReq if matches!(scenario, Scenario::SettlementDenied) => refusal(
                ErrorCodeWire::PermissionDenied,
                ErrorCategoryWire::Authorization,
            ),
            Opcode::SpaceStatusReq => {
                status_polls += 1;
                let cause = match scenario {
                    Scenario::FailedPendingAck | Scenario::StageAckFailed => {
                        Some(LifecycleFailureCause::RetryExhausted)
                    }
                    Scenario::FailedAckWithoutPending => {
                        Some(LifecycleFailureCause::PermanentProviderFailure)
                    }
                    _ => None,
                };
                let failure = cause.map(|cause| SpaceStatusFailure {
                    write_lsn: WRITE_LSN,
                    member: 0,
                    stage: LifecycleStage::Extraction,
                    cause,
                    at_unix_nanos: None,
                    memory_id: None,
                });
                let pending = match scenario {
                    Scenario::PendingThenSettled
                    | Scenario::FailedPendingAck
                    | Scenario::SlidingWindow { stuck: false } => status_polls <= 2,
                    Scenario::ReplayWatermarkAdvances
                    | Scenario::SettlementDeadline
                    | Scenario::StageAckStalled => true,
                    Scenario::SlowSettlement => writes != 0 && slow_settled < SLOW_WRITES,
                    _ => false,
                };
                // A terminal failure settles its write: only pending work
                // holds the watermark.
                let accepted = match scenario {
                    Scenario::SlidingWindow { .. } => 4,
                    Scenario::SlowSettlement => SLOW_WRITES,
                    Scenario::Backlog { .. } => writes,
                    Scenario::ReplayWatermarkAdvances if status_polls > 1 => WRITE_LSN + 1,
                    _ => WRITE_LSN,
                };
                let settled_lsn = match scenario {
                    Scenario::ReplayWatermarkAdvances if status_polls > 1 => WRITE_LSN,
                    _ if pending => 0,
                    _ => accepted,
                };
                let response = SpaceStatusResponse {
                    accepted_write_lsn: accepted,
                    settled_through_lsn: settled_lsn,
                    settled: settled_lsn == accepted,
                    quiescent: settled_lsn == accepted && !pending,
                    embedding_pending: 0,
                    extraction_pending: 0,
                    entity_resolution_pending: 0,
                    statement_indexing_pending: 0,
                    lexical_publication_pending: u64::from(pending),
                    statement_vectors_queued: 0,
                    statement_vectors_in_flight: 0,
                    links_pending: 0,
                    auto_edges_pending: 0,
                    temporal_edges_pending: 0,
                    consolidation_pending: 0,
                    failed_writes: u64::from(failure.is_some()),
                    open_references: 0,
                    ambiguous_references: 0,
                    unkeyed_references: 0,
                    refused_facts: 0,
                    first_failure: failure.clone(),
                    latest_failure: failure,
                    schema_rederivation: SchemaRederivationStatus {
                        schema_generation_id: [1; 32],
                        state: SchemaRederivationState::Idle,
                        scan_complete: true,
                        examined: 0,
                        replaced: 0,
                        skipped: 0,
                        pending: 0,
                        failed: 0,
                    },
                    processing_lag: u64::from(pending),
                    processing_lag_budget: match scenario {
                        Scenario::Backlog { lag_budget } => lag_budget,
                        _ => 1024,
                    },
                };
                settled_through_lsn = Some(response.settled_through_lsn);
                (Opcode::SpaceStatusResp, FLAG_EOS, to_cbor_bytes(&response))
            }
            Opcode::RecallReq
                if matches!(scenario, Scenario::FirstRecallRefused)
                    && recalls.load(Ordering::Acquire) == 0 =>
            {
                refusal(ErrorCodeWire::Internal, ErrorCategoryWire::Internal)
            }
            Opcode::RecallReq
                if matches!(
                    scenario,
                    Scenario::Normal
                        | Scenario::FirstRecallRefused
                        | Scenario::OracleArm
                        | Scenario::Existing
                ) || matches!(
                    scenario,
                    Scenario::PendingThenSettled
                        | Scenario::ReplayWatermarkAdvances
                        | Scenario::SettlementDeadline
                        | Scenario::SettlementDenied
                        | Scenario::AckWithoutPending
                        | Scenario::FailedPendingAck
                        | Scenario::FailedAckWithoutPending
                        | Scenario::SlidingWindow { .. }
                        | Scenario::SlowSettlement
                ) =>
            {
                let empty = response_body(
                    include_bytes!("../../../../brain-sdk/conformance/corpus/frame_recall_eos.bin")
                        .split_at(HEADER_SIZE)
                        .1,
                );
                let payload = if matches!(
                    (scenario, timing),
                    (Scenario::OracleArm, RecallTiming::Gate { .. })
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
            Opcode::MemoryListReq if matches!(scenario, Scenario::Existing) => {
                let mut page: MemoryListResponseFrame = decode(response_body(include_bytes!(
                    "../../../../brain-sdk/conformance/corpus/resp_memory_list.bin"
                )));
                page.items.clear();
                page.next_cursor.clear();
                (Opcode::MemoryListResp, FLAG_EOS, to_cbor_bytes(&page))
            }
            Opcode::Bye => return,
            _ => panic!("unexpected {opcode:?} for recording peer scenario"),
        };
        refused |= reply.0 == Opcode::Error;
        events.lock().expect("recording peer events").push(Event {
            opcode,
            identity,
            settled_through_lsn: settled_through_lsn.take(),
            accepted_write: reply.0 == Opcode::EncodeResp,
            encode,
        });
        if opcode == Opcode::RecallReq {
            if !timing.before_reply(body) {
                return;
            }
            if !matches!(timing, RecallTiming::Immediate) {
                deadline = Instant::now() + IO_TIMEOUT;
            }
            recalls.fetch_add(1, Ordering::Release);
        }
        let (response_opcode, flags, body) = reply;
        let payload = match opcode {
            Opcode::Hello | Opcode::Auth => body,
            _ => {
                let outcome = if response_opcode == Opcode::Error {
                    let error: ErrorResponse = decode(&body);
                    ReceiptOutcome::Refused {
                        code: error.code as u16,
                    }
                } else {
                    ReceiptOutcome::Ok
                };
                let mut payload =
                    to_cbor_bytes(&response_envelope(opcode, frame.stream_id, outcome));
                payload.extend(body);
                payload
            }
        };
        let reply = Frame::new(response_opcode.as_u16(), flags, frame.stream_id, payload);
        stream
            .write_all(&reply.encode().expect("encode fixture frame"))
            .expect("send fixture response");
        if let Scenario::SlidingWindow { stuck } = scenario {
            if response_opcode == Opcode::EncodeResp {
                let terminals: &[u64] = match writes {
                    1 => &[],
                    2 => &[2],
                    3 => &[3],
                    4 if stuck => &[4],
                    4 => &[1, 4],
                    _ => panic!("unexpected write outside sliding-window fixture"),
                };
                for &write_lsn in terminals {
                    if !stuck && matches!(write_lsn, 2 | 4) {
                        assert_no_request_before_terminal(&stream);
                    }
                    journal_position += 1;
                    send_journal(
                        &mut stream,
                        subscription.expect("subscribe before encode"),
                        SubscriptionJournalEvent::Lifecycle(LifecycleEvent {
                            cursor: fixture_cursor(journal_position),
                            memory_id: None,
                            write_lsn,
                            member: 0,
                            attempt: 0,
                            state: LifecycleState::Settled,
                        }),
                    );
                }
            }
            continue;
        }
        if matches!(scenario, Scenario::SlowSettlement) {
            if response_opcode == Opcode::EncodeResp && writes == SLOW_WRITES {
                for write_lsn in 1..=SLOW_WRITES {
                    thread::sleep(Duration::from_millis(400));
                    journal_position += 1;
                    send_journal(
                        &mut stream,
                        subscription.expect("subscribe before encode"),
                        SubscriptionJournalEvent::Lifecycle(LifecycleEvent {
                            cursor: fixture_cursor(journal_position),
                            memory_id: None,
                            write_lsn,
                            member: 0,
                            attempt: 0,
                            state: LifecycleState::Settled,
                        }),
                    );
                    slow_settled += 1;
                }
            }
            continue;
        }
        if matches!(
            scenario,
            Scenario::StageAckStalled | Scenario::Backlog { .. }
        ) {
            continue;
        }
        if matches!(scenario, Scenario::StageAckClosed)
            && response_opcode == Opcode::EncodeResp
            && !stream_ended
        {
            let stream_id = subscription.take().expect("subscribe before encode");
            let end = Frame::new(
                Opcode::SubscribeEvent.as_u16(),
                FLAG_EOS,
                stream_id,
                Vec::new(),
            );
            stream
                .write_all(&end.encode().expect("encode stream end"))
                .expect("end fixture subscription");
            stream_ended = true;
            continue;
        }
        if scenario.streams_lifecycle() && (response_opcode == Opcode::EncodeResp || resumed) {
            let stream_id = subscription.expect("subscribe before encode");
            if matches!(scenario, Scenario::StageAckLagged) && !resumed {
                send_journal(
                    &mut stream,
                    stream_id,
                    SubscriptionJournalEvent::Lagged(LaggedEvent {
                        cursor: fixture_cursor(1),
                        first_missed: 1,
                        last_missed: 1,
                    }),
                );
                continue;
            }
            if matches!(scenario, Scenario::StageAckLiveLagged) {
                send_journal(
                    &mut stream,
                    stream_id,
                    SubscriptionJournalEvent::LiveLagged(LiveLaggedEvent {
                        cursor: fixture_cursor(1),
                        missed: 3,
                    }),
                );
            }
            let obligation = LifecycleObligation {
                stage: LifecycleStage::Extraction,
                item: [0; 16],
                token: 1,
            };
            let terminal = if matches!(scenario, Scenario::StageAckFailed) {
                LifecycleState::Failed {
                    stage: LifecycleStage::Extraction,
                    cause: LifecycleFailureCause::RetryExhausted,
                }
            } else {
                LifecycleState::Settled
            };
            let stage_result = if matches!(terminal, LifecycleState::Settled) {
                vec![
                    LifecycleState::Started { obligation },
                    LifecycleState::Completed {
                        obligation,
                        count: 1,
                        extracted: None,
                    },
                    terminal,
                ]
            } else {
                vec![LifecycleState::Started { obligation }, terminal]
            };
            for (index, state) in stage_result.into_iter().enumerate() {
                send_journal(
                    &mut stream,
                    stream_id,
                    SubscriptionJournalEvent::Lifecycle(LifecycleEvent {
                        cursor: fixture_cursor(index as u64 + 2),
                        memory_id: None,
                        write_lsn: WRITE_LSN,
                        member: 0,
                        attempt: 0,
                        state,
                    }),
                );
            }
        }
    }
    panic!("peer connection exceeded its frame budget");
}

fn assert_no_request_before_terminal(stream: &TcpStream) {
    stream
        .set_read_timeout(Some(Duration::from_millis(150)))
        .unwrap();
    let result = stream.peek(&mut [0]);
    assert!(
        result.is_err_and(|error| matches!(
            error.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
        )),
        "client sent another request before a window slot or final settlement became available"
    );
}

fn fixture_cursor(position: u64) -> SubscriptionCursor {
    SubscriptionCursor {
        generation: [0; 16],
        position,
    }
}

fn send_journal(stream: &mut TcpStream, stream_id: u32, journal: SubscriptionJournalEvent) {
    let event = SubscriptionEvent {
        event_type: match journal {
            SubscriptionJournalEvent::Lifecycle(_) => EventType::Lifecycle,
            SubscriptionJournalEvent::Lagged(_) | SubscriptionJournalEvent::LiveLagged(_) => {
                EventType::Lagged
            }
            SubscriptionJournalEvent::Superseded(_) => EventType::Superseded,
            SubscriptionJournalEvent::Forgotten(_) => EventType::Forgotten,
            SubscriptionJournalEvent::Restored(_) => EventType::Restored,
        },
        memory_id: None,
        session_id: 0,
        text: String::new(),
        kind: MemoryKindWire::Episodic,
        salience: 0.0,
        timestamp_unix_nanos: 0,
        lsn: 0,
        graph_payload: None,
        edge_payload: None,
        journal: Some(Box::new(journal)),
    };
    let frame = Frame::new(
        Opcode::SubscribeEvent.as_u16(),
        0,
        stream_id,
        to_cbor_bytes(&event),
    );
    stream
        .write_all(&frame.encode().expect("encode journal transition"))
        .expect("send journal transition");
}

fn q1_oracle_reply(empty: &[u8]) -> Vec<u8> {
    let mut response: RecallResponseFrame = decode(empty);
    response.memories.push(MemoryResult {
        attachments: Vec::new(),
        speaker: None,
        claims: Default::default(),
        matched_question: None,
        exchange: vec![brain_db_sdk::wire::types::ExchangeMember {
            attachments: Vec::new(),
            memory_id: 1,
            text: Q1_ORACLE_MEMORY.to_owned(),
            created_at: None,
            promoted_assertion: None,
            ingested_at: 1,
            speaker: None,
            matched: true,
        }],
        memory_id: 1,
        text: Q1_ORACLE_MEMORY.to_owned(),
        similarity_score: 0.875,
        confidence: 0.75,
        salience_now: 0.5,
        kind: MemoryKindWire::Semantic,
        space_id: [1; 16],
        session_id: 0,
        ingested_at: 1,
        session_ordinal: None,
        lifecycle: MemoryLifecycleWire::Current,
        counts: Known::Unknown {
            reason: UnknownReason::Unavailable,
        },
        pipeline: MemoryPipelineWire::Settled,
        edges: None,
        contributing_retrievers: vec![],
        fused_score: 0.625,
        rerank_score: None,
        salience_initial: 0.5,
        lsn: 1,
        flags: 0,
        consolidated_at_unix_nanos: None,
        created_at: None,
        promoted_assertion: None,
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
    let (request, _): (DelegatedRequest, _) =
        from_cbor_prefix(body).expect("decode delegated fixture request");
    assert_eq!(request.act_as.namespace, "acme");
    assert_eq!(request.act_as.grant, grant);
    assert!(
        !request.act_as.space.is_empty(),
        "missing delegated selector"
    );
    request.act_as
}

fn response_envelope(opcode: Opcode, stream_id: u32, outcome: ReceiptOutcome) -> ResponseEnvelope {
    let server_request_id = ServerRequestId(u128::from(stream_id));
    ResponseEnvelope {
        server_request_id,
        trace_id: None,
        receipt: Receipt {
            op: opcode.as_u16(),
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

fn response_body(payload: &[u8]) -> &[u8] {
    ResponseEnvelope::decode_prefix(payload)
        .expect("decode SDK corpus response envelope")
        .1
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
        // macOS refuses socket options once the client has closed its side,
        // which a cancelled run does between frames.
        if let Err(error) = stream.set_read_timeout(Some(remaining)) {
            assert!(
                bytes.len() == initial,
                "recording peer lost the connection mid-frame: {error}"
            );
            return false;
        }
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
