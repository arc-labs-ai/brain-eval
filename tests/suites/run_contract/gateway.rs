//! A fake dashboard gateway that answers `GET /v1/whoami` with one fixed
//! identity or status, and records every request it receives.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const IO_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_REQUESTS: usize = 8;
const MAX_HEADER_BYTES: u64 = 8192;

/// What the gateway answers to every whoami request.
#[derive(Clone)]
pub enum Whoami {
    /// HTTP 200 naming this principal, with encode and recall granted.
    Identity {
        namespace: &'static str,
        space: &'static str,
        space_id: &'static str,
    },
    /// This HTTP status with an empty body.
    Status(u16),
}

/// One request the gateway received. It carries the presented key, so it
/// has no `Debug` and a test compares it without printing it.
pub struct Request {
    pub line: String,
    pub bearer: Option<String>,
    pub space: Option<String>,
}

pub struct Gateway {
    url: String,
    stopping: Arc<AtomicBool>,
    worker: Option<JoinHandle<Vec<Request>>>,
}

impl Gateway {
    pub fn start(answer: Whoami) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind fake gateway");
        listener
            .set_nonblocking(true)
            .expect("set bounded gateway accept");
        let url = format!(
            "http://{}",
            listener.local_addr().expect("fake gateway address")
        );
        let stopping = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&stopping);
        let worker = thread::spawn(move || serve(&listener, &stop, &answer));
        Self {
            url,
            stopping,
            worker: Some(worker),
        }
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    /// Stop accepting and return every request received.
    pub fn finish(mut self) -> Vec<Request> {
        self.stopping.store(true, Ordering::Release);
        self.worker
            .take()
            .expect("gateway worker")
            .join()
            .expect("fake gateway failed")
    }
}

impl Drop for Gateway {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let result = worker.join();
            if !thread::panicking() {
                result.expect("fake gateway failed");
            }
        }
    }
}

fn serve(listener: &TcpListener, stop: &AtomicBool, answer: &Whoami) -> Vec<Request> {
    let deadline = Instant::now() + Duration::from_secs(25);
    let mut requests = Vec::new();
    loop {
        assert!(Instant::now() < deadline, "fake gateway accept deadline");
        match listener.accept() {
            Ok((stream, _)) => {
                assert!(requests.len() < MAX_REQUESTS, "too many gateway requests");
                requests.push(answer_one(stream, answer).expect("serve fake whoami"));
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                if stop.load(Ordering::Acquire) {
                    return requests;
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(error) => panic!("fake gateway accept failed: {error}"),
        }
    }
}

fn answer_one(mut stream: TcpStream, answer: &Whoami) -> io::Result<Request> {
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(IO_TIMEOUT))?;
    stream.set_write_timeout(Some(IO_TIMEOUT))?;
    let mut input = BufReader::new(&mut stream).take(MAX_HEADER_BYTES);
    let mut line = String::new();
    input.read_line(&mut line)?;
    let mut request = Request {
        line: line.trim_end().to_owned(),
        bearer: None,
        space: None,
    };
    loop {
        let mut header = String::new();
        assert!(
            input.read_line(&mut header)? > 0,
            "incomplete gateway request headers"
        );
        if header == "\r\n" {
            break;
        }
        let (name, value) = header.split_once(':').expect("gateway header");
        let value = value.trim();
        if name.eq_ignore_ascii_case("authorization") {
            request.bearer = value.strip_prefix("Bearer ").map(str::to_owned);
        } else if name.eq_ignore_ascii_case("x-brain-space") {
            request.space = Some(value.to_owned());
        }
    }
    let (status, body) = match answer {
        Whoami::Identity {
            namespace,
            space,
            space_id,
        } => (
            200,
            serde_json::json!({
                "namespace": namespace,
                "space_id": space_id,
                "space": space,
                "permissions": {"can_encode": true, "can_recall": true, "can_admin": false},
            })
            .to_string(),
        ),
        Whoami::Status(status) => (*status, String::new()),
    };
    write!(
        stream,
        "HTTP/1.1 {status} Fixture\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    Ok(request)
}
