//! Driving one verb: fan out `clients` connections for the window, tally
//! what each achieved, and classify every failure as slowness or a defect.

use std::net::SocketAddr;
use std::time::{Duration, Instant};

use brain_db_sdk::{Auth, BrainClient, BrainError, ClientConfig};

use super::report::{percentile, VerbThroughput};
use super::verbs::{prepare, run_one, TputVerb, WorkerPlan};
use super::ConcurrentConfig;
use crate::blackbox::scale::Targets;

/// Per-request deadline for the load connections — generous, so a slow op
/// on emulated hardware still completes (and counts) rather than tripping
/// the SDK's 30s default and being miscounted.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

/// Measure one verb: run its setup, fan out `clients` workers for the
/// window, then aggregate. Setup failure is recorded in the result (as an
/// error or timeout) rather than aborting the whole run.
pub(super) async fn measure_verb(
    endpoint: SocketAddr,
    token: &str,
    verb: TputVerb,
    cfg: &ConcurrentConfig,
) -> VerbThroughput {
    let setup = match connect(endpoint, token).await {
        Ok(c) => c,
        Err(e) => return verb_setup_failed(verb, cfg.clients, &e),
    };
    let prepared = match prepare(&setup, verb, cfg).await {
        Ok(p) => p,
        Err(e) => {
            let _ = setup.close().await;
            return verb_setup_failed(verb, cfg.clients, &e);
        }
    };
    let _ = setup.close().await;

    let start = Instant::now();
    let deadline = start + cfg.window;

    let mut set = tokio::task::JoinSet::new();
    for w in 0..cfg.clients {
        let plan = prepared.for_worker(w);
        let token = token.to_owned();
        set.spawn(async move { worker_loop(endpoint, token, plan, deadline).await });
    }

    let mut ops = 0u64;
    let mut errors = 0u64;
    let mut timeouts = 0u64;
    let mut lat_ms: Vec<f64> = Vec::new();
    while let Some(joined) = set.join_next().await {
        match joined {
            Ok(stat) => {
                ops += stat.ops;
                errors += stat.errors;
                timeouts += stat.timeouts;
                lat_ms.extend(stat.lat_ms);
            }
            // A panicked worker task counts as a hard failure.
            Err(_) => errors += 1,
        }
    }

    let window_secs = start.elapsed().as_secs_f64();
    let ops_per_sec = if window_secs > 0.0 {
        ops as f64 / window_secs
    } else {
        0.0
    };

    VerbThroughput {
        verb: verb.label(),
        clients: cfg.clients,
        window_secs,
        ops,
        errors,
        timeouts,
        ops_per_sec,
        p50_ms: percentile(&mut lat_ms, 0.50),
        p99_ms: percentile(&mut lat_ms, 0.99),
        target_ops_per_sec: verb.target_ops_per_sec(),
        latency_target: verb.latency_target(&Targets::default()),
    }
}

/// A verb whose setup failed: no ops, with the failure classified as a
/// timeout (slowness) or a real error.
fn verb_setup_failed(verb: TputVerb, clients: usize, e: &BrainError) -> VerbThroughput {
    let (errors, timeouts) = if is_timeout(e) { (0, 1) } else { (1, 0) };
    VerbThroughput {
        verb: verb.label(),
        clients,
        window_secs: 0.0,
        ops: 0,
        errors,
        timeouts,
        ops_per_sec: 0.0,
        p50_ms: 0.0,
        p99_ms: 0.0,
        target_ops_per_sec: verb.target_ops_per_sec(),
        latency_target: verb.latency_target(&Targets::default()),
    }
}

/// Per-worker tally.
#[derive(Default)]
struct WorkerStat {
    ops: u64,
    errors: u64,
    timeouts: u64,
    lat_ms: Vec<f64>,
}

impl WorkerStat {
    fn record_err(&mut self, e: &BrainError) {
        if is_timeout(e) {
            self.timeouts += 1;
        } else {
            self.errors += 1;
        }
    }
}

/// One worker: own connection, hammer the verb until the deadline.
async fn worker_loop(
    endpoint: SocketAddr,
    token: String,
    plan: WorkerPlan,
    deadline: Instant,
) -> WorkerStat {
    let mut stat = WorkerStat::default();
    let client = match connect(endpoint, &token).await {
        Ok(c) => c,
        Err(e) => {
            stat.record_err(&e);
            return stat;
        }
    };

    let mut seq = 0u64;
    while Instant::now() < deadline {
        let t = Instant::now();
        match run_one(&client, &plan, seq).await {
            Ok(()) => {
                stat.ops += 1;
                stat.lat_ms.push(ms(t));
            }
            Err(e) => stat.record_err(&e),
        }
        seq += 1;
    }

    let _ = client.close().await;
    stat
}

/// `true` for a deadline-exceeded error (slowness, not a server defect).
fn is_timeout(e: &BrainError) -> bool {
    matches!(e, BrainError::Timeout(_))
}

/// Connect a fresh client bound to `space_id`, with the generous load
/// request timeout.
async fn connect(endpoint: SocketAddr, token: &str) -> Result<BrainClient, BrainError> {
    let mut config = ClientConfig::new(Auth::Token(token.as_bytes().to_vec()));
    config.request_timeout = Some(REQUEST_TIMEOUT);
    BrainClient::connect_with(endpoint, config).await
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}
