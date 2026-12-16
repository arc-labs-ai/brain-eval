//! Open-loop recall and encode latency during frame reclaim.

use std::fmt::Write as _;
use std::future::Future;
use std::net::{Ipv4Addr, SocketAddr};
use std::time::Duration;

use brain_db_sdk::retry::{with_retry, RetryPolicy};
use brain_db_sdk::wire::types::ErrorCodeWire;
use brain_db_sdk::wire::types::{ExtractionMode, SpaceCreateRequest};
use brain_db_sdk::CallOptions;
use brain_db_sdk::{
    Auth, BrainClient, BrainError, ClientConfig, EncodeBuilder, ForgetBuilder, RecallBuilder,
};
use futures::{future::try_join_all, stream::FuturesUnordered, StreamExt};
use hdrhistogram::Histogram;
use serde::{Deserialize, Serialize};
use tokio::time::{interval_at, sleep_until, timeout, Instant, MissedTickBehavior};
use uuid::Uuid;

use super::LoadGenerator;
use crate::client::admin::AdminClient;
use crate::client::auth::{KeyMinter, MintError};
use crate::client::metrics::{PrometheusMetrics, DEFAULT_METRICS_PORT};

const RUN_NOW: &str = "/v1/workers/frame_reclaim/run-now";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const PREPARE_RETRY: RetryPolicy = RetryPolicy {
    max_attempts: 60,
    base_delay: Duration::from_millis(100),
    max_delay: Duration::from_secs(10),
    max_total_wait: Duration::from_secs(600),
};
const SECOND: Duration = Duration::from_secs(1);
const RSS_METRIC: &str = "process_memory_resident_bytes";

/// Load rates are in requests per second. A zero encode rate disables writes.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct OpenLoopConfig {
    /// Recall requests per second.
    pub recall_rate: u32,
    /// Encode requests per second.
    pub encode_rate: u32,
    /// Maximum combined number of outstanding SDK requests.
    pub max_in_flight: usize,
    /// Warmup duration.
    pub warmup: Duration,
    /// Baseline duration.
    pub baseline: Duration,
    /// Reclaim duration.
    pub reclaim: Duration,
    /// Cooldown duration.
    pub cooldown: Duration,
    /// Interval between reclaim triggers when the admin endpoint responds on schedule.
    /// Also the late-start limit for the reclaim phase's opening metrics snapshot.
    pub reclaim_every: Duration,
    /// Prometheus metrics listener.
    pub metrics_endpoint: SocketAddr,
    /// Timeout for a metrics scrape.
    pub metrics_timeout: Duration,
    /// Maximum reclaim recall p99 divided by baseline recall p99.
    pub max_p99_ratio: f64,
}

impl Default for OpenLoopConfig {
    fn default() -> Self {
        Self {
            recall_rate: 100,
            encode_rate: 0,
            max_in_flight: 64,
            warmup: Duration::from_secs(60),
            baseline: Duration::from_secs(120),
            reclaim: Duration::from_secs(120),
            cooldown: Duration::from_secs(60),
            reclaim_every: SECOND,
            metrics_endpoint: SocketAddr::from((Ipv4Addr::LOCALHOST, DEFAULT_METRICS_PORT)),
            metrics_timeout: Duration::from_secs(30),
            max_p99_ratio: 1.2,
        }
    }
}

/// Setup or configuration failure. Errors in timed operations are counted in the report.
#[derive(Debug, thiserror::Error)]
pub enum OpenLoopError {
    /// Invalid benchmark parameters.
    #[error("{0}")]
    Config(&'static str),
    /// A test-space key could not be minted.
    #[error("could not mint a benchmark key: {0}")]
    Mint(#[from] MintError),
    /// A setup, preparation, or teardown SDK operation failed.
    #[error("benchmark SDK operation failed: {0}")]
    Sdk(#[from] BrainError),
    /// A phase boundary could not establish valid reclaim counters.
    #[error("metrics at {boundary}: {reason}")]
    Metrics {
        /// Boundary where the measurement failed.
        boundary: &'static str,
        /// Scrape or counter failure.
        reason: String,
    },
}

/// Time window to which scheduled load is attributed.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Discarded warmup load.
    Warmup,
    /// Baseline load before reclaim triggers.
    Baseline,
    /// Load while reclaim is triggered.
    Reclaim,
    /// Load after reclaim triggers stop.
    Cooldown,
}

const PHASES: [Phase; 4] = [
    Phase::Warmup,
    Phase::Baseline,
    Phase::Reclaim,
    Phase::Cooldown,
];

const MEASURED_PHASES: [Phase; 3] = [Phase::Baseline, Phase::Reclaim, Phase::Cooldown];

impl Phase {
    const fn index(self) -> usize {
        self as usize
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Warmup => "warmup",
            Self::Baseline => "baseline",
            Self::Reclaim => "reclaim",
            Self::Cooldown => "cooldown",
        }
    }
}

#[derive(Clone, Copy)]
struct Window {
    start: Instant,
    end: Instant,
}

struct Timeline([Window; 4]);

impl Timeline {
    fn window(&self, phase: Phase) -> Window {
        self.0[phase.index()]
    }

    fn new(start: Instant, cfg: &OpenLoopConfig) -> Result<Self, OpenLoopError> {
        let mut windows = [Window { start, end: start }; 4];
        let mut start = start;
        for (window, duration) in
            windows
                .iter_mut()
                .zip([cfg.warmup, cfg.baseline, cfg.reclaim, cfg.cooldown])
        {
            let end = start.checked_add(duration).ok_or(OpenLoopError::Config(
                "phase duration exceeds the clock range",
            ))?;
            *window = Window { start, end };
            start = end;
        }
        Ok(Self(windows))
    }
}

#[derive(Clone, Copy)]
enum Verb {
    Recall,
    Encode,
}

impl Verb {
    const fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy)]
struct Issue {
    due: Instant,
    phase: Phase,
    sequence: u64,
    verb: Verb,
}

struct Schedule<'a> {
    timeline: &'a Timeline,
    rate: u32,
    phase: Option<Phase>,
    sequence: u64,
    verb: Verb,
}

impl<'a> Schedule<'a> {
    fn new(timeline: &'a Timeline, rate: u32, verb: Verb) -> Self {
        Self {
            timeline,
            rate,
            phase: Some(Phase::Warmup),
            sequence: 0,
            verb,
        }
    }

    fn next_issue(&mut self) -> Option<Issue> {
        if self.rate == 0 {
            return None;
        }
        let due = self
            .timeline
            .window(Phase::Warmup)
            .start
            .checked_add(due_offset(self.sequence, self.rate))?;
        while let Some(phase) = self.phase {
            if due < self.timeline.window(phase).end {
                let issue = Issue {
                    due,
                    phase,
                    sequence: self.sequence,
                    verb: self.verb,
                };
                self.sequence += 1;
                return Some(issue);
            }
            self.phase = PHASES.get(phase.index() + 1).copied();
        }
        None
    }
}

fn due_offset(index: u64, rate: u32) -> Duration {
    let rate = u64::from(rate);
    let nanos = (index % rate) * 1_000_000_000 / rate;
    Duration::new(index / rate, nanos as u32)
}

struct Samples {
    latency: Histogram<u64>,
    late_issues: u64,
    errors: u64,
    first_error: Option<String>,
}

impl Samples {
    fn new() -> Self {
        Self {
            latency: Histogram::new_with_max(u64::MAX, 3).expect("valid histogram bounds"),
            late_issues: 0,
            errors: 0,
            first_error: None,
        }
    }

    fn record(&mut self, elapsed: Duration, late: bool, result: Result<(), String>) {
        let micros = u64::try_from(elapsed.as_micros().max(1)).unwrap_or(u64::MAX);
        self.latency.saturating_record(micros);
        self.late_issues += u64::from(late);
        if let Err(error) = result {
            self.errors += 1;
            if self.first_error.is_none() {
                self.first_error = Some(error);
            }
        }
    }

    fn report(&self) -> StreamReport {
        let millis = |micros| micros as f64 / 1_000.0;
        StreamReport {
            count: self.latency.len(),
            late_issues: self.late_issues,
            errors: self.errors,
            first_error: self.first_error.clone(),
            p50_ms: millis(self.latency.value_at_quantile(0.50)),
            p99_ms: millis(self.latency.value_at_quantile(0.99)),
            p999_ms: millis(self.latency.value_at_quantile(0.999)),
            max_ms: millis(self.latency.max()),
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
struct Connections {
    stream_limit: u32,
    encode_stream_limit: Option<u32>,
    connection_count: usize,
}

impl Connections {
    fn new(stream_limit: u32, encode_stream_limit: Option<u32>) -> Self {
        Self {
            stream_limit,
            encode_stream_limit,
            connection_count: 1 + usize::from(encode_stream_limit.is_some()),
        }
    }

    fn caps(self, configured: usize) -> [usize; 2] {
        let cap = |limit| match limit {
            0 => configured,
            limit => configured.min(limit as usize),
        };
        [
            cap(self.stream_limit),
            self.encode_stream_limit.map_or(0, cap),
        ]
    }
}

struct Completion {
    issue: Issue,
    at: Instant,
    late: bool,
    result: Result<(), String>,
}

async fn issue_with_admission_retry<F, Fut>(mut op: F) -> (bool, Result<(), String>)
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<(), BrainError>>,
{
    let deadline = Instant::now() + REQUEST_TIMEOUT;
    let mut late = false;
    loop {
        match op().await {
            Err(BrainError::Server {
                code: ErrorCodeWire::StreamLimitExceeded,
                ..
            }) => {
                late = true;
                let next_attempt = Instant::now() + Duration::from_millis(10);
                if next_attempt >= deadline {
                    return (late, Err("timed out waiting for stream admission".into()));
                }
                sleep_until(next_attempt).await;
            }
            result => return (late, result.map_err(|error| error.to_string())),
        }
    }
}

async fn drive<F, Fut>(
    timeline: &Timeline,
    cfg: &OpenLoopConfig,
    caps: [usize; 2],
    op: F,
) -> [[Samples; 2]; 4]
where
    F: Fn(Issue) -> Fut,
    Fut: Future<Output = (bool, Result<(), String>)>,
{
    let mut schedules = [
        Schedule::new(timeline, cfg.recall_rate, Verb::Recall),
        Schedule::new(timeline, cfg.encode_rate, Verb::Encode),
    ];
    let mut next = schedules.each_mut().map(Schedule::next_issue);
    let mut samples: [[Samples; 2]; 4] =
        std::array::from_fn(|_| std::array::from_fn(|_| Samples::new()));
    let mut pending = FuturesUnordered::new();
    // A bound-delayed issue keeps its original due time even after the slot frees.
    let mut full_until = None;
    let mut stream_full_until = [None; 2];
    let mut active = [0; 2];

    loop {
        let head = next.iter().flatten().copied().min_by_key(|issue| issue.due);
        let full = pending.len() == cfg.max_in_flight;
        let ready = next
            .iter()
            .flatten()
            .copied()
            .filter(|issue| !full && active[issue.verb.index()] < caps[issue.verb.index()])
            .min_by_key(|issue| issue.due);
        if head.is_none() && pending.is_empty() {
            return samples;
        }

        tokio::select! {
            biased;
            Some(Completion { issue, at, late, result }) = pending.next() => {
                if full {
                    full_until = Some(at);
                }
                let stream = issue.verb.index();
                if active[stream] == caps[stream] {
                    stream_full_until[stream] = Some(at);
                }
                active[stream] -= 1;
                if issue.phase != Phase::Warmup {
                    samples[issue.phase.index()][issue.verb.index()].record(at - issue.due, late, result);
                }
            }
            issue = async {
                let issue = ready.expect("available schedule slot");
                sleep_until(issue.due).await;
                issue
            }, if ready.is_some() => {
                let stream = issue.verb.index();
                let late = full_until.max(stream_full_until[stream])
                    .is_some_and(|released| issue.due < released);
                active[stream] += 1;
                let future = op(issue);
                pending.push(async move {
                    let (retried, result) = future.await;
                    Completion { issue, at: Instant::now(), late: late || retried, result }
                });
                next[stream] = schedules[stream].next_issue();
            }
        }
        tokio::task::consume_budget().await;
    }
}

/// Latencies include measured failures and are taken from intended issue time.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
struct StreamReport {
    count: u64,
    late_issues: u64,
    errors: u64,
    first_error: Option<String>,
    p50_ms: f64,
    p99_ms: f64,
    p999_ms: f64,
    max_ms: f64,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
struct Rss {
    max_bytes: u64,
    end_bytes: u64,
}

impl Rss {
    fn read_bytes(metrics: &PrometheusMetrics) -> Option<u64> {
        metrics
            .get(RSS_METRIC)
            .filter(|bytes| *bytes >= 0.0 && *bytes < u64::MAX as f64 && bytes.fract() == 0.0)
            .map(|bytes| bytes as u64)
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
struct ReclaimCalls {
    made: u64,
    failed: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ReclaimCounters {
    cycles: u64,
    processed: u64,
    errors: u64,
}

impl ReclaimCounters {
    fn from_metrics(metrics: &PrometheusMetrics) -> Option<Self> {
        let counter = |family| {
            metrics
                .sum_where(family, r#"worker="frame_reclaim""#)
                .filter(|v| *v >= 0.0 && *v < u64::MAX as f64 && v.fract() == 0.0)
                .map(|v| v as u64)
        };
        Some(Self {
            cycles: counter("brain_worker_cycles_total")?,
            processed: counter("brain_worker_processed_total")?,
            errors: counter("brain_worker_errors_total")?,
        })
    }

    fn delta(self, earlier: Self) -> Option<Self> {
        Some(Self {
            cycles: self.cycles.checked_sub(earlier.cycles)?,
            processed: self.processed.checked_sub(earlier.processed)?,
            errors: self.errors.checked_sub(earlier.errors)?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
struct ReclaimWork {
    cycles: u64,
    processed: u64,
    errors: u64,
    active_secs: u64,
}

#[derive(Clone, Copy, Default)]
struct PhaseMetrics {
    reclaim: ReclaimWork,
    rss: Option<Rss>,
    scrape_failures: u64,
    scrape_max_ms: f64,
    opening_snapshot_ms: f64,
    run_now: ReclaimCalls,
}

impl PhaseMetrics {
    fn record_scrape(&mut self, elapsed: Duration, rss_bytes: Option<u64>) {
        self.scrape_max_ms = self.scrape_max_ms.max(elapsed.as_secs_f64() * 1_000.0);
        if let Some(bytes) = rss_bytes {
            let rss = self.rss.get_or_insert(Rss::default());
            rss.max_bytes = rss.max_bytes.max(bytes);
            rss.end_bytes = bytes;
        }
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
struct PhaseReport {
    phase: Phase,
    recall: StreamReport,
    encode: Option<StreamReport>,
    rss: Option<Rss>,
    reclaim: ReclaimWork,
    scrape_failures: u64,
    scrape_max_ms: f64,
    opening_snapshot_ms: f64,
    run_now: ReclaimCalls,
}

/// Result of the reclaim recall p99 acceptance checks.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Reclaim ran and recall p99 stayed within the configured limit.
    Pass {
        /// Reclaim recall p99 divided by baseline recall p99.
        ratio: f64,
    },
    /// An acceptance check failed.
    Fail {
        /// First failed check.
        reason: FailReason,
    },
}

impl Verdict {
    /// Whether all acceptance checks passed.
    #[must_use]
    pub fn is_pass(&self) -> bool {
        matches!(self, Self::Pass { .. })
    }

    fn evaluate([baseline, reclaim, _]: &[PhaseReport; 3], config: &OpenLoopConfig) -> Self {
        let limit = config.max_p99_ratio;
        let limit_ms = config.reclaim_every.as_secs_f64() * 1_000.0;
        let reason = if config.encode_rate > 0 {
            FailReason::EncodeStreamOn
        } else if baseline.reclaim.cycles > 0 || baseline.reclaim.processed > 0 {
            FailReason::ReclaimInBaseline {
                cycles: baseline.reclaim.cycles,
                processed: baseline.reclaim.processed,
            }
        } else if reclaim.opening_snapshot_ms > limit_ms {
            FailReason::ReclaimStartedLate {
                opening_snapshot_ms: reclaim.opening_snapshot_ms,
                limit_ms,
            }
        } else if reclaim.reclaim.processed == 0 {
            FailReason::NoReclaimWork
        } else if reclaim.reclaim.errors > 0 {
            FailReason::ReclaimErrors {
                errors: reclaim.reclaim.errors,
            }
        } else if let Some(phase) = [baseline, reclaim]
            .into_iter()
            .find(|p| p.recall.errors > 0)
        {
            FailReason::RecallErrors { phase: phase.phase }
        } else if let Some(phase) = [baseline, reclaim]
            .into_iter()
            .find(|p| p.recall.count == 0)
        {
            FailReason::NoSamples { phase: phase.phase }
        } else {
            let ratio = reclaim.recall.p99_ms / baseline.recall.p99_ms;
            if ratio <= limit {
                return Self::Pass { ratio };
            }
            FailReason::P99Exceeded { ratio, limit }
        };
        Self::Fail { reason }
    }
}

/// Reason the measurement failed the acceptance checks.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize, thiserror::Error)]
#[serde(rename_all = "snake_case")]
pub enum FailReason {
    /// Encode is enabled during the measurement.
    #[error("the verdict requires --encode-rate 0")]
    EncodeStreamOn,
    /// Reclaim ran during the baseline.
    #[error("frame reclaim ran in baseline (cycles={cycles} processed={processed})")]
    ReclaimInBaseline {
        /// Baseline cycles.
        cycles: u64,
        /// Baseline spaces processed.
        processed: u64,
    },
    /// The opening snapshot took longer than the trigger interval.
    #[error(
        "frame reclaim triggers started {opening_snapshot_ms:.0} ms after the reclaim phase began (limit {limit_ms:.0} ms)"
    )]
    ReclaimStartedLate {
        /// Time spent taking the opening snapshot.
        opening_snapshot_ms: f64,
        /// Configured trigger interval in milliseconds.
        limit_ms: f64,
    },
    /// Reclaim processed no spaces during the reclaim phase.
    #[error("no frame reclaim work in the reclaim phase")]
    NoReclaimWork,
    /// Reclaim reported errors.
    #[error("frame reclaim reported {errors} errors in the reclaim phase")]
    ReclaimErrors {
        /// Worker errors during reclaim.
        errors: u64,
    },
    /// A measured recall failed.
    #[error("recall errors in {}", phase.label())]
    RecallErrors {
        /// Phase with recall errors.
        phase: Phase,
    },
    /// A required phase recorded no recall samples.
    #[error("no recall samples in {}", phase.label())]
    NoSamples {
        /// Phase without recall samples.
        phase: Phase,
    },
    /// Reclaim recall p99 exceeded the configured ratio.
    #[error("recall p99 ratio {ratio:.3} exceeds limit {limit:.3}")]
    P99Exceeded {
        /// Measured ratio.
        ratio: f64,
        /// Configured maximum.
        limit: f64,
    },
}

/// Measured phases and the configuration used to produce them.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct OpenLoopReport {
    config: OpenLoopConfig,
    recall_space: Uuid,
    encode_space: Option<Uuid>,
    #[serde(flatten)]
    connections: Connections,
    phases: [PhaseReport; 3],
    verdict: Verdict,
}

impl OpenLoopReport {
    fn new(
        config: OpenLoopConfig,
        recall_space: Uuid,
        encode_space: Option<Uuid>,
        connections: Connections,
        phases: [PhaseReport; 3],
    ) -> Self {
        let verdict = Verdict::evaluate(&phases, &config);
        Self {
            config,
            recall_space,
            encode_space,
            connections,
            phases,
            verdict,
        }
    }

    /// Computed result of the acceptance checks.
    #[must_use]
    pub fn verdict(&self) -> &Verdict {
        &self.verdict
    }

    /// Human-readable report with milliseconds for latency and bytes for RSS.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "stream_limit={} connection_count={}",
            self.connections.stream_limit, self.connections.connection_count,
        );
        if let Some(limit) = self.connections.encode_stream_limit {
            let _ = writeln!(out, "encode_stream_limit={limit}");
        }
        for phase in &self.phases {
            let label = phase.phase.label();
            let streams = [
                ("recall", Some(&phase.recall)),
                ("encode", phase.encode.as_ref()),
            ];
            for (verb, samples) in streams {
                if let Some(s) = samples {
                    let _ = write!(
                        out,
                        "{label} {verb} n={} late={} errors={} p50={:.3} p99={:.3} p99.9={:.3} max={:.3} ms",
                        s.count, s.late_issues, s.errors, s.p50_ms, s.p99_ms, s.p999_ms, s.max_ms,
                    );
                    if let Some(error) = &s.first_error {
                        let _ = write!(out, " first_error={error:?}");
                    }
                    out.push('\n');
                }
            }
            if let Some(rss) = phase.rss {
                let _ = writeln!(
                    out,
                    "{label} RSS max={} end={} bytes",
                    rss.max_bytes, rss.end_bytes
                );
            }
            let _ = writeln!(
                out,
                "{label} run-now made={} failed={}",
                phase.run_now.made, phase.run_now.failed,
            );
            let work = phase.reclaim;
            let _ = writeln!(
                out,
                "{label} reclaim cycles={} processed={} errors={} active_secs={} scrape_failures={} scrape_max_ms={:.3} opening_snapshot_ms={:.3}",
                work.cycles, work.processed, work.errors, work.active_secs, phase.scrape_failures, phase.scrape_max_ms, phase.opening_snapshot_ms,
            );
        }
        match self.verdict() {
            Verdict::Pass { ratio } => {
                let _ = writeln!(
                    out,
                    "recall p99 ratio {ratio:.3} (limit {:.3}) [PASS]",
                    self.config.max_p99_ratio,
                );
            }
            Verdict::Fail { reason } => {
                let _ = writeln!(out, "[FAIL: {reason}]");
            }
        }
        out
    }
}

#[derive(Clone, Copy)]
struct CounterSample {
    at: Instant,
    counters: ReclaimCounters,
}

#[derive(Clone, Copy)]
struct BoundaryScrape {
    sample: CounterSample,
    elapsed: Duration,
    rss_bytes: Option<u64>,
}

struct ReclaimActivity {
    previous: CounterSample,
    elapsed: Duration,
}

impl ReclaimActivity {
    fn record(&mut self, sample: CounterSample) {
        if sample.counters.processed > self.previous.counters.processed {
            self.elapsed += sample.at.duration_since(self.previous.at);
        }
        self.previous = sample;
    }
}

async fn scrape_boundary(
    endpoint: SocketAddr,
    at: Instant,
    boundary: &'static str,
    metrics_timeout: Duration,
) -> Result<BoundaryScrape, OpenLoopError> {
    sleep_until(at).await;
    let started = Instant::now();
    let error = |reason| OpenLoopError::Metrics { boundary, reason };
    let metrics = timeout(metrics_timeout, PrometheusMetrics::scrape(endpoint))
        .await
        .map_err(|_| error("scrape timed out".into()))?
        .map_err(error)?;
    let at = Instant::now();
    let counters = ReclaimCounters::from_metrics(&metrics)
        .ok_or_else(|| error("missing or invalid frame reclaim counters".into()))?;
    Ok(BoundaryScrape {
        sample: CounterSample { at, counters },
        elapsed: at - started,
        rss_bytes: Rss::read_bytes(&metrics),
    })
}

async fn sample_phase(
    endpoint: SocketAddr,
    window: Window,
    start: CounterSample,
    metrics_timeout: Duration,
) -> (PhaseMetrics, ReclaimActivity) {
    let mut phase = PhaseMetrics::default();
    let mut activity = ReclaimActivity {
        previous: start,
        elapsed: Duration::ZERO,
    };
    if window.end.saturating_duration_since(window.start) <= SECOND {
        return (phase, activity);
    }
    let mut ticks = interval_at(window.start + SECOND, SECOND);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
    while let Ok(tick) = tokio::time::timeout_at(window.end, ticks.tick()).await {
        let now = Instant::now();
        if tick >= window.end || now >= window.end {
            break;
        }
        let result = tokio::select! {
            biased;
            () = sleep_until(window.end) => break,
            result = timeout(metrics_timeout, PrometheusMetrics::scrape(endpoint)) => result,
        };
        let Ok(Ok(metrics)) = result else {
            phase.scrape_failures += 1;
            continue;
        };
        let at = Instant::now();
        phase.record_scrape(at - now, Rss::read_bytes(&metrics));
        if let Some(counters) = ReclaimCounters::from_metrics(&metrics) {
            activity.record(CounterSample {
                at: at.min(window.end),
                counters,
            });
        }
    }
    (phase, activity)
}

async fn measure_reclaim<Scrape>(
    timeline: &Timeline,
    cfg: &OpenLoopConfig,
    scrape: impl Fn(Instant, &'static str) -> Scrape,
    issue: impl AsyncFnMut() -> bool,
) -> Result<[PhaseMetrics; 4], OpenLoopError>
where
    Scrape: Future<Output = Result<BoundaryScrape, OpenLoopError>>,
{
    let mut reports = [PhaseMetrics::default(); 4];
    let mut start = scrape(timeline.window(Phase::Baseline).start, "baseline start").await?;
    let mut issue = issue;
    for (phase, end_boundary) in
        MEASURED_PHASES
            .into_iter()
            .zip(["reclaim start", "cooldown start", "timeline end"])
    {
        let scheduled = timeline.window(phase);
        let end = if phase == Phase::Baseline {
            scheduled.end
        } else {
            start
                .sample
                .at
                .checked_add(scheduled.end - scheduled.start)
                .ok_or(OpenLoopError::Config(
                    "phase duration exceeds the clock range",
                ))?
        };
        let window = Window {
            start: start.sample.at,
            end,
        };
        let (samples, calls) = tokio::join!(
            sample_phase(
                cfg.metrics_endpoint,
                window,
                start.sample,
                cfg.metrics_timeout
            ),
            async {
                if phase == Phase::Reclaim {
                    trigger_reclaim(&mut issue, window, cfg.reclaim_every).await
                } else {
                    ReclaimCalls::default()
                }
            },
        );
        let (mut report, mut activity) = samples;
        let end = scrape(window.end, end_boundary).await?;
        activity.record(CounterSample {
            at: window.end,
            counters: end.sample.counters,
        });
        report.reclaim.active_secs = activity.elapsed.as_secs();
        report.opening_snapshot_ms = start.elapsed.as_secs_f64() * 1_000.0;
        report.record_scrape(end.elapsed, end.rss_bytes);
        let delta = end
            .sample
            .counters
            .delta(start.sample.counters)
            .ok_or_else(|| OpenLoopError::Metrics {
                boundary: end_boundary,
                reason: "frame reclaim counters decreased".into(),
            })?;
        report.reclaim.cycles = delta.cycles;
        report.reclaim.processed = delta.processed;
        report.reclaim.errors = delta.errors;
        report.run_now = calls;
        reports[phase.index()] = report;
        start = end;
    }
    Ok(reports)
}

async fn trigger_reclaim(
    mut issue: impl AsyncFnMut() -> bool,
    window: Window,
    every: Duration,
) -> ReclaimCalls {
    let mut calls = ReclaimCalls::default();
    let mut ticks = interval_at(window.start, every);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
    while tokio::time::timeout_at(window.end, ticks.tick())
        .await
        .is_ok()
    {
        let remaining = window.end.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        calls.made += 1;
        let result = timeout(remaining.min(REQUEST_TIMEOUT), issue()).await;
        if result != Ok(true) {
            calls.failed += 1;
        }
    }
    calls
}

async fn connect(
    endpoint: SocketAddr,
    minter: &KeyMinter,
    space: Uuid,
) -> Result<BrainClient, OpenLoopError> {
    let token = minter.mint(*space.as_bytes()).await?;
    let mut config = ClientConfig::new(Auth::Token(token.into_bytes()));
    config.request_timeout = Some(REQUEST_TIMEOUT);
    Ok(BrainClient::connect_with(endpoint, config).await?)
}

/// Load a fresh corpus and hard-forget every second memory in each space.
/// The supplied recall space contains both live and dead frames for reclaim.
pub async fn prepare_reclaim_corpus(
    endpoint: SocketAddr,
    minter: &KeyMinter,
    recall_space: Uuid,
    memories: usize,
    spaces: usize,
) -> Result<(), OpenLoopError> {
    if spaces == 0 || memories / 2 < spaces {
        return Err(OpenLoopError::Config(
            "preparation requires at least one space and at least two memories per space",
        ));
    }
    try_join_all((0..spaces).map(|index| async move {
        let space = if index == 0 {
            recall_space
        } else {
            Uuid::new_v4()
        };
        let client = connect(endpoint, minter, space).await?;
        let prepared = async {
            client
                .create_space(
                    &SpaceCreateRequest {
                        metadata: None,
                        extraction: ExtractionMode::Enabled,
                        act_as: None,
                    },
                    &CallOptions::default(),
                )
                .await?;
            let mut forgotten = Vec::new();
            for (local_index, i) in (index..memories).step_by(spaces).enumerate() {
                let request = EncodeBuilder::new(LoadGenerator::memory(i))
                    .wait_derived()
                    .build();
                let response = with_retry(&PREPARE_RETRY, |options| {
                    let client = &client;
                    let request = &request;
                    async move { client.encode(request, &options).await }
                })
                .await?;
                if local_index % 2 == 1 {
                    forgotten.push(response.value.memory_id);
                }
            }
            for id in forgotten {
                let request = ForgetBuilder::new(id).hard().build();
                with_retry(&PREPARE_RETRY, |options| {
                    let client = &client;
                    let request = &request;
                    async move { client.forget(request, &options).await }
                })
                .await?;
            }
            Ok::<_, BrainError>(())
        }
        .await;
        let closed = client.close().await;
        prepared?;
        closed?;
        Ok::<_, OpenLoopError>(())
    }))
    .await?;
    Ok(())
}

fn validate_config(cfg: &OpenLoopConfig) -> Result<(), OpenLoopError> {
    if cfg.recall_rate == 0 || cfg.max_in_flight == 0 {
        return Err(OpenLoopError::Config(
            "recall rate and in-flight bound must be positive",
        ));
    }
    if cfg.baseline.is_zero() || cfg.reclaim.is_zero() || cfg.reclaim_every.is_zero() {
        return Err(OpenLoopError::Config(
            "baseline, reclaim, and reclaim interval must be positive",
        ));
    }
    if cfg.reclaim_every >= cfg.reclaim {
        return Err(OpenLoopError::Config(
            "--reclaim-every-secs must be shorter than --reclaim-secs",
        ));
    }
    if cfg.metrics_timeout.is_zero() {
        return Err(OpenLoopError::Config("metrics timeout must be positive"));
    }
    if !cfg.max_p99_ratio.is_finite() || cfg.max_p99_ratio <= 0.0 {
        return Err(OpenLoopError::Config(
            "p99 ratio limit must be finite and positive",
        ));
    }
    Ok(())
}

/// Benchmark a populated recall space. Writes use a fresh space in the same namespace.
pub async fn run_reclaim_latency(
    endpoint: SocketAddr,
    minter: &KeyMinter,
    admin: &AdminClient,
    recall_space: Uuid,
    cfg: &OpenLoopConfig,
) -> Result<OpenLoopReport, OpenLoopError> {
    validate_config(cfg)?;
    if !admin.has_secret() {
        return Err(OpenLoopError::Config(
            "reclaim requires BRAIN_EVAL_ADMIN_SECRET",
        ));
    }
    let recall = connect(endpoint, minter, recall_space).await?;
    let encode_space = (cfg.encode_rate > 0).then(Uuid::new_v4);
    let encode = match encode_space {
        Some(space) => {
            let client = connect(endpoint, minter, space).await?;
            client
                .create_space(
                    &SpaceCreateRequest {
                        metadata: None,
                        extraction: ExtractionMode::Enabled,
                        act_as: None,
                    },
                    &CallOptions::default(),
                )
                .await?;
            Some(client)
        }
        None => None,
    };
    let stream_limit =
        |client: &BrainClient| client.connection().server_features.max_concurrent_streams;
    let connections = Connections::new(stream_limit(&recall), encode.as_ref().map(stream_limit));
    let timeline = Timeline::new(Instant::now(), cfg)?;
    let op = |issue: Issue| {
        let recall = &recall;
        let encode = encode.as_ref();
        async move {
            match (issue.verb, encode) {
                (Verb::Recall, _) => {
                    let cue = LoadGenerator::cue(issue.sequence as usize);
                    let req = RecallBuilder::new(cue)
                        .max_results(10)
                        .include_text(false)
                        .build();
                    issue_with_admission_retry(|| async {
                        recall
                            .recall(&req, &CallOptions::default())
                            .await
                            .map(|_| ())
                    })
                    .await
                }
                (Verb::Encode, Some(client)) => {
                    let text = format!(
                        "Reclaim latency write {}: {}",
                        issue.sequence,
                        LoadGenerator::memory(issue.sequence as usize)
                    );
                    let req = EncodeBuilder::new(text).build();
                    issue_with_admission_retry(|| async {
                        client
                            .encode(&req, &CallOptions::default())
                            .await
                            .map(|_| ())
                    })
                    .await
                }
                (Verb::Encode, None) => (false, Err("encode stream has no client".into())),
            }
        }
    };
    let (samples, metrics) = tokio::try_join!(
        async { Ok(drive(&timeline, cfg, connections.caps(cfg.max_in_flight), op).await) },
        measure_reclaim(
            &timeline,
            cfg,
            |at, label| scrape_boundary(cfg.metrics_endpoint, at, label, cfg.metrics_timeout),
            async || matches!(admin.post_empty(RUN_NOW).await, Ok(response) if response.is_success()),
        ),
    )?;
    let phases = MEASURED_PHASES.map(|phase| {
        let samples = &samples[phase.index()];
        let metrics = metrics[phase.index()];
        PhaseReport {
            phase,
            recall: samples[Verb::Recall.index()].report(),
            encode: encode_space.map(|_| samples[Verb::Encode.index()].report()),
            rss: metrics.rss,
            reclaim: metrics.reclaim,
            scrape_failures: metrics.scrape_failures,
            scrape_max_ms: metrics.scrape_max_ms,
            opening_snapshot_ms: metrics.opening_snapshot_ms,
            run_now: metrics.run_now,
        }
    });
    recall.close().await?;
    if let Some(client) = encode {
        client.close().await?;
    }
    Ok(OpenLoopReport::new(
        cfg.clone(),
        recall_space,
        encode_space,
        connections,
        phases,
    ))
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use tokio::time::sleep;

    #[tokio::test(start_paused = true)]
    async fn stream_admission_rejection_counts_as_late() {
        use brain_db_sdk::wire::types::{ErrorCategoryWire, ErrorResponse};

        let mut attempts = 0;
        let (late, result) = issue_with_admission_retry(|| {
            attempts += 1;
            std::future::ready(if attempts == 1 {
                Err(BrainError::from_server(ErrorResponse {
                    code: ErrorCodeWire::StreamLimitExceeded,
                    category: ErrorCategoryWire::ResourceExhausted,
                    message: "stream limit".into(),
                    details: None,
                    retry_after_ms: None,
                }))
            } else {
                Ok(())
            })
        })
        .await;
        assert!(late && result.is_ok());
        assert_eq!(attempts, 2);
    }

    #[test]
    fn reclaim_interval_must_be_shorter_than_phase() {
        let mut cfg = OpenLoopConfig {
            reclaim: Duration::from_secs(10),
            reclaim_every: Duration::from_secs(10),
            ..OpenLoopConfig::default()
        };
        assert!(matches!(
            validate_config(&cfg),
            Err(OpenLoopError::Config(
                "--reclaim-every-secs must be shorter than --reclaim-secs"
            ))
        ));
        cfg.reclaim_every = Duration::from_secs(1);
        assert!(validate_config(&cfg).is_ok());
    }

    #[test]
    fn connection_caps_preserve_the_configured_ceiling() {
        let recall = Connections::new(4, None);
        assert_eq!(recall.connection_count, 1);
        assert_eq!(recall.caps(64), [4, 0]);
        let both = Connections::new(0, Some(8));
        assert_eq!(both.connection_count, 2);
        assert_eq!(both.caps(6), [6, 6]);
    }

    #[tokio::test(start_paused = true)]
    async fn late_opening_snapshot_keeps_trigger_work_in_reclaim() {
        let cfg = OpenLoopConfig {
            warmup: SECOND,
            baseline: Duration::from_millis(100),
            reclaim: Duration::from_millis(400),
            cooldown: Duration::from_millis(100),
            reclaim_every: Duration::from_millis(100),
            ..OpenLoopConfig::default()
        };
        let timeline = Timeline::new(Instant::now(), &cfg).unwrap();
        let opening_finished = Cell::new(false);
        let processed = Cell::new(0);
        let reports = measure_reclaim(
            &timeline,
            &cfg,
            |at, label| {
                let opening_finished = &opening_finished;
                let processed = &processed;
                async move {
                    sleep_until(at).await;
                    let started = Instant::now();
                    if label == "reclaim start" {
                        sleep(Duration::from_secs(12)).await;
                        assert_eq!(processed.get(), 0);
                        opening_finished.set(true);
                    } else if label == "cooldown start" {
                        sleep(Duration::from_secs(12)).await;
                    }
                    let at = Instant::now();
                    Ok(BoundaryScrape {
                        sample: CounterSample {
                            at,
                            counters: ReclaimCounters {
                                processed: processed.get(),
                                ..ReclaimCounters::default()
                            },
                        },
                        elapsed: at - started,
                        rss_bytes: None,
                    })
                }
            },
            async || {
                assert!(opening_finished.get());
                processed.set(processed.get() + 1);
                true
            },
        )
        .await
        .unwrap();
        assert_eq!(reports[Phase::Baseline.index()].reclaim.processed, 0);
        let reclaim = reports[Phase::Reclaim.index()];
        assert_eq!(reclaim.run_now.made, 4);
        assert_eq!(reclaim.reclaim.processed, 4);
        assert_eq!(reclaim.reclaim.active_secs, cfg.reclaim.as_secs());
        assert!(reclaim.opening_snapshot_ms >= 12_000.0);
        assert_eq!(reports[Phase::Cooldown.index()].reclaim.processed, 0);
    }

    #[test]
    fn due_offsets_do_not_accumulate_rounding() {
        assert_eq!(due_offset(0, 3), Duration::ZERO);
        assert_eq!(due_offset(1, 3), Duration::from_nanos(333_333_333));
        assert_eq!(due_offset(2, 3), Duration::from_nanos(666_666_666));
        assert_eq!(due_offset(3, 3), SECOND);
        assert_eq!(due_offset(200, 1_000), Duration::from_millis(200));
    }

    #[test]
    fn phase_boundary_preserves_rate_and_excludes_window_end() {
        let cfg = OpenLoopConfig {
            warmup: Duration::from_millis(150),
            baseline: Duration::from_millis(150),
            reclaim: Duration::from_millis(100),
            cooldown: Duration::ZERO,
            recall_rate: 10,
            ..OpenLoopConfig::default()
        };
        let start = Instant::now();
        let timeline = Timeline::new(start, &cfg).unwrap();
        let mut schedule = Schedule::new(&timeline, cfg.recall_rate, Verb::Recall);
        let issues: Vec<_> = std::iter::from_fn(|| schedule.next_issue())
            .map(|issue| ((issue.due - start).as_millis(), issue.phase))
            .collect();
        assert_eq!(
            issues,
            [
                (0, Phase::Warmup),
                (100, Phase::Warmup),
                (200, Phase::Baseline),
                (300, Phase::Reclaim),
            ]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn stall_is_visible_in_backlogged_samples() {
        let cfg = OpenLoopConfig {
            warmup: Duration::ZERO,
            baseline: Duration::from_millis(250),
            reclaim: Duration::ZERO,
            cooldown: Duration::ZERO,
            recall_rate: 1_000,
            max_in_flight: 1,
            ..OpenLoopConfig::default()
        };
        let timeline = Timeline::new(Instant::now(), &cfg).unwrap();
        let samples = drive(&timeline, &cfg, [1, 0], |issue| async move {
            if issue.sequence == 0 {
                sleep(Duration::from_millis(200)).await;
            }
            (false, Ok(()))
        })
        .await;
        let baseline = &samples[Phase::Baseline.index()][Verb::Recall.index()];
        let slow = baseline.latency.len() - baseline.latency.count_between(0, 9_999);
        assert!((185..=205).contains(&slow), "{slow} slow samples");
        assert!((198..=202).contains(&baseline.late_issues));
        assert_eq!(baseline.latency.len(), 250);
        assert!(baseline.latency.max() >= 200_000);
    }

    #[tokio::test(start_paused = true)]
    async fn shares_bound_and_keeps_original_phase_when_completion_spills() {
        let cfg = OpenLoopConfig {
            warmup: Duration::from_millis(10),
            baseline: Duration::from_millis(20),
            reclaim: Duration::from_millis(20),
            cooldown: Duration::from_millis(10),
            recall_rate: 100,
            encode_rate: 100,
            max_in_flight: 2,
            ..OpenLoopConfig::default()
        };
        let timeline = Timeline::new(Instant::now(), &cfg).unwrap();
        let active = Cell::new(0);
        let peak = Cell::new(0);
        let samples = drive(&timeline, &cfg, [2, 2], |_| async {
            active.set(active.get() + 1);
            peak.set(peak.get().max(active.get()));
            sleep(Duration::from_millis(25)).await;
            active.set(active.get() - 1);
            (false, Err("fake operation failed".into()))
        })
        .await;
        assert_eq!(peak.get(), 2);
        assert_eq!(active.get(), 0);
        for (phase, expected) in samples.iter().zip([0, 2, 2, 1]) {
            for stream in phase {
                assert_eq!(stream.latency.len(), expected);
                assert_eq!(stream.late_issues, expected);
                assert_eq!(stream.errors, expected);
            }
        }
    }

    fn report_phases(reclaim_p99: f64) -> [PhaseReport; 3] {
        MEASURED_PHASES.map(|phase| PhaseReport {
            phase,
            recall: StreamReport {
                count: 10,
                late_issues: 1,
                errors: 0,
                first_error: None,
                p50_ms: 2.0,
                p99_ms: if phase == Phase::Reclaim {
                    reclaim_p99
                } else {
                    10.0
                },
                p999_ms: 13.0,
                max_ms: 13.0,
            },
            encode: None,
            rss: Some(Rss {
                max_bytes: 100,
                end_bytes: 90,
            }),
            reclaim: if phase == Phase::Reclaim {
                ReclaimWork {
                    cycles: 4,
                    processed: 2,
                    errors: 0,
                    active_secs: 2,
                }
            } else {
                ReclaimWork::default()
            },
            scrape_failures: 0,
            scrape_max_ms: 0.0,
            opening_snapshot_ms: 0.0,
            run_now: ReclaimCalls {
                made: if phase == Phase::Reclaim { 120 } else { 0 },
                failed: 0,
            },
        })
    }

    fn report(phases: [PhaseReport; 3]) -> OpenLoopReport {
        OpenLoopReport::new(
            OpenLoopConfig::default(),
            Uuid::nil(),
            None,
            Connections::new(0, None),
            phases,
        )
    }

    #[test]
    fn report_round_trips_and_checks_recall_p99_ratio() {
        let at_limit = report(report_phases(12.0));
        assert_eq!(at_limit.verdict(), &Verdict::Pass { ratio: 1.2 });
        let json = serde_json::to_string(&at_limit).unwrap();
        assert_eq!(
            serde_json::from_str::<OpenLoopReport>(&json).unwrap(),
            at_limit
        );

        assert_eq!(
            report(report_phases(12.5)).verdict(),
            &Verdict::Fail {
                reason: FailReason::P99Exceeded {
                    ratio: 1.25,
                    limit: 1.2
                }
            },
        );
        let [baseline, mut reclaim, cooldown] = report_phases(11.0);
        reclaim.recall.errors = 1;
        assert_eq!(
            report([baseline, reclaim, cooldown]).verdict(),
            &Verdict::Fail {
                reason: FailReason::RecallErrors {
                    phase: Phase::Reclaim
                }
            },
        );
    }

    #[test]
    fn reclaim_counters_sum_frame_reclaim_across_shards() {
        let other_worker = r#"
brain_worker_cycles_total{shard="0",worker="other"} 100
brain_worker_processed_total{shard="0",worker="other"} 100
brain_worker_errors_total{shard="0",worker="other"} 100
"#;
        let frame_reclaim = r#"
brain_worker_cycles_total{shard="0",worker="frame_reclaim"} 3
brain_worker_cycles_total{shard="1",worker="frame_reclaim"} 4
brain_worker_processed_total{shard="0",worker="frame_reclaim"} 2
brain_worker_processed_total{shard="1",worker="frame_reclaim"} 1
brain_worker_errors_total{shard="0",worker="frame_reclaim"} 0
brain_worker_errors_total{shard="1",worker="frame_reclaim"} 1
"#;
        let metrics = PrometheusMetrics::parse(&format!("{other_worker}{frame_reclaim}"));
        let summed = ReclaimCounters::from_metrics(&metrics).unwrap();
        assert_eq!(
            summed,
            ReclaimCounters {
                cycles: 7,
                processed: 3,
                errors: 1
            }
        );
        let earlier = ReclaimCounters {
            cycles: 4,
            processed: 1,
            errors: 1,
        };
        assert_eq!(
            summed.delta(earlier),
            Some(ReclaimCounters {
                cycles: 3,
                processed: 2,
                errors: 0
            }),
        );
        assert_eq!(earlier.delta(summed), None);
        assert_eq!(
            ReclaimCounters::from_metrics(&PrometheusMetrics::parse(other_worker)),
            None
        );
    }

    #[test]
    fn encode_stream_prevents_passing_verdict() {
        let phases = report_phases(11.0);
        let mut config = OpenLoopConfig::default();
        assert!(Verdict::evaluate(&phases, &config).is_pass());
        config.encode_rate = 5;
        assert_eq!(
            Verdict::evaluate(&phases, &config),
            Verdict::Fail {
                reason: FailReason::EncodeStreamOn
            }
        );
    }

    #[test]
    fn samples_keep_first_error() {
        let mut samples = Samples::new();
        samples.record(SECOND, false, Err("first".into()));
        samples.record(SECOND, false, Err("second".into()));
        let report = samples.report();
        assert_eq!(report.errors, 2);
        assert_eq!(report.first_error.as_deref(), Some("first"));
    }

    #[test]
    fn reclaim_activity_sums_intervals_with_progress() {
        let start = Instant::now();
        let sample = |ms, processed| CounterSample {
            at: start + Duration::from_millis(ms),
            counters: ReclaimCounters {
                processed,
                ..ReclaimCounters::default()
            },
        };
        let mut activity = ReclaimActivity {
            previous: sample(0, 0),
            elapsed: Duration::ZERO,
        };
        activity.record(sample(1_500, 3));
        activity.record(sample(4_000, 3));
        activity.record(sample(4_750, 4));
        assert_eq!(activity.elapsed, Duration::from_millis(2_250));
        assert_eq!(activity.elapsed.as_secs(), 2);
    }

    #[test]
    fn verdict_fails_without_reclaim_work() {
        let [baseline, mut reclaim, cooldown] = report_phases(10.0);
        reclaim.reclaim.processed = 0;
        assert_eq!(
            report([baseline, reclaim, cooldown]).verdict(),
            &Verdict::Fail {
                reason: FailReason::NoReclaimWork
            },
        );
    }

    #[test]
    fn verdict_fails_when_reclaim_ran_in_baseline() {
        for (cycles, processed) in [(1, 0), (0, 1)] {
            let [mut baseline, reclaim, cooldown] = report_phases(11.0);
            baseline.reclaim.cycles = cycles;
            baseline.reclaim.processed = processed;
            assert_eq!(
                report([baseline, reclaim, cooldown]).verdict(),
                &Verdict::Fail {
                    reason: FailReason::ReclaimInBaseline { cycles, processed }
                },
            );
        }
    }

    #[test]
    fn verdict_fails_when_reclaim_started_late() {
        let mut phases = report_phases(11.0);
        let config = OpenLoopConfig {
            reclaim_every: Duration::from_secs(1),
            ..OpenLoopConfig::default()
        };
        phases[1].opening_snapshot_ms = 1_000.0;
        assert!(Verdict::evaluate(&phases, &config).is_pass());
        phases[1].opening_snapshot_ms = 12_051.0;
        assert_eq!(
            Verdict::evaluate(&phases, &config),
            Verdict::Fail {
                reason: FailReason::ReclaimStartedLate {
                    opening_snapshot_ms: 12_051.0,
                    limit_ms: 1_000.0,
                },
            },
        );
    }

    #[test]
    fn verdict_fails_on_reclaim_errors() {
        let [baseline, mut reclaim, cooldown] = report_phases(11.0);
        reclaim.reclaim.errors = 2;
        assert_eq!(
            report([baseline, reclaim, cooldown]).verdict(),
            &Verdict::Fail {
                reason: FailReason::ReclaimErrors { errors: 2 }
            },
        );
    }

    #[test]
    fn verdict_passes_and_serializes_ratio() {
        let [baseline, reclaim, cooldown] = report_phases(11.0);
        let work = reclaim.reclaim;
        let report = report([baseline, reclaim, cooldown]);
        let json = serde_json::to_string(&report).unwrap();
        let decoded: OpenLoopReport = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.verdict(), &Verdict::Pass { ratio: 1.1 });
        let [_, reclaim, _] = decoded.phases;
        assert_eq!(reclaim.reclaim, work);
    }
}
