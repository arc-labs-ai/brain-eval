//! Open-loop recall and encode latency during frame reclaim.

use std::fmt::Write as _;
use std::future::Future;
use std::net::SocketAddr;
use std::time::Duration;

use brain_db_sdk::{
    new_id, Auth, BrainClient, BrainError, ClientConfig, EncodeBuilder, ForgetBuilder,
    RecallBuilder,
};
use futures::{stream::FuturesUnordered, StreamExt};
use hdrhistogram::Histogram;
use serde::{Deserialize, Serialize};
use tokio::time::{interval_at, sleep_until, timeout, Instant, MissedTickBehavior};
use uuid::Uuid;

use super::LoadGenerator;
use crate::client::admin::AdminClient;
use crate::client::auth::{KeyMinter, MintError};
use crate::client::metrics::PrometheusMetrics;

const RUN_NOW: &str = "/v1/workers/frame_reclaim/run-now";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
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
    pub reclaim_every: Duration,
    /// Optional Prometheus metrics listener.
    pub metrics_endpoint: Option<SocketAddr>,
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
            metrics_endpoint: None,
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
    #[error("could not mint a benchmark key")]
    Mint(#[from] MintError),
    /// A setup, preparation, or teardown SDK operation failed.
    #[error("benchmark SDK operation failed")]
    Sdk(#[from] BrainError),
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Phase {
    Warmup,
    Baseline,
    Reclaim,
    Cooldown,
}

const PHASES: [Phase; 4] = [
    Phase::Warmup,
    Phase::Baseline,
    Phase::Reclaim,
    Phase::Cooldown,
];

#[derive(Clone, Copy)]
struct Window {
    start: Instant,
    end: Instant,
}

struct Timeline([Window; 4]);

impl Timeline {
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

#[derive(Clone, Copy)]
struct Issue {
    due: Instant,
    phase: usize,
    sequence: u64,
    verb: Verb,
}

struct Schedule<'a> {
    windows: &'a [Window; 4],
    rate: u32,
    phase: usize,
    sequence: u64,
    verb: Verb,
}

impl<'a> Schedule<'a> {
    fn new(timeline: &'a Timeline, rate: u32, verb: Verb) -> Self {
        Self {
            windows: &timeline.0,
            rate,
            phase: 0,
            sequence: 0,
            verb,
        }
    }

    fn next_issue(&mut self) -> Option<Issue> {
        if self.rate == 0 {
            return None;
        }
        let due = self.windows[0]
            .start
            .checked_add(due_offset(self.sequence, self.rate))?;
        while let Some(window) = self.windows.get(self.phase) {
            if due < window.end {
                let issue = Issue {
                    due,
                    phase: self.phase,
                    sequence: self.sequence,
                    verb: self.verb,
                };
                self.sequence += 1;
                return Some(issue);
            }
            self.phase += 1;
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
}

impl Samples {
    fn new() -> Self {
        Self {
            latency: Histogram::new(3).expect("three significant digits"),
            late_issues: 0,
            errors: 0,
        }
    }

    fn record(&mut self, elapsed: Duration, late: bool, success: bool) {
        let micros = u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX);
        self.latency
            .record(micros)
            .expect("histogram supports the full sample range");
        self.late_issues += u64::from(late);
        self.errors += u64::from(!success);
    }

    fn report(&self) -> StreamReport {
        let millis = |micros| micros as f64 / 1_000.0;
        StreamReport {
            count: self.latency.len(),
            late_issues: self.late_issues,
            errors: self.errors,
            p50_ms: millis(self.latency.value_at_quantile(0.50)),
            p99_ms: millis(self.latency.value_at_quantile(0.99)),
            p999_ms: millis(self.latency.value_at_quantile(0.999)),
            max_ms: millis(self.latency.max()),
        }
    }
}

struct Completion {
    stream: usize,
    issue: Issue,
    at: Instant,
    late: bool,
    success: bool,
}

async fn drive<F, Fut>(timeline: &Timeline, cfg: &OpenLoopConfig, op: F) -> [[Samples; 2]; 4]
where
    F: Fn(Issue) -> Fut,
    Fut: Future<Output = bool>,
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

    loop {
        let head = next
            .iter()
            .enumerate()
            .filter_map(|(stream, issue)| issue.map(|issue| (stream, issue)))
            .min_by_key(|(_, issue)| issue.due);
        let full = pending.len() == cfg.max_in_flight;
        let ready = head.filter(|_| !full);
        if head.is_none() && pending.is_empty() {
            return samples;
        }

        tokio::select! {
            biased;
            Some(Completion { stream, issue, at, late, success }) = pending.next() => {
                if full {
                    full_until = Some(at);
                }
                if PHASES[issue.phase] != Phase::Warmup {
                    samples[issue.phase][stream].record(at - issue.due, late, success);
                }
            }
            (stream, issue) = async {
                let (stream, issue) = ready.expect("available schedule slot");
                sleep_until(issue.due).await;
                (stream, issue)
            }, if ready.is_some() => {
                let late = full_until.is_some_and(|released| issue.due < released);
                let future = op(issue);
                pending.push(async move {
                    let success = future.await;
                    Completion { stream, issue, at: Instant::now(), late, success }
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

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
struct ReclaimCalls {
    made: u64,
    failed: u64,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
struct PhaseReport {
    phase: Phase,
    recall: StreamReport,
    encode: Option<StreamReport>,
    rss: Option<Rss>,
    run_now: ReclaimCalls,
}

/// Measured phases and the configuration used to produce them.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct OpenLoopReport {
    config: OpenLoopConfig,
    recall_space: Uuid,
    encode_space: Option<Uuid>,
    phases: [PhaseReport; 3],
}

impl OpenLoopReport {
    /// Whether reclaim recall p99 meets the configured ratio with error-free recall
    /// samples and a successful reclaim trigger.
    #[must_use]
    pub fn recall_p99_pass(&self) -> bool {
        let [baseline, reclaim, _] = &self.phases;
        let triggered = reclaim.run_now.made > reclaim.run_now.failed;
        let baseline = &baseline.recall;
        let reclaim = &reclaim.recall;
        triggered
            && baseline.count > 0
            && reclaim.count > 0
            && baseline.errors == 0
            && reclaim.errors == 0
            && reclaim.p99_ms <= baseline.p99_ms * self.config.max_p99_ratio
    }

    /// Human-readable report with milliseconds for latency and bytes for RSS.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for phase in &self.phases {
            let label = match phase.phase {
                Phase::Warmup => "warmup",
                Phase::Baseline => "baseline",
                Phase::Reclaim => "reclaim",
                Phase::Cooldown => "cooldown",
            };
            let streams = [
                ("recall", Some(&phase.recall)),
                ("encode", phase.encode.as_ref()),
            ];
            for (verb, samples) in streams {
                if let Some(s) = samples {
                    let _ = writeln!(
                        out,
                        "{label} {verb} n={} late={} errors={} p50={:.3} p99={:.3} p99.9={:.3} max={:.3} ms",
                        s.count, s.late_issues, s.errors, s.p50_ms, s.p99_ms, s.p999_ms, s.max_ms,
                    );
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
        }
        let verdict = if self.recall_p99_pass() {
            "PASS"
        } else {
            "FAIL"
        };
        let _ = writeln!(
            out,
            "recall p99 ratio limit {:.3} [{verdict}]",
            self.config.max_p99_ratio
        );
        out
    }
}

async fn sample_rss(endpoint: Option<SocketAddr>, timeline: &Timeline) -> [Option<Rss>; 4] {
    let mut samples = [None; 4];
    let Some(endpoint) = endpoint else {
        return samples;
    };
    for (window, sample) in timeline.0[1..].iter().zip(&mut samples[1..]) {
        if window.start == window.end {
            continue;
        }
        let mut ticks = interval_at(window.start, SECOND);
        ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
        while tokio::time::timeout_at(window.end, ticks.tick())
            .await
            .is_ok()
        {
            let now = Instant::now();
            if now >= window.end {
                break;
            }
            let deadline = window.end.min(now + SECOND);
            let scrape = PrometheusMetrics::scrape(endpoint);
            let bytes = tokio::time::timeout_at(deadline, scrape)
                .await
                .ok()
                .and_then(Result::ok)
                .and_then(|metrics| metrics.get(RSS_METRIC));
            if let Some(bytes) = bytes {
                let bytes = bytes as u64;
                let rss = sample.get_or_insert(Rss::default());
                rss.max_bytes = rss.max_bytes.max(bytes);
                rss.end_bytes = bytes;
            }
        }
    }
    samples
}

async fn trigger_reclaim(admin: &AdminClient, window: Window, every: Duration) -> ReclaimCalls {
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
        let result = timeout(remaining.min(REQUEST_TIMEOUT), admin.post_empty(RUN_NOW)).await;
        if !matches!(result, Ok(Ok(response)) if response.is_success()) {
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
/// The returned recall space contains both live and dead frames for reclaim.
pub async fn prepare_reclaim_corpus(
    endpoint: SocketAddr,
    minter: &KeyMinter,
    memories: usize,
    spaces: usize,
) -> Result<Uuid, OpenLoopError> {
    if spaces == 0 || memories / 2 < spaces {
        return Err(OpenLoopError::Config(
            "preparation requires at least one space and at least two memories per space",
        ));
    }
    let recall_space = Uuid::from_bytes(new_id());
    let mut clients = Vec::new();
    let mut forgotten = Vec::new();
    for index in 0..spaces {
        let space = if index == 0 {
            recall_space
        } else {
            Uuid::from_bytes(new_id())
        };
        clients.push(connect(endpoint, minter, space).await?);
    }

    for i in 0..memories {
        let index = i % spaces;
        let response = clients[index]
            .encode(
                &EncodeBuilder::new(LoadGenerator::memory(i))
                    .wait_derived()
                    .build(),
            )
            .await?;
        if (i / spaces) % 2 == 1 {
            forgotten.push((index, response.memory_id));
        }
    }
    for (index, id) in forgotten {
        clients[index]
            .forget(&ForgetBuilder::new(id).hard().build())
            .await?;
    }
    for client in clients {
        client.close().await?;
    }
    Ok(recall_space)
}

/// Benchmark a populated recall space. Writes use a fresh space in the same namespace.
/// The caller must keep scheduled reclaim idle outside the reclaim window.
pub async fn run_reclaim_latency(
    endpoint: SocketAddr,
    minter: &KeyMinter,
    admin: &AdminClient,
    recall_space: Uuid,
    cfg: &OpenLoopConfig,
) -> Result<OpenLoopReport, OpenLoopError> {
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
    if !cfg.max_p99_ratio.is_finite() || cfg.max_p99_ratio <= 0.0 {
        return Err(OpenLoopError::Config(
            "p99 ratio limit must be finite and positive",
        ));
    }
    if !admin.has_secret() {
        return Err(OpenLoopError::Config(
            "reclaim requires BRAIN_EVAL_ADMIN_SECRET",
        ));
    }
    let recall = connect(endpoint, minter, recall_space).await?;
    let encode_space = (cfg.encode_rate > 0).then(|| Uuid::from_bytes(new_id()));
    let encode = match encode_space {
        Some(space) => Some(connect(endpoint, minter, space).await?),
        None => None,
    };
    let timeline = Timeline::new(Instant::now(), cfg)?;
    let op = |issue: Issue| {
        let recall = &recall;
        let encode = encode.as_ref();
        async move {
            match issue.verb {
                Verb::Recall => {
                    let cue = LoadGenerator::cue(issue.sequence as usize);
                    let req = RecallBuilder::new(cue)
                        .max_results(10)
                        .include_text(false)
                        .build();
                    recall.recall(&req).await.is_ok()
                }
                Verb::Encode => {
                    let text = format!(
                        "Reclaim latency write {}: {}",
                        issue.sequence,
                        LoadGenerator::memory(issue.sequence as usize)
                    );
                    let req = EncodeBuilder::new(text).build();
                    encode
                        .expect("enabled encode stream")
                        .encode(&req)
                        .await
                        .is_ok()
                }
            }
        }
    };
    let (samples, rss, calls) = tokio::join!(
        drive(&timeline, cfg, op),
        sample_rss(cfg.metrics_endpoint, &timeline),
        trigger_reclaim(admin, timeline.0[2], cfg.reclaim_every),
    );
    let phases = std::array::from_fn(|index| {
        let index = index + 1;
        let phase = PHASES[index];
        PhaseReport {
            phase,
            recall: samples[index][0].report(),
            encode: encode_space.map(|_| samples[index][1].report()),
            rss: rss[index],
            run_now: if phase == Phase::Reclaim {
                calls
            } else {
                ReclaimCalls::default()
            },
        }
    });
    recall.close().await?;
    if let Some(client) = encode {
        client.close().await?;
    }
    Ok(OpenLoopReport {
        config: cfg.clone(),
        recall_space,
        encode_space,
        phases,
    })
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use tokio::time::sleep;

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
            .map(|issue| ((issue.due - start).as_millis(), PHASES[issue.phase]))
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
        let samples = drive(&timeline, &cfg, |issue| async move {
            if issue.sequence == 0 {
                sleep(Duration::from_millis(200)).await;
            }
            true
        })
        .await;
        let baseline = &samples[1][0];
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
        let samples = drive(&timeline, &cfg, |_| async {
            active.set(active.get() + 1);
            peak.set(peak.get().max(active.get()));
            sleep(Duration::from_millis(25)).await;
            active.set(active.get() - 1);
            false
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

    #[test]
    fn report_round_trips_and_checks_recall_p99_ratio() {
        let phases = std::array::from_fn(|index| PhaseReport {
            phase: PHASES[index + 1],
            recall: StreamReport {
                count: 10,
                late_issues: 1,
                errors: 0,
                p50_ms: 2.0,
                p99_ms: if index == 1 { 12.0 } else { 10.0 },
                p999_ms: 13.0,
                max_ms: 13.0,
            },
            encode: None,
            rss: Some(Rss {
                max_bytes: 100,
                end_bytes: 90,
            }),
            run_now: ReclaimCalls {
                made: u64::from(index == 1),
                failed: 0,
            },
        });
        let mut report = OpenLoopReport {
            config: OpenLoopConfig::default(),
            recall_space: Uuid::nil(),
            encode_space: None,
            phases,
        };
        assert!(report.recall_p99_pass());
        let json = serde_json::to_string(&report).unwrap();
        assert_eq!(
            serde_json::from_str::<OpenLoopReport>(&json).unwrap(),
            report
        );
        report.phases[1].recall.p99_ms = 12.125;
        assert!(!report.recall_p99_pass());
        report.phases[1].recall.p99_ms = 11.0;
        report.phases[1].recall.errors = 1;
        assert!(!report.recall_p99_pass());
        report.phases[1].recall.errors = 0;
        report.phases[1].run_now.failed = 1;
        assert!(!report.recall_p99_pass());
    }
}
