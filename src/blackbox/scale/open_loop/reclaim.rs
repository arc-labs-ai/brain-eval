//! Frame-reclaim counters, RSS scrapes and reclaim triggering per phase.

use std::future::Future;
use std::net::SocketAddr;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::time::{interval_at, sleep_until, timeout, Instant, MissedTickBehavior};

use super::schedule::{Timeline, Window};
use super::{OpenLoopConfig, OpenLoopError, Phase, MEASURED_PHASES, REQUEST_TIMEOUT, SECOND};
use crate::client::metrics::PrometheusMetrics;

const RSS_METRIC: &str = "process_memory_resident_bytes";

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
pub struct Rss {
    pub max_bytes: u64,
    pub end_bytes: u64,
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
pub struct ReclaimCalls {
    pub made: u64,
    pub failed: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReclaimCounters {
    pub cycles: u64,
    pub processed: u64,
    pub errors: u64,
}

impl ReclaimCounters {
    pub fn from_metrics(metrics: &PrometheusMetrics) -> Option<Self> {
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

    pub fn delta(self, earlier: Self) -> Option<Self> {
        Some(Self {
            cycles: self.cycles.checked_sub(earlier.cycles)?,
            processed: self.processed.checked_sub(earlier.processed)?,
            errors: self.errors.checked_sub(earlier.errors)?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
pub struct ReclaimWork {
    pub cycles: u64,
    pub processed: u64,
    pub errors: u64,
    pub active_secs: u64,
}

#[derive(Clone, Copy, Default)]
pub struct PhaseMetrics {
    pub reclaim: ReclaimWork,
    pub rss: Option<Rss>,
    pub scrape_failures: u64,
    pub scrape_max_ms: f64,
    pub opening_snapshot_ms: f64,
    pub run_now: ReclaimCalls,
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

#[derive(Clone, Copy)]
pub struct CounterSample {
    pub at: Instant,
    pub counters: ReclaimCounters,
}

#[derive(Clone, Copy)]
pub struct BoundaryScrape {
    pub sample: CounterSample,
    pub elapsed: Duration,
    pub rss_bytes: Option<u64>,
}

pub struct ReclaimActivity {
    pub previous: CounterSample,
    pub elapsed: Duration,
}

impl ReclaimActivity {
    pub fn record(&mut self, sample: CounterSample) {
        if sample.counters.processed > self.previous.counters.processed {
            self.elapsed += sample.at.duration_since(self.previous.at);
        }
        self.previous = sample;
    }
}

pub async fn scrape_boundary(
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

pub async fn measure_reclaim<Scrape>(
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
