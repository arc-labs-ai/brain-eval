//! Open-loop issue schedule, in-flight bounds and per-stream latency samples.

use std::future::Future;
use std::time::Duration;

use brain_db_sdk::wire::types::ErrorCodeWire;
use brain_db_sdk::BrainError;
use futures::{stream::FuturesUnordered, StreamExt};
use hdrhistogram::Histogram;
use serde::{Deserialize, Serialize};
use tokio::time::{sleep_until, Instant};

use super::report::StreamReport;
use super::{OpenLoopConfig, OpenLoopError, Phase, PHASES, REQUEST_TIMEOUT};

#[derive(Clone, Copy)]
pub struct Window {
    pub start: Instant,
    pub end: Instant,
}

pub struct Timeline([Window; 4]);

impl Timeline {
    pub fn window(&self, phase: Phase) -> Window {
        self.0[phase.index()]
    }

    pub fn new(start: Instant, cfg: &OpenLoopConfig) -> Result<Self, OpenLoopError> {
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
pub enum Verb {
    Recall,
    Encode,
}

impl Verb {
    pub const fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy)]
pub struct Issue {
    pub due: Instant,
    pub phase: Phase,
    pub sequence: u64,
    pub verb: Verb,
}

pub struct Schedule<'a> {
    timeline: &'a Timeline,
    rate: u32,
    phase: Option<Phase>,
    sequence: u64,
    verb: Verb,
}

impl<'a> Schedule<'a> {
    pub fn new(timeline: &'a Timeline, rate: u32, verb: Verb) -> Self {
        Self {
            timeline,
            rate,
            phase: Some(Phase::Warmup),
            sequence: 0,
            verb,
        }
    }

    pub fn next_issue(&mut self) -> Option<Issue> {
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

pub fn due_offset(index: u64, rate: u32) -> Duration {
    let rate = u64::from(rate);
    let nanos = (index % rate) * 1_000_000_000 / rate;
    Duration::new(index / rate, nanos as u32)
}

pub struct Samples {
    pub latency: Histogram<u64>,
    pub late_issues: u64,
    pub errors: u64,
    pub first_error: Option<String>,
}

impl Samples {
    pub fn new() -> Self {
        Self {
            latency: Histogram::new_with_max(u64::MAX, 3).expect("valid histogram bounds"),
            late_issues: 0,
            errors: 0,
            first_error: None,
        }
    }

    pub fn record(&mut self, elapsed: Duration, late: bool, result: Result<(), String>) {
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

    pub fn report(&self) -> StreamReport {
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
pub struct Connections {
    pub stream_limit: u32,
    pub encode_stream_limit: Option<u32>,
    pub connection_count: usize,
}

impl Connections {
    pub fn new(stream_limit: u32, encode_stream_limit: Option<u32>) -> Self {
        Self {
            stream_limit,
            encode_stream_limit,
            connection_count: 1 + usize::from(encode_stream_limit.is_some()),
        }
    }

    pub fn caps(self, configured: usize) -> [usize; 2] {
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

pub async fn issue_with_admission_retry<F, Fut>(mut op: F) -> (bool, Result<(), String>)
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

pub async fn drive<F, Fut>(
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
