use std::cell::Cell;

use brain_db_sdk::wire::types::ErrorCodeWire;
use tokio::time::{sleep, sleep_until, Instant};

use super::reclaim::{
    measure_reclaim, BoundaryScrape, CounterSample, ReclaimActivity, ReclaimCalls, ReclaimCounters,
    ReclaimWork, Rss,
};
use super::report::StreamReport;
use super::run::validate_config;
use super::schedule::{
    drive, due_offset, issue_with_admission_retry, Samples, Schedule, Timeline, Verb,
};
use super::*;
use crate::client::metrics::PrometheusMetrics;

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
