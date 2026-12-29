//! Flag-to-config mapping for acceptance and soak.

use std::net::SocketAddr;
use std::time::Duration;

use super::system::{acceptance_config, planned_samples, soak_config};
use brain_eval::cli::DEFAULT_ENDPOINT;

fn ep() -> SocketAddr {
    DEFAULT_ENDPOINT
        .parse()
        .expect("default endpoint literal parses")
}

#[test]
fn full_flag_selects_full_scale_with_storage_and_chaos_gates() {
    let cfg = acceptance_config(ep(), true);
    // The full-scale config is the only one that reaches these gates.
    assert!(cfg.run_storage, "full-scale must enable the storage gate");
    assert!(cfg.run_chaos, "full-scale must enable the chaos gate");
    // Sanity: it is the reference-scale ingest, not the smoke ingest.
    assert_eq!(cfg.scale.ingest_n, 1_000_000);
}

#[test]
fn default_no_flag_is_smoke_without_storage_or_chaos() {
    let cfg = acceptance_config(ep(), false);
    assert!(!cfg.run_storage, "smoke must not run the storage gate");
    assert!(!cfg.run_chaos, "smoke must not run the chaos gate");
    assert_eq!(cfg.scale.ingest_n, 200);
}

#[test]
fn the_reference_soak_is_gated_strictly_and_the_smoke_is_not() {
    let smoke = soak_config(false, None);
    let reference = soak_config(true, None);

    // The defect this closes: a long soak inherited the smoke's floor and
    // tolerances, which are calibrated for a five-second run.
    assert!(
        reference.recall_floor > smoke.recall_floor,
        "reference floor {} must be stricter than the smoke's {}",
        reference.recall_floor,
        smoke.recall_floor
    );
    assert!(
        reference.max_latency_drift < smoke.max_latency_drift,
        "reference drift tolerance {} must be tighter than the smoke's {}",
        reference.max_latency_drift,
        smoke.max_latency_drift
    );
    assert!(
        reference.max_rss_growth < smoke.max_rss_growth,
        "reference RSS tolerance {} must be tighter than the smoke's {}",
        reference.max_rss_growth,
        smoke.max_rss_growth
    );
    assert_eq!(reference.duration, Duration::from_secs(48 * 60 * 60));
    assert_eq!(smoke.duration, Duration::from_secs(5));
}

#[test]
fn the_duration_override_does_not_relax_the_reference_thresholds() {
    let reference = soak_config(true, None);
    let shortened = soak_config(true, Some(300));

    assert_eq!(shortened.duration, Duration::from_secs(300));
    assert_eq!(shortened.recall_floor, reference.recall_floor);
    assert_eq!(shortened.max_rss_growth, reference.max_rss_growth);
    assert_eq!(shortened.max_latency_drift, reference.max_latency_drift);
    assert_eq!(shortened.sample_every, reference.sample_every);
    // And the override still applies to the smoke.
    assert_eq!(soak_config(false, Some(7)).duration, Duration::from_secs(7));
}

#[test]
fn a_shortened_reference_run_cannot_sample_enough_to_judge_a_trend() {
    // Why `soak_cmd` prints the sample count and the caveat: 300 s at one
    // sample per 5 minutes is a single sample, and the drift and leak
    // guards report PASS when a run gave them too few to compare.
    assert_eq!(planned_samples(&soak_config(true, Some(300))), 1);
    assert_eq!(planned_samples(&soak_config(true, None)), 576);
    assert_eq!(planned_samples(&soak_config(false, None)), 5);
}
