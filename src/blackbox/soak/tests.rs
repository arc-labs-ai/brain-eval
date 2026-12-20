use super::run::{drift_encode, drift_needle, PROBE};
use super::*;

fn sample(recall: f64, errors: u64, p99: f64, rss: Option<u64>) -> SoakSample {
    SoakSample {
        elapsed_s: 1,
        cumulative_encodes: 10,
        cumulative_recalls: 10,
        cumulative_errors: errors,
        recall_at_1: recall,
        p99_ms: p99,
        rss_bytes: rss,
    }
}

fn report(samples: Vec<SoakSample>) -> SoakReport {
    SoakReport {
        samples,
        total_encodes: 100,
        total_recalls: 100,
        total_errors: 0,
        recall_floor: 0.90,
        max_rss_growth: 1.10,
        max_latency_drift: 3.0,
    }
}

#[test]
fn healthy_requires_no_errors_and_recall_above_floor() {
    let ok = report(vec![
        sample(0.95, 0, 5.0, None),
        sample(0.93, 0, 5.0, None),
        sample(0.94, 0, 5.0, None),
    ]);
    assert!(ok.healthy());

    let drifted = report(vec![
        sample(0.95, 0, 5.0, None),
        sample(0.80, 0, 5.0, None),
        sample(0.94, 0, 5.0, None),
    ]);
    assert!(!drifted.healthy(), "recall below floor is unhealthy");

    let errored = SoakReport {
        total_errors: 3,
        ..ok.clone()
    };
    assert!(!errored.healthy(), "errors are unhealthy");
}

#[test]
fn latency_drift_beyond_tolerance_is_unhealthy() {
    // best 5ms, worst 30ms → 6× > 3× tolerance.
    let drifted = report(vec![
        sample(0.95, 0, 5.0, None),
        sample(0.95, 0, 10.0, None),
        sample(0.95, 0, 30.0, None),
    ]);
    assert!(!drifted.latency_ok());
    assert!(!drifted.healthy());

    // within 3×.
    let steady = report(vec![
        sample(0.95, 0, 5.0, None),
        sample(0.95, 0, 8.0, None),
        sample(0.95, 0, 12.0, None),
    ]);
    assert!(steady.latency_ok());
}

#[test]
fn rss_growth_beyond_tolerance_is_unhealthy() {
    // 100MiB → 200MiB = 2× > 1.10 tolerance.
    let leak = report(vec![
        sample(0.95, 0, 5.0, Some(100 << 20)),
        sample(0.95, 0, 5.0, Some(150 << 20)),
        sample(0.95, 0, 5.0, Some(200 << 20)),
    ]);
    assert!(!leak.rss_ok());
    assert!(!leak.healthy());

    // flat RSS.
    let flat = report(vec![
        sample(0.95, 0, 5.0, Some(100 << 20)),
        sample(0.95, 0, 5.0, Some(101 << 20)),
        sample(0.95, 0, 5.0, Some(102 << 20)),
    ]);
    assert!(flat.rss_ok());
}

#[test]
fn trend_guards_skip_with_too_few_samples() {
    // Two samples: trend guards don't engage even with a big jump.
    let r = report(vec![
        sample(0.95, 0, 5.0, Some(100 << 20)),
        sample(0.95, 0, 100.0, Some(500 << 20)),
    ]);
    assert!(r.latency_ok());
    assert!(r.rss_ok());
    assert!(r.healthy());
}

#[test]
fn empty_samples_is_not_healthy() {
    assert!(!report(vec![]).healthy());
}

/// Text ENCODE dedupes on `BLAKE3(text)`, so a marker set shared across
/// samples makes every sample after the first a no-op write and scores
/// the run's opening memories forever. Every sample must therefore
/// produce its own markers.
#[test]
fn drift_markers_are_fresh_at_every_sample() {
    let salt = "ab".repeat(16);
    let mut seen = std::collections::HashSet::new();
    for sample in 0..4 {
        for i in 0..PROBE {
            assert!(
                seen.insert(drift_needle(&salt, sample, i)),
                "sample {sample} item {i} reuses an earlier marker: the probe \
                 would re-encode deduplicated text and measure nothing"
            );
        }
    }
    assert_eq!(seen.len(), 4 * PROBE);
}

/// The whole probe text, not just the marker, has to differ per sample —
/// dedup keys on the encoded text, so an unchanged body still dedupes.
#[test]
fn drift_encode_text_differs_across_samples() {
    let salt = "cd".repeat(16);
    let first = drift_encode(&salt, 0, 3);
    let second = drift_encode(&salt, 1, 3);
    assert_ne!(
        first.text, second.text,
        "identical probe text across samples is deduplicated, not written"
    );
}

/// ENCODE acks before derivation, so the probe's own immediate recall
/// races the indexer unless the write waits for derivation.
#[test]
fn drift_encode_waits_for_derivation() {
    use brain_db_sdk::wire::types::WaitMode;
    let req = drift_encode(&"ef".repeat(16), 0, 0);
    assert_eq!(
        req.wait,
        WaitMode::Derived,
        "an Ack-only drift encode is recalled before it is indexed, so the \
         drift signal measures index lag instead of recall quality"
    );
}

/// The reference soak is the gate the module documents; its thresholds
/// must be the spec's, not the smoke's loose ones.
#[test]
fn reference_48h_is_long_and_strictly_gated() {
    let r = SoakConfig::reference_48h();
    let s = SoakConfig::smoke();

    assert_eq!(r.duration, Duration::from_secs(48 * 60 * 60));
    // Enough samples for the trend guards to engage at all.
    let samples = r.duration.as_secs() / r.sample_every.as_secs();
    assert!(
        samples >= MIN_TREND_SAMPLES as u64,
        "{samples} samples cannot engage the trend guards"
    );

    // recall@1 holds the committed floor, not the smoke's 0.5.
    assert!(
        r.recall_floor >= 0.97,
        "a two-day gate must hold the committed recall@1 floor, got {}",
        r.recall_floor
    );
    // The ≤ ~10% over-48h resource target.
    assert!(
        r.max_rss_growth <= 1.10,
        "RSS growth gate is not the 10% target"
    );
    // Strictly tighter than the smoke on every tolerance.
    assert!(r.recall_floor > s.recall_floor);
    assert!(r.max_rss_growth < s.max_rss_growth);
    assert!(r.max_latency_drift < s.max_latency_drift);
}
