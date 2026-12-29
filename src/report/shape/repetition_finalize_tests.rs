use super::{BenchmarkMeta, BenchmarkReport};
use crate::bench::config::RepeatScope;
use crate::bench::score::metrics::compute_full_metrics;
use crate::bench::score::stats::StabilityReport;

#[test]
fn repetition_finalize_uses_actual_summary_count() {
    let meta = BenchmarkMeta::new("test", "Test", "", "heuristic", 0)
        .with_repeat_and_top_k(1, 25)
        .expect("raw fixture assembly");
    let report = BenchmarkReport::build(
        meta,
        compute_full_metrics(&[], &[]),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .expect("raw fixture assembly");
    let report = report.with_stability_fixture(StabilityReport {
        scope: RepeatScope::Full,
        repetitions: 3,
        ..StabilityReport::default()
    });
    assert_eq!(report.meta.repetitions, 3);
    assert_eq!(report.comparability.repetitions, 3);
    assert_eq!(report.stability.as_ref().unwrap().repetition_count(), 3);
    assert_eq!(report.meta.top_k, 25);
}
#[test]
fn repeated_full_scope_verdict_tracks_observed_count() {
    let base = || {
        BenchmarkReport::build(
            BenchmarkMeta::new("test", "Test", "", "llm:openai:model@v1", 0)
                .repetition_fixture(RepeatScope::Full, 1),
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly")
    };
    let initial = base();
    assert!(initial.comparability.verdict.contains("unrepeated"));
    let notes = initial.comparability.compliance_notes.clone();
    let limit = initial.comparability.leaderboard_limit.clone();
    let repeated = initial.with_stability_fixture(StabilityReport {
        scope: RepeatScope::Full,
        repetitions: 3,
        ..StabilityReport::default()
    });
    assert!(repeated.is_cross_comparable());
    assert!(repeated
        .comparability
        .verdict
        .starts_with("cross-comparable"));
    assert!(!repeated.comparability.verdict.contains("unrepeated"));
    assert_eq!(repeated.comparability.repetitions, 3);
    assert_eq!(repeated.comparability.compliance_notes, notes);
    assert_eq!(repeated.comparability.leaderboard_limit, limit);
    let unrepeated = base().with_stability_fixture(StabilityReport {
        scope: RepeatScope::Full,
        repetitions: 1,
        ..StabilityReport::default()
    });
    assert!(!unrepeated.is_cross_comparable());
    assert!(unrepeated.comparability.verdict.contains("unrepeated"));
}
