use super::{
    task_completeness, BenchmarkMeta, BenchmarkReport, DerivationObservations, IngestObservations,
    TaskCompleteness,
};
use crate::bench::score::metrics::compute_full_metrics;

fn base() -> BenchmarkReport {
    BenchmarkReport::build(
        BenchmarkMeta::new("test", "Test", "", "heuristic", 0),
        compute_full_metrics(&[], &[]),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .expect("raw fixture assembly")
}

#[test]
fn finalized_publication_refuses_ingest_and_derivation_failures() {
    let clean = base()
        .with_task_completeness(task_completeness(&[], &[]))
        .expect("raw fixture assembly");
    assert!(clean.meets_publication_bar());
    let ingest = TaskCompleteness::from_observations(
        &[],
        &[],
        IngestObservations::new(1, Some("original ingest cause".to_owned())),
        DerivationObservations::default(),
    );
    let report = base()
        .with_task_completeness(ingest)
        .expect("raw fixture assembly");
    assert!(!report.meets_publication_bar());
    assert_eq!(
        report
            .meta
            .task_completeness
            .ingest_failure_cause
            .as_deref(),
        Some("original ingest cause")
    );
    assert!(report.comparability.verdict.contains("failed ingest"));
    let derivation = TaskCompleteness::from_observations(
        &[],
        &[],
        IngestObservations::default(),
        DerivationObservations::new(0, 0, 1).expect("representable derivation counts"),
    );
    let report = base()
        .with_task_completeness(derivation)
        .expect("raw fixture assembly");
    assert!(!report.meets_publication_bar());
    assert_eq!(
        report
            .meta
            .task_completeness
            .incomplete_derivation_unobserved,
        1
    );
    assert!(report
        .comparability
        .verdict
        .contains("lack successful extraction"));
}
