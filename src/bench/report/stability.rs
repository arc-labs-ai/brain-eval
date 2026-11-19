//! Assemble stability figures for repeated benchmark reports.
//!
//! This report-layer assembly collects headline and per-capability figures;
//! the arithmetic remains in [`crate::bench::score::stats`].

use std::collections::BTreeMap;

use crate::bench::config::RepeatScope;
use crate::bench::report::shape::BenchmarkReport;
use crate::bench::score::metrics::CapabilityMetrics;
use crate::bench::score::stats::{metric_stability, MetricStability, StabilityReport};

type HeadlineExtractor = fn(&BenchmarkReport) -> Option<f64>;
type CapabilityExtractor = fn(&CapabilityMetrics) -> Option<f64>;
type HeadlineExtractorTable = [(&'static str, HeadlineExtractor); 6];
type CapabilityExtractorTable = [(&'static str, CapabilityExtractor); 6];

/// State exactly which source of variance a stability figure bounds.
pub(crate) const fn stability_verdict_label(scope: RepeatScope, stable: bool) -> &'static str {
    match (scope, stable) {
        (RepeatScope::Read, true) => "read-stable only — bounds read variance over a single ingest; does NOT bound run-to-run ingest variance; do not quote as reproducible",
        (RepeatScope::Read, false) => "UNSTABLE — read repetitions bound only read variance over a single ingest; run-to-run ingest variance NOT covered; do not quote",
        (RepeatScope::Full, true) => "stable — full ingest + read repetitions",
        (RepeatScope::Full, false) => "UNSTABLE — full ingest + read repetitions; do not quote",
    }
}

/// State the scope covered by every stability figure in the text report.
pub(crate) fn stability_scope_note(scope: RepeatScope, repetitions: usize) -> String {
    match scope {
        RepeatScope::Read => "read-scope figures bound read variance over a single ingest; they do NOT bound run-to-run ingest variance; do not quote as reproducible".to_owned(),
        RepeatScope::Full => format!(
            "each figure is an ingest band across {repetitions} full ingests"
        ),
    }
}

/// Assemble headline and per-capability stability figures from repeated reports.
pub(crate) fn build_stability_report(
    reports: &[BenchmarkReport],
    tolerance: f64,
    scope: RepeatScope,
) -> StabilityReport {
    let mut stability = StabilityReport {
        scope,
        ..StabilityReport::default()
    };
    let add = |target: &mut BTreeMap<String, MetricStability>, name: &str, values: Vec<f64>| {
        if let Some(metric) = metric_stability(&values, tolerance) {
            target.insert(name.to_owned(), metric);
        }
    };
    add(
        &mut stability.headline,
        "accuracy",
        reports.iter().filter_map(|r| r.metrics.accuracy).collect(),
    );
    add(
        &mut stability.headline,
        "context_recall",
        reports
            .iter()
            .filter_map(|r| r.metrics.context_recall.as_ref().map(|m| m.supported_rate))
            .collect(),
    );
    let headline_retrieval: HeadlineExtractorTable = [
        ("recall_at_1", |r: &BenchmarkReport| {
            r.metrics.retrieval.as_ref().map(|m| m.recall_at_1)
        }),
        ("recall_at_5", |r: &BenchmarkReport| {
            r.metrics.retrieval.as_ref().map(|m| m.recall_at_5)
        }),
        ("recall_at_10", |r: &BenchmarkReport| {
            r.metrics.retrieval.as_ref().map(|m| m.recall_at_10)
        }),
        ("ndcg_at_5", |r: &BenchmarkReport| {
            r.metrics.retrieval.as_ref().and_then(|m| m.ndcg_at_5)
        }),
        ("ndcg_at_10", |r: &BenchmarkReport| {
            r.metrics.retrieval.as_ref().and_then(|m| m.ndcg_at_10)
        }),
        ("mrr", |r: &BenchmarkReport| {
            r.metrics.retrieval.as_ref().map(|m| m.mrr)
        }),
    ];
    for (name, value) in headline_retrieval {
        add(
            &mut stability.headline,
            name,
            reports.iter().filter_map(value).collect(),
        );
    }
    for capability in &reports[0].metrics.per_capability {
        let mut metrics = BTreeMap::new();
        let cap = capability.capability;
        add(
            &mut metrics,
            "accuracy",
            reports
                .iter()
                .filter_map(|r| {
                    r.metrics
                        .per_capability
                        .iter()
                        .find(|m| m.capability == cap)
                        .and_then(|m| m.accuracy)
                })
                .collect(),
        );
        add(
            &mut metrics,
            "context_recall",
            reports
                .iter()
                .filter_map(|r| {
                    r.metrics
                        .per_capability
                        .iter()
                        .find(|m| m.capability == cap)
                        .and_then(|m| m.context_recall.as_ref().map(|c| c.supported_rate))
                })
                .collect(),
        );
        let capability_retrieval: CapabilityExtractorTable = [
            ("recall_at_1", |m: &CapabilityMetrics| {
                m.retrieval.as_ref().map(|r| r.recall_at_1)
            }),
            ("recall_at_5", |m: &CapabilityMetrics| {
                m.retrieval.as_ref().map(|r| r.recall_at_5)
            }),
            ("recall_at_10", |m: &CapabilityMetrics| {
                m.retrieval.as_ref().map(|r| r.recall_at_10)
            }),
            ("ndcg_at_5", |m: &CapabilityMetrics| {
                m.retrieval.as_ref().and_then(|r| r.ndcg_at_5)
            }),
            ("ndcg_at_10", |m: &CapabilityMetrics| {
                m.retrieval.as_ref().and_then(|r| r.ndcg_at_10)
            }),
            ("mrr", |m: &CapabilityMetrics| {
                m.retrieval.as_ref().map(|r| r.mrr)
            }),
        ];
        for (name, value) in capability_retrieval {
            add(
                &mut metrics,
                name,
                reports
                    .iter()
                    .filter_map(|r| {
                        r.metrics
                            .per_capability
                            .iter()
                            .find(|m| m.capability == cap)
                            .and_then(value)
                    })
                    .collect(),
            );
        }
        stability
            .per_capability
            .insert(cap.id().to_owned(), metrics);
    }
    stability
}
