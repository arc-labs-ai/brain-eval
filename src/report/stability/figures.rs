//! Per-figure stability recording for the headline, dimension and capability families.

use std::collections::BTreeMap;

use crate::bench::capability::Capability;
use crate::bench::score::metrics::{CapabilityCoverage, CapabilityMetrics, EvalMetrics};
use crate::bench::score::stats::{metric_stability, MetricStability, StabilityReport};

type HeadlineExtractor = fn(&EvalMetrics) -> Option<f64>;
type CapabilityExtractor = fn(&CapabilityMetrics) -> Option<f64>;
type HeadlineExtractorTable = [(&'static str, HeadlineExtractor); 9];
type CapabilityExtractorTable = [(&'static str, CapabilityExtractor); 6];

/// Record a figure under its spread, or under the reason it has none.
///
/// `observations` carries one slot per repetition so a figure only some
/// repetitions produced is counted honestly rather than silently shortened.
fn record(
    figures: &mut BTreeMap<String, MetricStability>,
    unbounded: &mut BTreeMap<String, String>,
    name: &str,
    observations: &[Option<f64>],
    tolerance: f64,
) {
    match metric_stability(observations, tolerance) {
        Some(metric) => {
            figures.insert(name.to_owned(), metric);
        }
        None => {
            unbounded.insert(
                name.to_owned(),
                "no repetition produced this figure".to_owned(),
            );
        }
    }
}

pub fn add_headline<'a>(
    stability: &mut StabilityReport,
    metrics: impl Iterator<Item = &'a EvalMetrics> + Clone,
    tolerance: f64,
) {
    let headline: HeadlineExtractorTable = [
        ("accuracy", |metrics| metrics.accuracy),
        ("context_recall", |metrics| {
            metrics.context_recall.as_ref().map(|m| m.supported_rate)
        }),
        // The precision of answers the router COMMITTED to — described in
        // `AnswerShapeMetrics` as the hard invariant, and published as a bare
        // number. It belongs in the accuracy family, not beside the latency
        // figures a repetition cannot bound.
        ("committed_precision", |metrics| {
            metrics.answer_shape.committed_precision
        }),
        ("recall_at_1", |metrics| {
            metrics.retrieval.as_ref().map(|m| m.recall_at_1)
        }),
        ("recall_at_5", |metrics| {
            metrics.retrieval.as_ref().map(|m| m.recall_at_5)
        }),
        ("recall_at_10", |metrics| {
            metrics.retrieval.as_ref().map(|m| m.recall_at_10)
        }),
        ("ndcg_at_5", |metrics| {
            metrics.retrieval.as_ref().and_then(|m| m.ndcg_at_5)
        }),
        ("ndcg_at_10", |metrics| {
            metrics.retrieval.as_ref().and_then(|m| m.ndcg_at_10)
        }),
        ("mrr", |metrics| metrics.retrieval.as_ref().map(|m| m.mrr)),
    ];
    for (name, extract) in headline {
        let observations: Vec<Option<f64>> = metrics.clone().map(extract).collect();
        record(
            &mut stability.headline,
            &mut stability.unbounded,
            name,
            &observations,
            tolerance,
        );
    }
}

/// Per-dimension accuracy across repetitions.
///
/// The dimension set is the UNION over repetitions, not the first report's
/// keys: a dimension whose every question went ungraded in one repetition
/// still exists, and keying off one report would hide that it moved.
pub fn add_dimensions<'a>(
    stability: &mut StabilityReport,
    metrics: impl Iterator<Item = &'a EvalMetrics> + Clone,
    tolerance: f64,
) {
    let mut tags: Vec<&str> = metrics
        .clone()
        .flat_map(|metrics| metrics.per_dimension.keys().map(String::as_str))
        .collect();
    tags.sort_unstable();
    tags.dedup();
    for tag in tags {
        let observations: Vec<Option<f64>> = metrics
            .clone()
            .map(|metrics| metrics.per_dimension.get(tag).and_then(|d| d.accuracy))
            .collect();
        record(
            &mut stability.per_dimension,
            &mut stability.unbounded,
            tag,
            &observations,
            tolerance,
        );
    }
}

/// One capability's metrics within one repetition, or `None` when that
/// repetition did not report the axis at all.
fn capability_of(metrics: &EvalMetrics, cap: Capability) -> Option<&CapabilityMetrics> {
    metrics.per_capability.iter().find(|m| m.capability == cap)
}

pub fn add_capabilities<'a>(
    stability: &mut StabilityReport,
    first: &EvalMetrics,
    metrics: impl Iterator<Item = &'a EvalMetrics> + Clone,
    tolerance: f64,
) {
    let capability_metrics: CapabilityExtractorTable = [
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
    for capability in &first.per_capability {
        let cap = capability.capability;
        // An axis no question exercised has no figure to repeat. Saying that
        // once beats inserting an empty map a reader has to interpret.
        if capability.coverage == CapabilityCoverage::NotCovered {
            stability.unbounded.insert(
                format!("per_capability.{}", cap.id()),
                "no question exercised this capability".to_owned(),
            );
            continue;
        }
        let mut figures = BTreeMap::new();
        let mut unbounded = BTreeMap::new();
        let accuracy: Vec<Option<f64>> = metrics
            .clone()
            .map(|metrics| capability_of(metrics, cap).and_then(|m| m.accuracy))
            .collect();
        record(
            &mut figures,
            &mut unbounded,
            "accuracy",
            &accuracy,
            tolerance,
        );
        let context_recall: Vec<Option<f64>> = metrics
            .clone()
            .map(|metrics| {
                capability_of(metrics, cap)
                    .and_then(|m| m.context_recall.as_ref().map(|c| c.supported_rate))
            })
            .collect();
        record(
            &mut figures,
            &mut unbounded,
            "context_recall",
            &context_recall,
            tolerance,
        );
        for (name, extract) in capability_metrics {
            let observations: Vec<Option<f64>> = metrics
                .clone()
                .map(|metrics| capability_of(metrics, cap).and_then(extract))
                .collect();
            record(&mut figures, &mut unbounded, name, &observations, tolerance);
        }
        for (name, reason) in unbounded {
            stability
                .unbounded
                .insert(format!("per_capability.{}.{name}", cap.id()), reason);
        }
        stability
            .per_capability
            .insert(cap.id().to_owned(), figures);
    }
}
