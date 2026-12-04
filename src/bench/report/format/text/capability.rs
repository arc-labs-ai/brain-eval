//! The per-capability tables.
//!
//! `capability_section` renders the seven axes into the written report, with
//! the stability spreads and the control-arm brackets beside them.
//! `capability_block` renders the same axes as a standalone string for
//! terminal output, and covers every axis in `Capability::ALL` whether the
//! run measured it or not.

use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::Write;

use super::values::{format_ndcg, missing_repetitions, spread_basis, stability_verdict};
use crate::bench::capability::Capability;
use crate::bench::report::shape::BenchmarkReport;

pub fn capability_section(f: &mut File, report: &BenchmarkReport) -> std::io::Result<()> {
    let m = &report.metrics;
    writeln!(f, "Per-capability")?;
    writeln!(f, "--------------")?;
    writeln!(
        f,
        "  {:<26} {:>7} {:>10} {:>12}  retrieval",
        "capability", "questions", "accuracy", "confidence"
    )?;
    for c in &m.per_capability {
        if c.count == 0 {
            writeln!(
                f,
                "  {:<26} {:>7} {:>10} {:>12}  not covered",
                c.capability.label(),
                0,
                "n/a",
                "n/a"
            )?;
            continue;
        }
        let confidence = if c.low_confidence { "low" } else { "normal" };
        let retrieval = c.retrieval.as_ref().map_or_else(
            || "n/a".to_owned(),
            |r| {
                format!(
                    "R@1 {:.3} R@5 {:.3} R@10 {:.3} NDCG@5 {} ({}/{}) NDCG@10 {} ({}/{}) MRR {:.3}",
                    r.recall_at_1,
                    r.recall_at_5,
                    r.recall_at_10,
                    format_ndcg(r.ndcg_at_5),
                    r.ndcg_at_5_count,
                    r.query_count,
                    format_ndcg(r.ndcg_at_10),
                    r.ndcg_at_10_count,
                    r.query_count,
                    r.mrr
                )
            },
        );
        writeln!(
            f,
            "  {:<26} {:>7} {:>10} {:>12}  {} (graded {})",
            c.capability.label(),
            c.count,
            c.accuracy
                .map_or("not covered".to_owned(), |value| format!("{value:.4}")),
            confidence,
            retrieval,
            c.graded_count
        )?;
        if let Some(stability) = &report.stability {
            if let Some(metrics) = stability.per_capability.get(c.capability.id()) {
                for (name, metric) in metrics {
                    writeln!(
                        f,
                        "    stability {name}: repetitions {:?}, spread {:.4}, median {:.4}, {}{}, {}",
                        metric.repetitions,
                        metric.spread,
                        metric.median,
                        spread_basis(metric),
                        missing_repetitions(metric),
                        stability_verdict(stability.scope, metric)
                    )?;
                }
            }
            // Every figure this axis publishes carries a spread or the reason
            // it has none. An axis no question exercised is named by the `not
            // covered` row above instead, which is the branch that skipped
            // this one.
            let prefix = format!("per_capability.{}.", c.capability.id());
            for (figure, reason) in &stability.unbounded {
                if let Some(name) = figure.strip_prefix(prefix.as_str()) {
                    writeln!(f, "    stability {name}: NO SPREAD — {reason}")?;
                }
            }
        }
        if let Some(context) = &c.context_recall {
            writeln!(
                f,
                "    context recall: {:.4} ({}/{})",
                context.supported_rate, context.n_supported, context.n_judged
            )?;
        }
    }
    if !report.arms.is_empty() {
        writeln!(
            f,
            "  control arms (floor | measured | ceiling | position; metric)"
        )?;
        let measured = report
            .arms
            .iter()
            .find(|a| a.arm == crate::bench::config::EvalArm::Measured);
        if let Some(measured) = measured {
            for bracket in &measured.brackets {
                let Some(c) = measured
                    .metrics
                    .per_capability
                    .iter()
                    .find(|x| x.capability == bracket.capability)
                else {
                    continue;
                };
                if c.count == 0 {
                    continue;
                }
                let value = |value: Option<f64>| {
                    value.map_or_else(|| "n/a".to_owned(), |value| format!("{value:.4}"))
                };
                let warning = bracket.at_or_below_floor;
                let metric = match bracket.metric {
                    Some(crate::bench::report::shape::CapabilityBracketMetric::Accuracy) => {
                        "accuracy"
                    }
                    Some(
                        crate::bench::report::shape::CapabilityBracketMetric::RetrievalRecallAt1,
                    ) => "retrieval_recall_at_1",
                    None => "unavailable (no judged accuracy or retrieval figure)",
                };
                writeln!(
                    f,
                    "    {:<26} {} | {} | {} | {}  ({}){}",
                    c.capability.label(),
                    value(bracket.floor),
                    value(bracket.measured),
                    value(bracket.ceiling),
                    bracket
                        .position
                        .map_or_else(|| "n/a".to_owned(), |p| format!("{p:.3}")),
                    metric,
                    if warning {
                        "  WARNING: memory contributed nothing on this axis"
                    } else {
                        ""
                    }
                )?;
            }
        }
    }
    writeln!(f)?;
    Ok(())
}

/// Render the seven-axis capability section for terminal output.
pub fn capability_block(report: &BenchmarkReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Per-capability");
    let _ = writeln!(out, "--------------");
    let _ = writeln!(
        out,
        "  {:<26} {:>7} {:>10} {:>12}  retrieval",
        "capability", "questions", "accuracy", "confidence"
    );
    for capability in Capability::ALL {
        let metrics = report
            .metrics
            .per_capability
            .iter()
            .find(|metrics| metrics.capability == capability);
        let Some(metrics) = metrics else {
            let _ = writeln!(
                out,
                "  {:<26} {:>7} {:>10} {:>12}  not covered",
                capability.label(),
                0,
                "n/a",
                "n/a"
            );
            continue;
        };
        if metrics.count == 0 {
            let _ = writeln!(
                out,
                "  {:<26} {:>7} {:>10} {:>12}  not covered",
                capability.label(),
                0,
                "n/a",
                "n/a"
            );
            continue;
        }
        let confidence = if metrics.low_confidence {
            "low"
        } else {
            "normal"
        };
        let retrieval = metrics.retrieval.as_ref().map_or_else(
            || "n/a".to_owned(),
            |retrieval| {
                format!(
                    "R@1 {:.3} R@5 {:.3} R@10 {:.3} NDCG@5 {} ({}/{}) NDCG@10 {} ({}/{}) MRR {:.3}",
                    retrieval.recall_at_1,
                    retrieval.recall_at_5,
                    retrieval.recall_at_10,
                    format_ndcg(retrieval.ndcg_at_5),
                    retrieval.ndcg_at_5_count,
                    retrieval.query_count,
                    format_ndcg(retrieval.ndcg_at_10),
                    retrieval.ndcg_at_10_count,
                    retrieval.query_count,
                    retrieval.mrr
                )
            },
        );
        let _ = writeln!(
            out,
            "  {:<26} {:>7} {:>10} {:>12}  {} (graded {})",
            capability.label(),
            metrics.count,
            metrics
                .accuracy
                .map_or("not covered".to_owned(), |value| format!("{value:.4}")),
            confidence,
            retrieval,
            metrics.graded_count
        );
        if let Some(context) = &metrics.context_recall {
            let _ = writeln!(
                out,
                "    context recall: {:.4} ({}/{})",
                context.supported_rate, context.n_supported, context.n_judged
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::bench::report::format::text::TextReporter;
    use crate::bench::report::shape::{BenchmarkMeta, BenchmarkReport};
    use crate::bench::score::metrics::compute_full_metrics;

    #[test]
    fn stdout_capability_block_lists_all_axes_as_not_covered() {
        let report = BenchmarkReport::build(
            BenchmarkMeta::new("test", "Test", "", "heuristic", 0),
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly");
        let block = TextReporter::capability_block(&report);
        for label in [
            "Fact recall",
            "Compositional inference",
            "Temporal reasoning",
            "Memory governance",
            "Personalization",
            "Context execution",
            "Safety / privacy",
        ] {
            assert!(block.contains(label), "missing capability {label}");
        }
        assert_eq!(block.matches("not covered").count(), 7);
    }
}
