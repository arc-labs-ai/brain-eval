//! The per-capability table and its control-arm brackets.

use std::fmt::Write as _;

use super::cells::pct_bar_opt;
use super::spread::capability_stability_row;
use crate::bench::report::format::esc;
use crate::bench::report::shape::{BenchmarkReport, CapabilityBracketMetric};
use crate::bench::score::metrics::CapabilityMetrics;

/// One capability axis's retrieval cuts, with the NDCG population beside each
/// NDCG figure.
fn capability_retrieval(metrics: &CapabilityMetrics) -> String {
    metrics.retrieval.as_ref().map_or_else(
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
    )
}

fn format_ndcg(value: Option<f64>) -> String {
    value.map_or_else(|| "n/a".to_owned(), |score| format!("{score:.3}"))
}

/// The per-capability table: the seven memory axes, their spreads, and the
/// control-arm brackets.
///
/// `low_confidence` and a bracket at or below its floor are both refusals
/// about a single axis rather than about the run, so they are marked on the
/// row that carries the figure.
pub fn capability_section(h: &mut String, report: &BenchmarkReport) {
    let m = &report.metrics;
    if m.per_capability.is_empty() {
        return;
    }
    const COLUMNS: usize = 7;
    h.push_str("<section class=\"panel\"><h2>Per-capability</h2>");
    h.push_str(
        "<div class=\"tbl-wrap\"><table class=\"cap\"><thead><tr><th>capability</th>\
        <th>questions</th><th>graded</th><th>accuracy</th><th>confidence</th>\
        <th>context recall</th><th>retrieval</th></tr></thead><tbody>",
    );
    for c in &m.per_capability {
        if c.count == 0 {
            let _ = write!(
                h,
                "<tr class=\"cap-uncovered\"><th>{}</th><td class=\"num\">0</td>\
                 <td class=\"num\">0</td><td>not covered</td><td>n/a</td><td>n/a</td>\
                 <td>not covered</td></tr>",
                esc(c.capability.label())
            );
        } else {
            let confidence = if c.low_confidence {
                "<span class=\"chip b-none\">low</span>"
            } else {
                "<span class=\"chip b-band\">normal</span>"
            };
            let context = c.context_recall.as_ref().map_or_else(
                || "n/a".to_owned(),
                |context| {
                    format!(
                        "{:.4} ({}/{})",
                        context.supported_rate, context.n_supported, context.n_judged
                    )
                },
            );
            let _ = write!(
                h,
                "<tr><th>{}</th><td class=\"num\">{}</td><td class=\"num\">{}</td><td>{}</td>\
                 <td>{confidence}</td><td class=\"num\">{}</td><td class=\"ret\">{}</td></tr>",
                esc(c.capability.label()),
                c.count,
                c.graded_count,
                pct_bar_opt(c.accuracy),
                esc(&context),
                esc(&capability_retrieval(c))
            );
        }
        capability_stability_row(h, report, c.capability.id(), COLUMNS);
    }
    h.push_str("</tbody></table></div>");
    arms_block(h, report);
    h.push_str("</section>");
}

/// The control-arm brackets for the measured arm: what the run scores with no
/// memory at all, what it scores live, and what the oracle arm bounds it by.
fn arms_block(h: &mut String, report: &BenchmarkReport) {
    let Some(measured) = report
        .arms
        .iter()
        .find(|a| a.arm == crate::bench::config::EvalArm::Measured)
    else {
        return;
    };
    if measured.brackets.is_empty() {
        return;
    }
    h.push_str("<h3 class=\"stab-cap-head\">Control arms</h3>");
    h.push_str(
        "<div class=\"tbl-wrap\"><table class=\"cap\"><thead><tr><th>capability</th>\
        <th>floor</th><th>measured</th><th>ceiling</th><th>position</th><th>metric</th>\
        </tr></thead><tbody>",
    );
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
        let metric = match bracket.metric {
            Some(CapabilityBracketMetric::Accuracy) => "accuracy",
            Some(CapabilityBracketMetric::RetrievalRecallAt1) => "retrieval_recall_at_1",
            None => "unavailable (no judged accuracy or retrieval figure)",
        };
        // The report's most important single signal: memory contributed
        // nothing on this axis, so the measured figure is not evidence of
        // retrieval working at all.
        let (class, warning) = if bracket.at_or_below_floor {
            (
                " class=\"unbounded\"",
                " <span class=\"chip b-none\">memory contributed nothing on this axis</span>",
            )
        } else {
            ("", "")
        };
        let _ = write!(
            h,
            "<tr{class}><th>{}{warning}</th><td class=\"num\">{}</td><td class=\"num\">{}</td>\
             <td class=\"num\">{}</td><td class=\"num\">{}</td><td>{}</td></tr>",
            esc(c.capability.label()),
            value(bracket.floor),
            value(bracket.measured),
            value(bracket.ceiling),
            bracket
                .position
                .map_or_else(|| "n/a".to_owned(), |p| format!("{p:.3}")),
            esc(metric)
        );
    }
    h.push_str("</tbody></table></div>");
}
