//! Stability rendering: figure spreads, their basis, and the rows beneath capability and dimension figures.

use std::fmt::Write as _;

use crate::bench::config::RepeatScope;
use crate::bench::report::format::esc;
use crate::bench::report::shape::BenchmarkReport;
use crate::bench::report::stability::{
    stability_scope_note, stability_verdict_label, UNGATED_FIGURES,
};
use crate::bench::score::stats::{MetricStability, SpreadBasis, StabilityReport, StabilityVerdict};

/// CSS suffix for a figure's spread basis, so a point estimate, an observed
/// range and a run-to-run band are three different colours rather than three
/// words a reader has to notice.
const fn basis_tone(basis: SpreadBasis) -> &'static str {
    match basis {
        SpreadBasis::Point => "point",
        SpreadBasis::Range => "range",
        SpreadBasis::Band => "band",
    }
}

/// The repetitions that produced no value for one figure.
///
/// A figure observed in two of five repetitions carries a two-sample spread,
/// and the basis beside it is classified from those two — not from the run's
/// repetition count, which the scope note states. Empty when every repetition
/// produced the figure.
fn missing_repetitions(metric: &MetricStability) -> String {
    if metric.missing == 0 {
        return String::new();
    }
    format!(
        "<span class=\"missing\">{} of {} repetitions produced no value</span>",
        metric.missing,
        metric.samples() + metric.missing
    )
}

/// The basis of a figure's spread, carrying the band's own interval wherever
/// the repetition count supports one.
///
/// A band figure supports a claim a range figure does not: the metric is
/// expected to wander within `mean ± z·stddev` across repetitions, where a
/// range reports only the two extremes that happened to be drawn.
///
/// Keyed on the band, not on the basis label, so a figure read back from an
/// archived report as `Band` with no band degrades to the basis name rather
/// than printing an interval it cannot support.
fn spread_basis(metric: &MetricStability) -> String {
    metric.band.map_or_else(
        || format!("<span class=\"chip b-{}\">{}</span>", basis_tone(metric.basis), esc(metric.basis.id())),
        |band| {
            format!(
                "<span class=\"chip b-band\">band</span> <span class=\"band\">{:.4} ±{:.4} (mean ± {}σ)</span>",
                band.mean,
                band.z * band.stddev,
                band.z
            )
        },
    )
}

/// One row for a figure that carries a spread.
fn bounded_row(
    h: &mut String,
    name: &str,
    metric: &MetricStability,
    scope: RepeatScope,
    is_signal: bool,
) {
    let tone = basis_tone(metric.basis);
    let signal = if is_signal {
        " <span class=\"chip signal\">signal</span>"
    } else {
        ""
    };
    let _ = write!(
        h,
        "<tr class=\"bounded s-{tone}\"><th>{}{signal}</th><td>{:?}</td><td>{:.4}</td>\
         <td>{:.4}</td><td>{}{}</td><td>{}</td></tr>",
        esc(name),
        metric.repetitions,
        metric.spread,
        metric.median,
        spread_basis(metric),
        missing_repetitions(metric),
        esc(stability_verdict_label(
            scope,
            metric.verdict == StabilityVerdict::Stable
        ))
    );
}

/// One row for a published figure that carries no spread, with the reason it
/// has none. An unbounded figure rendered like a bounded one reads as the
/// steadier number, which is what this row refuses.
fn unbounded_row(h: &mut String, name: &str, reason: &str) {
    let _ = write!(
        h,
        "<tr class=\"unbounded s-none\"><th>{}</th>\
         <td colspan=\"5\" class=\"nospread\"><span class=\"chip b-none\">NO SPREAD</span> {}</td></tr>",
        esc(name),
        esc(reason)
    );
}

const STABILITY_HEAD: &str = "<div class=\"tbl-wrap\"><table class=\"stab\"><thead><tr>\
    <th>figure</th><th>repetitions</th><th>spread</th><th>median</th><th>basis</th>\
    <th>verdict</th></tr></thead><tbody>";

/// The stability block: every published figure with its spread and the basis
/// that spread rests on, the question-sampling interval on the headline
/// accuracy, and the stated reason beside every figure that carries no spread.
pub fn stability_section(h: &mut String, report: &BenchmarkReport, stability: &StabilityReport) {
    let _ = write!(
        h,
        "<section class=\"panel\"><h2>{}</h2><p class=\"note\">Each figure shows every repetition, spread, and median. The verdict bounds only the stated scope; an unstable figure must not be quoted.</p>",
        esc(stability.scope.stability_heading())
    );
    let _ = write!(
        h,
        "<p class=\"note\">scope: {}</p>",
        // `StabilityReport::repetitions` is the count of reports actually
        // merged. `Comparability::repetitions` is the published sub-run's own
        // metadata, which reads `1` on a read-scope stability run.
        esc(&stability_scope_note(
            stability.scope,
            stability.repetitions
        ))
    );
    // The other axis of uncertainty on the accuracy above, and on the LoCoMo
    // corpus the wider of the two: it bounds which QUESTIONS were asked rather
    // than which repetition was quoted. The two add, and a reader setting the
    // headline against a published baseline needs both. This is the report's
    // only rendering of it — the competitor table points here.
    if let Some(ci) = stability.accuracy_sampling_ci {
        let _ = write!(
            h,
            "<p class=\"note sampling\">question sampling: accuracy {:.4}, {:.0}% CI ±{:.4} ([{:.4}, {:.4}], {} resamples) — bounds which QUESTIONS were asked, not which repetition; repeating the run does not shrink it</p>",
            ci.point,
            ci.level * 100.0,
            ci.half_width(),
            ci.lower,
            ci.upper,
            ci.resamples
        );
    }
    // Which of the figures below is the one the benchmark asks to be judged
    // on, and what that figure's spread supports. The retrieval block names the
    // METRIC; without this line a reader quoting the headline cannot tell which
    // of these spreads bounds it, or whether it is bounded at all. A run with
    // no LLM judge bounds no `context_recall`, which is the default signal
    // metric, so the unbounded branch is the common one.
    match stability
        .signal_figure
        .as_deref()
        .and_then(|key| stability.headline.get(key).map(|metric| (key, metric)))
    {
        Some((key, metric)) => {
            let _ = write!(
                h,
                "<p class=\"note\">signal figure: <b>{}</b> bounds the declared signal metric ({}) — {}</p>",
                esc(key),
                esc(report.meta.signal_metric.label()),
                esc(&metric.spread_statement())
            );
        }
        None => {
            let _ = write!(
                h,
                "<p class=\"note\"><span class=\"chip b-none\">NO SPREAD</span> signal figure: the declared signal metric ({}) is not among the bounded figures below.</p>",
                esc(report.meta.signal_metric.label())
            );
        }
    }
    h.push_str(STABILITY_HEAD);
    for (name, metric) in &stability.headline {
        bounded_row(
            h,
            name,
            metric,
            stability.scope,
            stability.signal_figure.as_deref() == Some(name.as_str()),
        );
    }
    // A dimension the published run has no row for. The gate keys over the
    // UNION of the repetitions' tags, so a tag only a later repetition
    // produced carries a spread with no row of the per-dimension table to sit
    // beneath — and `is_unstable` counts it, so it can refuse the run from a
    // place no reader can see.
    for (tag, metric) in &stability.per_dimension {
        if report.metrics.per_dimension.contains_key(tag.as_str()) {
            continue;
        }
        bounded_row(h, tag, metric, stability.scope, false);
    }
    // Every published figure carries a spread or the reason it has none, or a
    // figure with neither reads as the steadier number. The per-capability
    // axes and the dimension tags are named beside their own tables, and the
    // families in `UNGATED_FIGURES` are named by the scope note above. A
    // dimension the published run has no row for stays here, because there is
    // no row for it to sit beside.
    for (figure, reason) in &stability.unbounded {
        if figure.starts_with("per_capability.")
            || report.metrics.per_dimension.contains_key(figure.as_str())
            || UNGATED_FIGURES
                .iter()
                .any(|(family, _)| *family == figure.as_str())
        {
            continue;
        }
        unbounded_row(h, figure, reason);
    }
    h.push_str("</tbody></table></div>");
    h.push_str("<p class=\"note\">Per-capability and per-dimension spreads are rendered beside their own figures, in the tables below.</p>");
    h.push_str("</section>");
}

/// The spreads for one capability axis, in a row beneath the axis's own
/// figures: every figure the axis publishes carries a spread or the reason it
/// has none, and an axis no question exercised says so once.
pub fn capability_stability_row(
    h: &mut String,
    report: &BenchmarkReport,
    id: &str,
    columns: usize,
) {
    let Some(stability) = &report.stability else {
        return;
    };
    let mut rows = String::new();
    if let Some(figures) = stability.per_capability.get(id) {
        for (name, metric) in figures {
            bounded_row(&mut rows, name, metric, stability.scope, false);
        }
    }
    let prefix = format!("per_capability.{id}.");
    for (figure, reason) in &stability.unbounded {
        if let Some(name) = figure.strip_prefix(prefix.as_str()) {
            unbounded_row(&mut rows, name, reason);
        }
    }
    let axis_reason = stability.unbounded.get(&format!("per_capability.{id}"));
    if rows.is_empty() && axis_reason.is_none() {
        return;
    }
    let _ = write!(h, "<tr class=\"cap-stab\"><td colspan=\"{columns}\">");
    if let Some(reason) = axis_reason {
        let _ = write!(
            h,
            "<p class=\"note\"><span class=\"chip b-none\">NO SPREAD</span> {}</p>",
            esc(reason)
        );
    }
    if !rows.is_empty() {
        h.push_str(STABILITY_HEAD);
        h.push_str(&rows);
        h.push_str("</tbody></table></div>");
    }
    h.push_str("</td></tr>");
}

/// One dimension tag's spread, in a row beneath its own accuracy row.
///
/// This table is where a reader meets these accuracies, so it is where their
/// bounds belong; the headline block prints neither. The row names no metric:
/// `DimensionMetrics` carries accuracy only, and naming it would imply a
/// second figure exists.
pub fn dimension_stability_row(h: &mut String, stability: Option<&StabilityReport>, tag: &str) {
    let Some(stability) = stability else {
        return;
    };
    let mut rows = String::new();
    if let Some(metric) = stability.per_dimension.get(tag) {
        bounded_row(&mut rows, "stability", metric, stability.scope, false);
    } else if let Some(reason) = stability.unbounded.get(tag) {
        unbounded_row(&mut rows, "stability", reason);
    } else {
        return;
    }
    h.push_str("<tr class=\"cap-stab\"><td colspan=\"3\">");
    h.push_str(STABILITY_HEAD);
    h.push_str(&rows);
    h.push_str("</tbody></table></div></td></tr>");
}
