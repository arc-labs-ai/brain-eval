//! HTML reporter — a single self-contained page for a benchmark run.
//!
//! Writes one `.html` file with all CSS inlined and no external requests, so
//! it opens straight from disk (or a CI artifact store) with no network. It
//! renders the same [`BenchmarkReport`] the JSON/text reporters do: the
//! headline metrics as stat cards, retrieval quality, per-dimension and
//! competitor tables, and a scrollable per-question ledger with a colour-coded
//! verdict on every row. Every dynamic string is HTML-escaped.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use super::{esc, format_judge_temperature, Reporter};
use crate::bench::config::RepeatScope;
use crate::bench::core::outcome::{AnswerKind, Verdict};
use crate::bench::report::format::honesty::{
    drain_caveat, publication_bar_refusal, quotation_refusal, Blocker, BlockerDetail,
    CompetitorComparison, ScoringRegime,
};
use crate::bench::report::run_report::RunReport;
use crate::bench::report::shape::{BenchmarkReport, CapabilityBracketMetric};
use crate::bench::report::stability::{
    stability_scope_note, stability_verdict_label, UNGATED_FIGURES,
};
use crate::bench::score::metrics::{CapabilityMetrics, DimensionMetrics};
use crate::bench::score::stats::{MetricStability, SpreadBasis, StabilityReport, StabilityVerdict};

/// Self-contained single-page HTML summary.
pub struct HtmlReporter;

impl HtmlReporter {
    /// Write the shareable report with the summary and exhaustive run evidence.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the report cannot be serialized or written.
    pub fn write_complete(
        &self,
        report: &BenchmarkReport,
        run_report: &RunReport,
        path: &Path,
    ) -> std::io::Result<()> {
        let mut destination = BufWriter::new(File::create(path)?);
        write_complete_page(report, run_report, &mut destination)
    }
}

fn write_complete_page(
    report: &BenchmarkReport,
    run_report: &RunReport,
    destination: &mut impl Write,
) -> std::io::Result<()> {
    destination.write_all(render_prefix(report).as_bytes())?;
    details::write(run_report, destination)?;
    destination.write_all(REPORT_FOOTER.as_bytes())?;
    destination.write_all(REPORT_CLOSE.as_bytes())?;
    destination.flush()
}

mod details;

impl Reporter for HtmlReporter {
    fn write(&self, report: &BenchmarkReport, path: &Path) -> std::io::Result<()> {
        let mut f = File::create(path)?;
        f.write_all(render(report).as_bytes())?;
        f.flush()?;
        Ok(())
    }
}

/// CSS class + label for a verdict (drives the row/chip colour).
fn verdict_class(v: Verdict) -> (&'static str, &'static str) {
    match v {
        Verdict::Correct => ("v-correct", "correct"),
        Verdict::Partial => ("v-partial", "partial"),
        Verdict::Incorrect => ("v-incorrect", "incorrect"),
        // Its own chip, not "incorrect". A retrieval-only run grades nothing,
        // and a report that renders that as a wall of failures is worse than
        // one that says plainly that no answer was judged.
        Verdict::NotJudged => ("v-notjudged", "not judged"),
    }
}

fn answer_kind_label(k: AnswerKind) -> &'static str {
    match k {
        AnswerKind::Single => "single",
        AnswerKind::Many => "many",
        AnswerKind::None => "none",
        AnswerKind::Error => "error",
    }
}

/// A percentage bar cell (0.0..=1.0) — a slim inline meter behind the number.
fn pct_bar(value: f64) -> String {
    let pct = (value.clamp(0.0, 1.0) * 100.0).round() as u32;
    format!(
        "<div class=\"bar\"><div class=\"bar-fill\" style=\"width:{pct}%\"></div>\
         <span class=\"bar-label\">{value:.4}</span></div>"
    )
}

fn pct_bar_opt(value: Option<f64>) -> String {
    value.map_or_else(|| "not covered".to_owned(), pct_bar)
}

fn latency(value: Option<u64>) -> String {
    value.map_or_else(|| "unavailable".to_owned(), |value| format!("{value} ms"))
}

fn rate(value: Option<f64>) -> String {
    value.map_or_else(|| "unavailable".to_owned(), |value| format!("{value:.4}"))
}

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
fn stability_section(h: &mut String, report: &BenchmarkReport, stability: &StabilityReport) {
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

/// A refusal: a fact that forbids quoting a figure on this page.
///
/// Tagged and toned so it cannot be skimmed past, because everything it bounds
/// is rendered below it.
fn refusal(h: &mut String, tag: &str, body_html: &str) {
    let _ = write!(
        h,
        "<div class=\"refusal\"><span class=\"tag\">{}</span>{body_html}</div>",
        esc(tag)
    );
}

/// A caveat that bounds what a figure means without forbidding it outright.
fn caution(h: &mut String, tag: &str, body_html: &str) {
    let _ = write!(
        h,
        "<div class=\"warn\"><span class=\"tag\">{}</span>{body_html}</div>",
        esc(tag)
    );
}

/// A condition that passed, stated once so its absence is not read as a gap.
fn cleared(h: &mut String, body_html: &str) {
    let _ = write!(h, "<div class=\"cleared\">{body_html}</div>");
}

/// The facts that bound every figure on this page, rendered above all of them.
///
/// A canary protocol, a run below the publication bar, a write path never
/// proven settled and dropped input each make the figures below something
/// other than a measurement, and this is the artifact someone opens without
/// ever seeing the text report.
fn run_integrity(h: &mut String, report: &BenchmarkReport) {
    let meta = &report.meta;
    let verdict = format!("<b>verdict</b> — {}", esc(&report.comparability.verdict));
    if report.is_cross_comparable() {
        cleared(h, &verdict);
    } else {
        refusal(h, "do not quote", &verdict);
    }
    if let Some(message) = publication_bar_refusal(report) {
        refusal(h, "publication", &esc(&message));
    }
    if let Some(drain) = report.drain.as_ref() {
        if !drain.flushed {
            refusal(h, "drain", &esc(&drain_caveat(drain)));
        }
    }

    // --- heuristic-fallback warning --------------------------------------
    if meta.judge_heuristic_fallbacks > 0 {
        let _ = write!(
            h,
            "<div class=\"warn\">⚠ {} question(s) fell back to the <b>heuristic</b> judge \
             (the LLM call failed or was unparseable) — accuracy is <b>not</b> fully LLM-judged.</div>",
            meta.judge_heuristic_fallbacks
        );
    }

    if let Some(extraction) = report.extraction.as_ref() {
        if let Some(caveat) = extraction.caveat() {
            caution(h, "extraction", &esc(&caveat));
        }
        if let Some(note) = extraction.drop_reason_note() {
            let _ = write!(h, "<div class=\"note\">{}</div>", esc(&note));
        }
    }
    // A read-only run's figures are bounded by an ingest it did not perform,
    // and the only record of that ingest is the corpus manifest.
    for caveat in &report.meta.corpus_caveats {
        caution(h, "corpus", &esc(caveat));
    }
    for note in &report.comparability.compliance_notes {
        let _ = write!(h, "<div class=\"note\">non-compliance: {}</div>", esc(note));
    }
}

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

/// The spreads for one capability axis, in a row beneath the axis's own
/// figures: every figure the axis publishes carries a spread or the reason it
/// has none, and an axis no question exercised says so once.
fn capability_stability_row(h: &mut String, report: &BenchmarkReport, id: &str, columns: usize) {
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
fn dimension_stability_row(h: &mut String, stability: Option<&StabilityReport>, tag: &str) {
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

/// The per-capability table: the seven memory axes, their spreads, and the
/// control-arm brackets.
///
/// `low_confidence` and a bracket at or below its floor are both refusals
/// about a single axis rather than about the run, so they are marked on the
/// row that carries the figure.
fn capability_section(h: &mut String, report: &BenchmarkReport) {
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

/// One run-level blocker as this page renders it: the claim, and the element of
/// this page that details it, marked up as code the way the page marks up every
/// other identifier. The text report writes the same claim with the identifier
/// in backticks, and neither markup may leak into the other.
fn blocker_clause(blocker: Blocker) -> String {
    match blocker.detail() {
        BlockerDetail::Line { line, states } => format!(
            "{} (the <code>{line}</code> line above {states})",
            blocker.claim()
        ),
        BlockerDetail::Block(block) => format!("{} ({block})", blocker.claim()),
    }
}

/// The caveats that have to sit above the competitor rows so the table is not
/// read as apples-to-apples.
///
/// The judgement is `CompetitorComparison`'s. What this adds is the page's own
/// voice for it: a toned tag where the text report writes `WARNING:` inline,
/// and a quiet note where nothing is refused.
fn competitor_caveat(h: &mut String, report: &BenchmarkReport) {
    let m = &report.metrics;
    let blockers = Blocker::of(report);
    let comparison = CompetitorComparison::of(
        m.correct,
        m.partial,
        m.graded_questions,
        !blockers.is_empty(),
        report
            .stability
            .as_ref()
            .and_then(|stability| stability.accuracy_sampling_ci),
    );
    // An ungraded run has no figure of ours, so the gates have nothing to
    // refuse and must not manufacture a warning about a number that does not
    // exist.
    if comparison == CompetitorComparison::NothingGraded {
        let _ = write!(h, "<p class=\"note\">{}</p>", esc(&comparison.statement()));
        return;
    }
    match comparison.refusal_label() {
        Some(label) => refusal(h, label, &esc(&comparison.statement())),
        None => {
            let _ = write!(h, "<p class=\"note\">{}</p>", esc(&comparison.statement()));
        }
    }
    if !blockers.is_empty() {
        let clauses: Vec<String> = blockers.iter().copied().map(blocker_clause).collect();
        // The clauses carry this page's own markup, so they are written raw.
        refusal(h, "do not quote", &quotation_refusal(&clauses));
    }
}

#[allow(clippy::too_many_lines)]
fn render(report: &BenchmarkReport) -> String {
    let mut html = render_prefix(report);
    html.push_str(REPORT_FOOTER);
    html.push_str(REPORT_CLOSE);
    html
}

const REPORT_FOOTER: &str =
    "<footer class=\"ftr\">Generated by brain-eval · self-contained, no external requests.</footer>";
const REPORT_CLOSE: &str = "</main></body></html>";

fn render_prefix(report: &BenchmarkReport) -> String {
    let m = &report.metrics;
    let meta = &report.meta;
    let mut h = String::with_capacity(16 * 1024);

    // --- head + style -----------------------------------------------------
    h.push_str("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">");
    h.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">");
    let _ = write!(
        h,
        "<title>Brain eval — {}</title>",
        esc(&meta.benchmark_name)
    );
    h.push_str(STYLE);
    h.push_str("</head><body>");

    // --- header -----------------------------------------------------------
    h.push_str("<header class=\"hdr\"><div class=\"hdr-in\">");
    let _ = write!(
        h,
        "<div class=\"eyebrow\">Brain evaluation</div><h1>{}</h1>",
        esc(&meta.benchmark_name)
    );
    h.push_str("<div class=\"meta-grid\">");
    meta_item(&mut h, "benchmark id", &esc(&meta.benchmark_id));
    if meta.benchmark_url.is_empty() {
        meta_item(&mut h, "source", "—");
    } else {
        meta_item(
            &mut h,
            "source",
            &format!(
                "<a href=\"{u}\" rel=\"noreferrer noopener\">{u}</a>",
                u = esc(&meta.benchmark_url)
            ),
        );
    }
    meta_item(&mut h, "judge", &esc(&meta.judge_type));
    meta_item(&mut h, "signal metric", &esc(meta.signal_metric.label()));
    meta_item(
        &mut h,
        "judge prompt",
        &esc(&format!(
            "{} ({}…, temp {})",
            meta.judge_prompt_version,
            &meta.judge_prompt_sha256[..meta.judge_prompt_sha256.len().min(12)],
            format_judge_temperature(meta.judge_temperature)
        )),
    );
    meta_item(&mut h, "instances", &meta.instance_count.to_string());
    meta_item(&mut h, "server build", &esc(&meta.server_version));
    meta_item(&mut h, "brain-eval version", &esc(&meta.brain_eval_version));
    meta_item(
        &mut h,
        "run (unix ns)",
        &meta.run_started_unix_nanos.to_string(),
    );
    h.push_str("</div></div></header>");

    h.push_str("<main class=\"wrap\">");

    run_integrity(&mut h, report);

    if let Some(stability) = &report.stability {
        stability_section(&mut h, report, stability);
    }

    // --- headline stat cards ---------------------------------------------
    let regime = ScoringRegime::of(
        m.correct,
        m.partial,
        m.graded_questions,
        &report.meta.judge_type,
    );
    // The accuracy card is the number that gets screenshotted, so the refusal
    // belongs on the card and not only in the block that explains it.
    let unquotable =
        m.graded_questions > 0 && (regime.refuses() || !Blocker::of(report).is_empty());
    h.push_str("<section class=\"cards\">");
    stat_card(
        &mut h,
        "accuracy",
        &m.accuracy.map_or_else(
            || "not covered".to_owned(),
            |value| format!("{:.1}%", value * 100.0),
        ),
        &format!(
            "{}/{} graded correct · {} partial · {} incorrect · {} total questions",
            m.correct, m.graded_questions, m.partial, m.incorrect, m.total_questions
        ),
        "accent",
        if unquotable {
            "<div class=\"card-badge\"><span class=\"chip b-none\">DO NOT QUOTE</span></div>"
        } else {
            ""
        },
    );
    match &m.context_recall {
        Some(c) => stat_card(
            &mut h,
            "context recall",
            &format!("{:.1}%", c.supported_rate * 100.0),
            &format!(
                "{}/{} answer-supporting (LLM-judged)",
                c.n_supported, c.n_judged
            ),
            "ok",
            "",
        ),
        None => stat_card(
            &mut h,
            "context recall",
            "n/a",
            "no LLM judge (run with --features live-llm)",
            "muted",
            "",
        ),
    }
    let err_tone = if m.ingestion_errors + m.retrieval_errors == 0 {
        "ok"
    } else {
        "bad"
    };
    stat_card(
        &mut h,
        "errors",
        &(m.ingestion_errors + m.retrieval_errors).to_string(),
        &format!(
            "{} ingestion · {} retrieval",
            m.ingestion_errors, m.retrieval_errors
        ),
        err_tone,
        "",
    );
    stat_card(
        &mut h,
        "read latency p50",
        &latency(m.latency.read_p50_ms),
        &format!(
            "p95 {} · write p50 {}",
            latency(m.latency.read_p95_ms),
            latency(m.latency.write_p50_ms)
        ),
        "muted",
        "",
    );
    h.push_str("</section>");
    // What the mean score above actually is. A mean over 1.0 / 0.5 / 0.0 is
    // not the binary rate a leaderboard publishes, and the heuristic judge is
    // binary without being the same grader.
    if regime.refuses() {
        refusal(&mut h, "scoring", &esc(&regime.statement()));
    } else {
        let _ = write!(
            h,
            "<p class=\"note\">scoring regime: {}</p>",
            esc(&regime.statement())
        );
    }

    // --- latency + tokens -------------------------------------------------
    h.push_str("<section class=\"panel\"><h2>Latency &amp; tokens</h2><div class=\"tbl-wrap\"><table class=\"kv\">");
    h.push_str("<thead><tr><th></th><th>p50</th><th>p95</th><th>mean</th></tr></thead><tbody>");
    let _ = write!(
        h,
        "<tr><th>write (ms)</th><td>{}</td><td>{}</td><td>{}</td></tr>",
        latency(m.latency.write_p50_ms),
        latency(m.latency.write_p95_ms),
        latency(m.latency.write_mean_ms)
    );
    let _ = write!(
        h,
        "<tr><th>read (ms)</th><td>{}</td><td>{}</td><td>{}</td></tr>",
        latency(m.latency.read_p50_ms),
        latency(m.latency.read_p95_ms),
        latency(m.latency.read_mean_ms)
    );
    h.push_str("</tbody></table>");
    // A `<p>` inside `<tbody>` is foster-parented out of the table by every
    // browser, which renders these two notes ABOVE the figures they annotate.
    let _ = write!(h, "<p class=\"note\">write quality — store rate {} · dedup rate {} · committed precision {} </p>",
        rate(m.write_quality.store_rate), rate(m.write_quality.dedup_rate), rate(m.answer_shape.committed_precision));
    let _ = write!(h, "<p class=\"note\">answer shape — single {} (acc {}) · many {} (acc {}) · abstained {} (acc {})</p>",
        m.answer_shape.single, rate(m.answer_shape.single_accuracy),
        m.answer_shape.many, rate(m.answer_shape.many_accuracy),
        m.answer_shape.abstained, rate(m.answer_shape.abstained_accuracy));
    let _ = write!(
        h,
        "<p class=\"note\">tokens — write avg {:.1} · read avg {:.1} · total {}</p>",
        m.tokens.write_avg, m.tokens.read_avg, m.tokens.grand_total
    );
    h.push_str("</div></section>");

    if !report.write_stage_latency.is_empty() {
        h.push_str("<section class=\"panel\"><h2>Encode stage latency <span class=\"note\">(per-memory trace, µs)</span></h2><div class=\"tbl-wrap\"><table class=\"kv\"><thead><tr><th>stage</th><th>p50</th><th>p95</th><th>failures</th><th>timeouts</th></tr></thead><tbody>");
        for stage in &report.write_stage_latency {
            let _ = write!(
                h,
                "<tr><th>{}</th><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
                stage.stage, stage.p50_us, stage.p95_us, stage.failure_count, stage.timeout_count
            );
        }
        h.push_str("</tbody></table></div></section>");
    }

    // --- retrieval quality ------------------------------------------------
    let _ = write!(
        h,
        "<section class=\"panel\"><h2>Retrieval quality</h2><p class=\"note\">Signal metric: <b>{}</b></p>",
        esc(meta.signal_metric.label())
    );
    // The table heading identifies the relevance rule used by the scorer.
    if let Some(r) = &m.retrieval {
        h.push_str("<div class=\"tbl-wrap\"><table class=\"kv\"><thead><tr><th>");
        h.push_str(&esc(r.scoring.title()));
        if let Some(note) = r.scoring.deprecation_note() {
            let _ = write!(h, " <span class=\"dep\">{}</span>", esc(note));
        }
        h.push_str("</th><th>value</th></tr></thead><tbody>");
        for (label, v) in [
            ("recall@1", Some(r.recall_at_1)),
            ("recall@5", Some(r.recall_at_5)),
            ("recall@10", Some(r.recall_at_10)),
            ("ndcg@5", r.ndcg_at_5),
            ("ndcg@10", r.ndcg_at_10),
            // MRR measures the rank of the first relevant hit.
            ("mrr", Some(r.mrr)),
        ] {
            let cell = v.map_or_else(|| "n/a".to_owned(), pct_bar);
            let _ = write!(h, "<tr><th>{label}</th><td>{cell}</td></tr>");
        }
        h.push_str("</tbody></table>");
        let _ = write!(
            h,
            "<p class=\"note\">NDCG sample: @5 {}/{} queries · @10 {}/{} queries</p>",
            r.ndcg_at_5_count, r.query_count, r.ndcg_at_10_count, r.query_count
        );
        h.push_str("</div>");
    } else {
        h.push_str("<p class=\"note\">no retrieval recall recorded.</p>");
    }
    h.push_str("</section>");

    capability_section(&mut h, report);

    // --- per-dimension ----------------------------------------------------
    if !m.per_dimension.is_empty() {
        h.push_str("<section class=\"panel\"><h2>Per-dimension accuracy</h2><div class=\"tbl-wrap\"><table><thead><tr><th>dimension</th><th>accuracy</th><th>n</th></tr></thead><tbody>");
        let mut entries: Vec<(&String, &DimensionMetrics)> = m.per_dimension.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        for (tag, d) in entries {
            let _ = write!(
                h,
                "<tr><th>{}</th><td>{}</td><td class=\"num\">{}/{}</td></tr>",
                esc(tag),
                pct_bar_opt(d.accuracy),
                d.correct,
                d.graded_count
            );
            dimension_stability_row(&mut h, report.stability.as_ref(), tag);
        }
        h.push_str("</tbody></table></div></section>");
    }

    // --- per-category -----------------------------------------------------
    if let Some(categories) = &report.per_category {
        h.push_str("<section class=\"panel\"><h2>Per-category accuracy</h2><div class=\"tbl-wrap\"><table><thead><tr><th>category</th><th>accuracy</th><th>questions</th><th>graded</th></tr></thead><tbody>");
        for category in categories {
            let label = format!(
                "{}  {}",
                category.category.as_deref().unwrap_or("untagged"),
                category.meaning
            );
            if category.graded_count == 0 {
                let _ = write!(
                    h,
                    "<tr><th>{}</th><td>not covered</td><td class=\"num\">{}</td><td class=\"num\">{}</td></tr>",
                    esc(&label),
                    category.count,
                    category.graded_count
                );
            } else {
                let _ = write!(
                    h,
                    "<tr><th>{}</th><td>{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td></tr>",
                    esc(&label),
                    pct_bar(category.accuracy.expect("graded category has accuracy")),
                    category.count,
                    category.graded_count
                );
            }
        }
        h.push_str("</tbody></table></div>");
        // The questions the dataset gave no category. They are a row of the
        // table like any other, but the dataset's own categories do not
        // account for them, so the count is stated beneath the rows for a
        // reader reconciling the table against the headline denominator.
        if report.uncategorized_count > 0 {
            let _ = write!(
                h,
                "<p class=\"note\">untagged: {} question(s) carry no dataset category — the <code>untagged</code> row above — so the dataset's own categories do not account for the whole run.</p>",
                report.uncategorized_count
            );
        }
        h.push_str("<p class=\"note\">Protocol: LoCoMo accuracy uses all 5 categories, including adversarial category 5; excluding it can inflate scores by about 25 points.");
        h.push_str("</p></section>");
    }

    // --- competitor comparison -------------------------------------------
    if !report.competitors.is_empty() {
        h.push_str("<section class=\"panel\"><h2>Competitor comparison</h2>");
        competitor_caveat(&mut h, report);
        h.push_str("<div class=\"tbl-wrap\"><table><thead><tr><th>system</th><th>accuracy</th><th>source</th><th>note</th></tr></thead><tbody>");
        // Brain's own row first, highlighted — and carrying the refusal, because
        // the highlight is what invites the comparison the caveat above refuses.
        let _ = write!(
            h,
            "<tr class=\"self-row\"><th>Brain (this run){}</th><td>{}</td><td>—</td><td>—</td></tr>",
            if unquotable {
                " <span class=\"chip b-none\">DO NOT QUOTE</span>"
            } else {
                ""
            },
            pct_bar_opt(m.accuracy)
        );
        for c in &report.competitors {
            let _ = write!(
                h,
                "<tr><th>{}</th><td>{}</td><td>{}</td><td class=\"note-cell\">{}</td></tr>",
                esc(&c.system),
                pct_bar(c.accuracy),
                esc(&c.source),
                esc(&c.note)
            );
        }
        h.push_str("</tbody></table></div>");
        let _ = write!(
            h,
            "<p class=\"note\">limit: {}</p>",
            esc(&report.comparability.leaderboard_limit)
        );
        h.push_str("</section>");
    }

    // --- per-question ledger ---------------------------------------------
    if !report.per_question.is_empty() {
        let _ = write!(
            h,
            "<section class=\"panel\"><h2>Per-question ledger <span class=\"count\">({})</span></h2>",
            report.per_question.len()
        );
        h.push_str(
            "<div class=\"tbl-wrap\"><table class=\"ledger\"><thead><tr>\
            <th>#</th><th>type</th><th>verdict</th><th>shape</th><th>question</th>\
            <th>ground truth</th><th>system answer</th><th>judge reasoning</th><th>ret</th>\
            </tr></thead><tbody>",
        );
        for (i, q) in report.per_question.iter().enumerate() {
            let (vclass, vlabel) = verdict_class(q.verdict);
            let _ = write!(
                h,
                "<tr class=\"{vclass}\"><td class=\"num\">{}</td><td>{}</td>\
                 <td><span class=\"chip {vclass}\">{vlabel}</span></td>\
                 <td>{}</td><td class=\"q\">{}</td><td class=\"gt\">{}</td>\
                 <td class=\"ans\">{}</td><td class=\"rz\">{}</td><td class=\"num\">{}</td></tr>",
                i + 1,
                esc(&format!("{:?}", q.question_type)),
                answer_kind_label(q.answer_kind),
                esc(&q.question),
                esc(&q.ground_truth),
                esc(&q.system_answer),
                esc(&q.judge_reasoning),
                q.memories_retrieved,
            );
        }
        h.push_str("</tbody></table></div></section>");
    }

    h
}

fn meta_item(h: &mut String, label: &str, value_html: &str) {
    let _ = write!(
        h,
        "<div class=\"meta-item\"><span class=\"ml\">{}</span><span class=\"mv\">{}</span></div>",
        esc(label),
        value_html
    );
}

/// `badge_html` is this renderer's own static markup, never run data: a
/// refusal that belongs on the figure itself rather than only in the block
/// that explains it.
fn stat_card(h: &mut String, label: &str, value: &str, sub: &str, tone: &str, badge_html: &str) {
    let _ = write!(
        h,
        "<div class=\"card {tone}\"><div class=\"card-label\">{}</div>\
         <div class=\"card-value\">{}</div><div class=\"card-sub\">{}</div>{badge_html}</div>",
        esc(label),
        esc(value),
        esc(sub)
    );
}

/// All CSS, inlined. Dark-first with a light `prefers-color-scheme` override;
/// tables scroll inside their own container so the page body never scrolls
/// sideways.
const STYLE: &str = r#"<style>
:root{
  --bg:#0f1115; --panel:#171a21; --panel-2:#1d212b; --line:#2a2f3a;
  --fg:#e6e9ef; --muted:#9aa4b2; --accent:#6ea8fe; --accent-dim:#2a3550;
  --ok:#4ade80; --warn:#fbbf24; --bad:#f87171;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  --sans:system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
}
@media (prefers-color-scheme:light){
  :root{
    --bg:#f6f7f9; --panel:#ffffff; --panel-2:#f0f2f5; --line:#e2e6ec;
    --fg:#1a1d24; --muted:#5c6675; --accent:#2563eb; --accent-dim:#dbe6ff;
    --ok:#16a34a; --warn:#b45309; --bad:#dc2626;
  }
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font-family:var(--sans);
  font-size:14px;line-height:1.5;-webkit-font-smoothing:antialiased}
a{color:var(--accent)}
.hdr{background:linear-gradient(180deg,var(--panel-2),var(--panel));border-bottom:1px solid var(--line)}
.hdr-in{max-width:1180px;margin:0 auto;padding:28px 24px 22px}
.eyebrow{font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);font-weight:600}
h1{margin:6px 0 18px;font-size:26px;font-weight:700;letter-spacing:-.01em}
.meta-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px 26px}
.meta-item{display:flex;flex-direction:column;gap:2px;min-width:0}
.ml{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}
.mv{font-family:var(--mono);font-size:12.5px;word-break:break-word}
.wrap{max-width:1180px;margin:0 auto;padding:24px}
.warn{background:color-mix(in srgb,var(--warn) 16%,transparent);border:1px solid var(--warn);
  color:var(--fg);padding:12px 14px;border-radius:10px;margin-bottom:20px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin-bottom:22px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px 18px;position:relative;overflow:hidden}
.card::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--muted)}
.card.accent::before{background:var(--accent)} .card.ok::before{background:var(--ok)}
.card.bad::before{background:var(--bad)} .card.muted::before{background:var(--muted)}
.card-label{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}
.card-value{font-size:30px;font-weight:700;margin:6px 0 4px;font-variant-numeric:tabular-nums}
.card.accent .card-value{color:var(--accent)} .card.ok .card-value{color:var(--ok)} .card.bad .card-value{color:var(--bad)}
.card-sub{font-size:12px;color:var(--muted)}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin-bottom:20px}
.panel h2{margin:0 0 14px;font-size:15px;font-weight:650;letter-spacing:.01em}
.count,.dep{color:var(--muted);font-weight:400;font-size:12px}
.dep{font-style:italic}
.note{color:var(--muted);font-size:12.5px;margin:10px 0 0}
.tbl-wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:8px 12px;border-bottom:1px solid var(--line);vertical-align:top}
thead th{color:var(--muted);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.06em;
  position:sticky;top:0;background:var(--panel);white-space:nowrap}
tbody th{font-weight:600}
.num{font-family:var(--mono);text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
table.kv td{font-variant-numeric:tabular-nums}
.self-row{background:var(--accent-dim)} .self-row th{color:var(--accent)}
.note-cell{color:var(--muted);max-width:360px}
.bar{position:relative;background:var(--panel-2);border-radius:6px;height:20px;min-width:120px;overflow:hidden}
.bar-fill{position:absolute;left:0;top:0;bottom:0;background:var(--accent);opacity:.55}
.bar-label{position:relative;padding:0 8px;font-family:var(--mono);font-size:12px;line-height:20px}
.chip{display:inline-block;padding:1px 9px;border-radius:999px;font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.chip.v-correct{background:color-mix(in srgb,var(--ok) 22%,transparent);color:var(--ok)}
.chip.v-partial{background:color-mix(in srgb,var(--warn) 22%,transparent);color:var(--warn)}
.chip.v-incorrect{background:color-mix(in srgb,var(--bad) 22%,transparent);color:var(--bad)}
/* Not graded is not a failure: muted, so a retrieval-only run does not read
   as a wall of red. */
.chip.v-notjudged{background:color-mix(in srgb,var(--muted) 18%,transparent);color:var(--muted)}
/* A refusal is the loudest thing on the page, because every figure below it is
   bounded by what it says. A caveat that bounds without forbidding is amber, a
   cleared condition is green and quiet. */
.refusal{background:color-mix(in srgb,var(--bad) 13%,transparent);border:1px solid var(--bad);
  border-left:5px solid var(--bad);padding:11px 14px;border-radius:10px;margin-bottom:14px;font-size:13px}
.cleared{background:color-mix(in srgb,var(--ok) 11%,transparent);border:1px solid var(--ok);
  border-left:5px solid var(--ok);padding:11px 14px;border-radius:10px;margin-bottom:14px;font-size:13px}
.tag{display:inline-block;margin-right:9px;padding:1px 8px;border-radius:5px;font-size:10.5px;
  font-weight:700;text-transform:uppercase;letter-spacing:.07em;background:var(--bad);color:var(--bg);
  vertical-align:1px}
.warn .tag{background:var(--warn)}
.card-badge{margin-top:9px}
/* A bounded figure and an unbounded one must be told apart without reading
   either: the basis chip colours how strong the spread is, the row stripe
   repeats it, and a figure with no spread at all is tinted and says so. */
.chip.b-band{background:color-mix(in srgb,var(--ok) 22%,transparent);color:var(--ok)}
.chip.b-range{background:color-mix(in srgb,var(--warn) 22%,transparent);color:var(--warn)}
.chip.b-point{background:color-mix(in srgb,var(--bad) 22%,transparent);color:var(--bad)}
.chip.b-none{background:color-mix(in srgb,var(--bad) 22%,transparent);color:var(--bad)}
.chip.signal{background:var(--accent-dim);color:var(--accent)}
.stab tr.s-band th{box-shadow:inset 3px 0 var(--ok)}
.stab tr.s-range th{box-shadow:inset 3px 0 var(--warn)}
.stab tr.s-point th{box-shadow:inset 3px 0 var(--bad)}
.stab tr.unbounded{background:color-mix(in srgb,var(--bad) 9%,transparent)}
.stab tr.unbounded th{box-shadow:inset 3px 0 var(--bad)}
.stab td.nospread{color:var(--muted)}
.stab .missing{display:block;margin-top:3px;color:var(--bad);font-size:11.5px}
.stab .band{font-family:var(--mono);font-size:11.5px;color:var(--muted);white-space:nowrap}
.stab-cap-head{margin:20px 0 6px;font-size:13px;font-weight:650}
/* A spread sits in a row of its own beneath the figure it bounds, so the
   accuracy figures keep their column. */
tr.cap-stab>td{padding:0 0 10px 18px;border-bottom:1px solid var(--line);background:var(--panel-2)}
tr.cap-stab .stab{font-size:12px}
tr.cap-uncovered th,tr.cap-uncovered td{color:var(--muted)}
table.cap td.ret{font-family:var(--mono);font-size:11.5px;color:var(--muted)}
.ledger td.q,.ledger td.gt,.ledger td.ans,.ledger td.rz{max-width:280px;white-space:pre-wrap;word-break:break-word}
.ledger td.rz{color:var(--muted);font-size:12px}
.ledger tr.v-correct td:first-child{box-shadow:inset 3px 0 var(--ok)}
.ledger tr.v-partial td:first-child{box-shadow:inset 3px 0 var(--warn)}
.ledger tr.v-incorrect td:first-child{box-shadow:inset 3px 0 var(--bad)}
.ftr{max-width:1180px;margin:0 auto;padding:8px 24px 40px;color:var(--muted);font-size:12px}
</style>"#;

#[cfg(test)]
mod tests {
    use super::render;
    use crate::bench::report::category::CategoryMetrics;
    use crate::bench::report::shape::{BenchmarkMeta, BenchmarkReport};
    use crate::bench::score::metrics::compute_full_metrics;
    use crate::bench::score::stats::{aggregate_stage_latency, StageLatencySample};

    /// One healthy observation of `stage`.
    fn stage_sample(stage: &str, latency_us: u64) -> StageLatencySample {
        StageLatencySample {
            stage: stage.to_owned(),
            latency_us,
            failed: false,
            timed_out: false,
        }
    }

    /// The stage table's first figure is the p50 order statistic
    /// `aggregate_stage_latency` ranks, never the mean of two middle
    /// observations. Four durations settle it: the rank answers 30 where a
    /// median answers 25, so a column headed `median` named a figure the
    /// aggregator does not compute.
    #[test]
    fn the_stage_latency_table_names_the_percentile_it_prints() {
        let mut report = BenchmarkReport::build(
            BenchmarkMeta::new("test", "Test", "", "heuristic", 0),
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly");
        let observed_write_path = aggregate_stage_latency(&[
            stage_sample("persist", 10),
            stage_sample("persist", 20),
            stage_sample("persist", 30),
            stage_sample("persist", 40),
        ]);
        report = report
            .with_write_stage_latency(observed_write_path)
            .expect("raw fixture assembly");
        let html = render(&report);
        assert!(
            html.contains(
                "<th>stage</th><th>p50</th><th>p95</th><th>failures</th><th>timeouts</th>"
            ),
            "{html}"
        );
        assert!(
            html.contains("<tr><th>persist</th><td>30</td><td>40</td><td>0</td><td>0</td></tr>"),
            "the row under that heading is the p50 rank: {html}"
        );
        assert!(
            !html.contains("<th>stage</th><th>median</th>"),
            "the stage column must not claim a median: {html}"
        );
    }

    #[test]
    fn category_accuracy_and_graded_count_are_consistent() {
        let mut report = BenchmarkReport::build(
            BenchmarkMeta::new("test", "Test", "", "heuristic", 0),
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly");
        report.per_category = Some(vec![CategoryMetrics {
            category: Some("1".to_owned()),
            meaning: "single-hop".to_owned(),
            count: 2,
            graded_count: 2,
            correct_count: 1,
            accuracy: Some(0.5),
        }]);
        let html = render(&report);
        assert!(html.contains("0.5000"));
        assert!(html.contains(">2</td>"));
        assert!(!html.contains("1/2"));
    }

    #[test]
    fn category_label_distinguishes_literal_uncategorized_from_untagged() {
        let mut report = BenchmarkReport::build(
            BenchmarkMeta::new("test", "Test", "", "heuristic", 0),
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly");
        report.per_category = Some(vec![
            CategoryMetrics {
                category: Some("uncategorized".to_owned()),
                meaning: "unknown".to_owned(),
                count: 1,
                graded_count: 1,
                correct_count: 1,
                accuracy: Some(1.0),
            },
            CategoryMetrics {
                category: None,
                meaning: "not tagged".to_owned(),
                count: 1,
                graded_count: 1,
                correct_count: 1,
                accuracy: Some(1.0),
            },
        ]);
        let html = render(&report);
        assert!(html.contains("uncategorized  unknown"));
        assert!(html.contains("untagged  not tagged"));
    }

    /// A per-category table whose rows do not all come from the dataset's own
    /// categories has to say so: the untagged row is easy to read as a sixth
    /// LoCoMo category, and the protocol note below it names five.
    #[test]
    fn the_category_table_states_how_many_questions_carry_no_category() {
        let mut report = BenchmarkReport::build(
            BenchmarkMeta::new("test", "Test", "", "heuristic", 0),
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly");
        report.per_category = Some(vec![
            CategoryMetrics {
                category: Some("1".to_owned()),
                meaning: "multi-hop".to_owned(),
                count: 2,
                graded_count: 2,
                correct_count: 2,
                accuracy: Some(1.0),
            },
            CategoryMetrics {
                category: None,
                meaning: "not tagged".to_owned(),
                count: 3,
                graded_count: 3,
                correct_count: 0,
                accuracy: Some(0.0),
            },
        ]);
        report.uncategorized_count = 3;
        let html = render(&report);
        assert!(
            html.contains("untagged: 3 question(s) carry no dataset category"),
            "{html}"
        );
        assert!(html.contains("do not account for the whole run"), "{html}");
    }

    /// A fully tagged run must not grow a line about questions it does not
    /// have.
    #[test]
    fn a_fully_tagged_category_table_says_nothing_about_untagged_questions() {
        let mut report = BenchmarkReport::build(
            BenchmarkMeta::new("test", "Test", "", "heuristic", 0),
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly");
        report.per_category = Some(vec![CategoryMetrics {
            category: Some("1".to_owned()),
            meaning: "multi-hop".to_owned(),
            count: 2,
            graded_count: 2,
            correct_count: 2,
            accuracy: Some(1.0),
        }]);
        assert_eq!(report.uncategorized_count, 0);
        let html = render(&report);
        assert!(!html.contains("carry no dataset category"), "{html}");
        assert!(html.contains("Protocol: LoCoMo accuracy"), "{html}");
    }
}

/// How the stability figures have to read on the page a reader opens from a CI
/// artifact store: every figure bounded or carrying the reason it is not, and
/// the two uncertainty axes told apart.
#[cfg(test)]
mod stability_presentation_tests {
    use std::collections::BTreeMap;

    use super::render;
    use crate::bench::capability::Capability;
    use crate::bench::config::RepeatScope;
    use crate::bench::report::run_report::{DrainBarrierStats, ExtractionHealth};
    use crate::bench::report::shape::{BenchmarkMeta, BenchmarkReport, CompetitorRow};
    use crate::bench::report::stability::UNGATED_FIGURES;
    use crate::bench::score::metrics::{compute_full_metrics, CapabilityCoverage};
    use crate::bench::score::stats::{metric_stability, ConfidenceInterval, StabilityReport};
    use crate::client::drain::DrainVerdict;

    /// One tagged dimension, so the per-dimension table has a row for a
    /// spread to sit beneath.
    fn dimension() -> crate::bench::score::metrics::DimensionMetrics {
        crate::bench::score::metrics::DimensionMetrics {
            accuracy: Some(0.8),
            count: 10,
            graded_count: 10,
            correct: 8,
            partial: 0,
            incorrect: 2,
        }
    }

    /// Five repetitions, of which only two produced the headline accuracy —
    /// the case where the scope note's run-level arithmetic and the figure's
    /// own basis disagree. Carries one per-figure unbounded reason beside the
    /// families the note already names in aggregate.
    fn stability() -> StabilityReport {
        let mut stability = StabilityReport {
            scope: RepeatScope::Full,
            repetitions: 5,
            signal_figure: Some("accuracy".to_owned()),
            ..StabilityReport::default()
        };
        stability.headline.insert(
            "accuracy".to_owned(),
            metric_stability(&[Some(0.6734), None, None, None, Some(0.6281)], 0.5)
                .expect("two repetitions produced the figure"),
        );
        stability.unbounded.insert(
            "context_recall".to_owned(),
            "no repetition produced this figure".to_owned(),
        );
        for (family, reason) in UNGATED_FIGURES {
            stability
                .unbounded
                .insert((*family).to_owned(), (*reason).to_owned());
        }
        stability.accuracy_sampling_ci = Some(ConfidenceInterval {
            point: 0.6734,
            lower: 0.608,
            upper: 0.734,
            level: 0.95,
            resamples: 1000,
        });
        stability
    }

    /// A binary-graded LoCoMo run, repeated, whose protocol and task set both
    /// clear — so it reaches the branch that invites the comparison, which is
    /// the only branch that has to bound it.
    pub fn repeated_report() -> BenchmarkReport {
        repeated_report_with_observations(Some(settled_drain()), None)
    }

    #[test]
    fn locomo_report_labels_evidence_recall() {
        use crate::bench::report::format::{text::TextReporter, Reporter};
        use crate::bench::score::retrieval::{RetrievalScoring, RetrievalStats};

        let mut report = repeated_report();
        let path = std::env::temp_dir().join(format!(
            "brain-eval-locomo-recall-label-{}.txt",
            std::process::id()
        ));
        for scoring in [
            RetrievalScoring::EvidenceTurns,
            RetrievalScoring::AnswerSubstring,
        ] {
            report.metrics.retrieval = Some(RetrievalStats {
                scoring,
                ..RetrievalStats::default()
            });
            TextReporter
                .write(&report, &path)
                .expect("write text report");
            let text = std::fs::read_to_string(&path).expect("read text report");
            std::fs::remove_file(&path).expect("remove text report");
            let html = render(&report);

            let evidence_scoring = scoring == RetrievalScoring::EvidenceTurns;
            assert_eq!(
                text.contains("Evidence-turn recall@k (annotated evidence turns found in top K)"),
                evidence_scoring
            );
            assert_eq!(
                html.contains("<th>Evidence-turn recall@k</th>"),
                evidence_scoring
            );
            for output in [text, html] {
                let output = output.to_ascii_lowercase();
                assert_eq!(output.contains("substring recall@k"), !evidence_scoring);
                assert_eq!(output.contains("deprecated diagnostic"), !evidence_scoring);
            }
        }
    }

    pub fn settled_drain() -> DrainBarrierStats {
        DrainBarrierStats {
            flushed: true,
            verdict: Some(DrainVerdict::QueuesEmpty),
            ..DrainBarrierStats::default()
        }
    }

    /// Finalize synthetic statistics after recording raw write-path observations.
    pub fn repeated_report_with_observations(
        drain: Option<DrainBarrierStats>,
        extraction: Option<ExtractionHealth>,
    ) -> BenchmarkReport {
        let mut metrics = compute_full_metrics(&[], &[]);
        metrics.accuracy = Some(0.6734);
        metrics.total_questions = 199;
        metrics.graded_questions = 199;
        metrics.correct = 134;
        metrics.incorrect = 65;
        let meta = BenchmarkMeta::new("locomo", "LoCoMo", "", "llm:openai:gpt-4o-mini@v3", 199)
            .repetition_fixture(RepeatScope::Full, 5);
        BenchmarkReport::build(meta, metrics, Vec::new(), Vec::new(), Vec::new())
            .expect("raw fixture assembly")
            .with_drain(drain)
            .expect("raw fixture drain")
            .with_extraction(extraction)
            .expect("raw fixture extraction")
            .with_stability_fixture(stability())
    }

    /// The question-sampling interval is the axis that decides whether the gap
    /// to the published 0.58 row exists at all, and the page someone opens
    /// from a CI artifact store is where it has to reach them.
    #[test]
    fn the_stability_block_renders_the_question_sampling_interval() {
        let html = render(&repeated_report());
        assert!(
            html.contains("question sampling: accuracy 0.6734"),
            "{html}"
        );
        assert!(html.contains("95% CI ±0.0630"), "{html}");
        assert!(
            html.contains("([0.6080, 0.7340], 1000 resamples)"),
            "{html}"
        );
        assert!(
            html.contains("bounds which QUESTIONS were asked, not which repetition"),
            "{html}"
        );
    }

    /// A published figure with no spread must carry the reason it has none,
    /// and must not be able to pass for a bounded figure: the two rows carry
    /// different classes and the unbounded one says NO SPREAD where a number
    /// would be. The families the scope note names in aggregate are not
    /// repeated per figure.
    #[test]
    fn an_unbounded_figure_states_its_reason_and_renders_apart_from_a_bounded_one() {
        let html = render(&repeated_report());
        assert!(
            html.contains("<tr class=\"bounded s-range\"><th>accuracy"),
            "the bounded figure's row is toned by its basis: {html}"
        );
        assert!(
            html.contains("<tr class=\"unbounded s-none\"><th>context_recall</th>"),
            "the unbounded figure's row is toned apart from it: {html}"
        );
        assert!(
            html.contains("no repetition produced this figure"),
            "{html}"
        );
        for (family, _) in UNGATED_FIGURES {
            assert!(
                html.contains(family),
                "{family} must still be named by the scope note: {html}"
            );
        }
        assert!(
            !html.contains("<tr class=\"unbounded s-none\"><th>latency.read</th>"),
            "the ungated families are named by the scope note, not repeated per figure: {html}"
        );
    }

    /// A figure's basis is classified from its OWN observed count, so a
    /// five-repetition run whose accuracy landed in two of them carries a
    /// two-sample range however the scope note describes the run. Both facts
    /// have to be on the row, or the figure reads as a five-run band.
    #[test]
    fn a_headline_figure_renders_its_basis_and_its_missing_repetitions() {
        let html = render(&repeated_report());
        assert!(
            html.contains("5 repetitions support a mean ± 2σ run-to-run band per figure"),
            "the scope note describes the run: {html}"
        );
        assert!(
            html.contains("<span class=\"chip b-range\">range</span>"),
            "the figure must not read as a five-run band: {html}"
        );
        assert!(
            html.contains("3 of 5 repetitions produced no value"),
            "{html}"
        );
    }

    /// A band buys a claim a range does not, so the repetitions that bought it
    /// have to reach the page as the interval itself — and a figure read back
    /// as a band with no band must degrade to the basis name rather than print
    /// an interval it cannot support.
    #[test]
    fn a_band_figure_renders_its_interval_and_degrades_without_one() {
        let mut report = repeated_report();
        let stability = report.stability.as_mut().expect("the fixture repeats");
        let mut banded = metric_stability(
            &[Some(0.60), Some(0.62), Some(0.64), Some(0.66), Some(0.68)],
            0.5,
        )
        .expect("five repetitions support a band");
        stability
            .headline
            .insert("recall_at_1".to_owned(), banded.clone());
        let html = render(&report);
        assert!(
            html.contains("<span class=\"chip b-band\">band</span>"),
            "{html}"
        );
        assert!(html.contains("0.6400 ±0.0632 (mean ± 2σ)"), "{html}");

        banded.band = None;
        report
            .stability
            .as_mut()
            .expect("the fixture repeats")
            .headline
            .insert("recall_at_1".to_owned(), banded);
        let degraded = render(&report);
        assert!(
            !degraded.contains("(mean ± 2σ)"),
            "a band figure with no band must not print an interval: {degraded}"
        );
        assert!(
            degraded.contains("<span class=\"chip b-band\">band</span>"),
            "{degraded}"
        );
    }

    /// The reader quoting the headline has to be told which of these spreads
    /// bounds the figure the benchmark asks to be judged on, and what that
    /// spread supports.
    #[test]
    fn the_signal_figure_names_the_declared_metric_and_what_its_spread_supports() {
        let html = render(&repeated_report());
        assert!(
            html.contains("signal figure: <b>accuracy</b> bounds the declared signal metric"),
            "{html}"
        );
        assert!(html.contains("(context recall)"), "{html}");
        assert!(
            html.contains("observed range over 2 repetitions"),
            "the spread statement travels with the line: {html}"
        );
        assert!(
            html.contains("<th>accuracy <span class=\"chip signal\">signal</span></th>"),
            "the row that carries it is marked: {html}"
        );
    }

    /// A run with no LLM judge bounds no `context_recall`, which is the
    /// default signal metric — so the unbounded branch is the common case and
    /// has to name the metric it could not bound.
    #[test]
    fn an_unbounded_signal_figure_names_the_metric_it_could_not_bound() {
        let mut report = repeated_report();
        report
            .stability
            .as_mut()
            .expect("the fixture repeats")
            .signal_figure = None;
        let html = render(&report);
        assert!(
            html.contains(
                "signal figure: the declared signal metric (context recall) is not among the \
                 bounded figures below"
            ),
            "{html}"
        );
        assert!(!html.contains("chip signal\">signal</span></th>"), "{html}");
    }

    /// Per-capability spreads belong beside the axis's own figures, in the
    /// table where a reader meets them — not as flat
    /// `per_capability.<axis>.<figure>` paths in the stability block.
    #[test]
    fn per_capability_spreads_sit_under_their_axis_in_the_capability_table() {
        let mut report = repeated_report();
        let fact_recall = report
            .metrics
            .per_capability
            .iter_mut()
            .find(|c| c.capability == Capability::FactRecall)
            .expect("every axis is reported");
        fact_recall.coverage = CapabilityCoverage::Covered;
        fact_recall.count = 10;
        fact_recall.graded_count = 10;
        fact_recall.accuracy = Some(0.7);

        let stability = report.stability.as_mut().expect("the fixture repeats");
        let mut figures = BTreeMap::new();
        figures.insert(
            "accuracy".to_owned(),
            metric_stability(&[Some(0.7), None, None, None, Some(0.65)], 0.5)
                .expect("two repetitions produced the figure"),
        );
        stability
            .per_capability
            .insert("fact_recall".to_owned(), figures);
        stability.unbounded.insert(
            "per_capability.fact_recall.ndcg_at_5".to_owned(),
            "no repetition produced this figure".to_owned(),
        );

        let html = render(&report);
        assert!(html.contains("Fact recall"), "{html}");
        assert!(
            html.contains("0.6750"),
            "the capability figure's median has to render: {html}"
        );
        assert!(html.contains("<th>ndcg_at_5</th>"), "{html}");
        assert!(
            !html.contains("per_capability.fact_recall"),
            "the key is rendered beside its own axis, not as a flat path: {html}"
        );
    }

    /// A dimension's spread sits beneath its own row, so the accuracy figures
    /// keep their column. Neither the figure nor its absence may be silent.
    #[test]
    fn per_dimension_spreads_sit_beneath_their_row() {
        let mut report = repeated_report();
        report
            .metrics
            .per_dimension
            .insert("single_hop".to_owned(), dimension());
        let stability = report.stability.as_mut().expect("the fixture repeats");
        stability.per_dimension.insert(
            "single_hop".to_owned(),
            metric_stability(&[Some(0.8), Some(0.6)], 0.5).expect("two repetitions"),
        );
        let html = render(&report);
        assert!(html.contains("<tr class=\"cap-stab\">"), "{html}");
        assert!(html.contains("<th>stability</th>"), "{html}");
        assert!(html.contains("[0.8, 0.6]"), "{html}");
    }

    /// A dimension the gate could not bound carries the reason beside its own
    /// row, and is not also listed in the headline block.
    #[test]
    fn an_unbounded_dimension_states_its_reason_beside_its_row() {
        let mut report = repeated_report();
        report
            .metrics
            .per_dimension
            .insert("single_hop".to_owned(), dimension());
        report
            .stability
            .as_mut()
            .expect("the fixture repeats")
            .unbounded
            .insert(
                "single_hop".to_owned(),
                "no repetition produced this figure".to_owned(),
            );
        let html = render(&report);
        assert!(
            html.contains("<tr class=\"unbounded s-none\"><th>stability</th>"),
            "{html}"
        );
        assert!(
            !html.contains("<tr class=\"unbounded s-none\"><th>single_hop</th>"),
            "a dimension with a row of its own is not also listed in the headline block: {html}"
        );
    }

    /// One interval, one rendering. A report that prints it beside the
    /// headline AND again beside the competitor rows reads as two findings.
    #[test]
    fn the_competitor_table_points_at_the_sampling_interval_without_restating_it() {
        let mut report = repeated_report();
        report.competitors.push(CompetitorRow {
            system: "GPT-4 (full-context)".to_owned(),
            accuracy: 0.58,
            source: "Maharana et al., ACL 2024".to_owned(),
            note: String::new(),
        });
        let html = render(&report);
        assert!(
            html.contains("directly comparable"),
            "the fixture must reach the branch that invites the comparison: {html}"
        );
        assert!(
            html.contains(
                "question-sampling CI on our accuracy printed in the stability block above"
            ),
            "{html}"
        );
        assert_eq!(html.matches("±0.0630").count(), 1, "{html}");
        assert_eq!(html.matches("[0.6080, 0.7340]").count(), 1, "{html}");
    }

    /// Without a stability report there is no interval and no block to point
    /// at, so the competitor table must not gesture at one.
    #[test]
    fn the_competitor_table_claims_no_interval_without_a_stability_report() {
        let mut metrics = compute_full_metrics(&[], &[]);
        metrics.accuracy = Some(0.6734);
        metrics.total_questions = 199;
        metrics.graded_questions = 199;
        metrics.correct = 134;
        metrics.incorrect = 65;
        let meta = BenchmarkMeta::new("locomo", "LoCoMo", "", "llm:openai:gpt-4o-mini@v3", 199)
            .repetition_fixture(RepeatScope::Full, 5);
        let competitors = vec![CompetitorRow {
            system: "GPT-4 (full-context)".to_owned(),
            accuracy: 0.58,
            source: "Maharana et al., ACL 2024".to_owned(),
            note: String::new(),
        }];
        let report = BenchmarkReport::build(meta, metrics, competitors, Vec::new(), Vec::new())
            .expect("raw unstabilized competitor fixture")
            .with_drain(Some(settled_drain()))
            .expect("raw fixture drain");
        assert!(report.stability.is_none());
        let html = render(&report);
        assert!(html.contains("Competitor comparison"), "{html}");
        assert!(html.contains("these are directly comparable"), "{html}");
        assert!(!html.contains("question-sampling"), "{html}");
    }

    /// A `<p>` inside `<tbody>` is foster-parented out of the table by every
    /// browser, so the two notes written beneath the latency rows rendered
    /// above the table instead of below it. They annotate the figures in it,
    /// which is where they have to appear.
    #[test]
    fn the_latency_notes_sit_outside_the_table_they_annotate() {
        let html = render(&repeated_report());
        let panel = html
            .split_once("<h2>Latency &amp; tokens</h2>")
            .expect("the latency panel renders")
            .1
            .split_once("</table>")
            .expect("the latency table closes")
            .0;
        assert!(
            !panel.contains("<p "),
            "no paragraph may sit inside the table: {panel}"
        );
        assert!(
            html.contains("</tbody></table><p class=\"note\">write quality"),
            "{html}"
        );
    }
}

/// The refusals: on this page the figures are rendered whether or not they may
/// be quoted, so every condition that forbids quoting one has to reach the
/// reader before the number does — and has to be impossible to skim past.
#[cfg(test)]
mod honesty_tests {

    use super::render;
    use super::stability_presentation_tests::{
        repeated_report, repeated_report_with_observations, settled_drain,
    };
    use crate::bench::capability::Capability;
    use crate::bench::config::EvalArm;
    use crate::bench::report::run_report::{DrainBarrierStats, ExtractionHealth};
    use crate::bench::report::shape::{
        ArmReport, BenchmarkMeta, BenchmarkReport, CapabilityBracket, CapabilityBracketMetric,
        CompetitorRow,
    };
    use crate::bench::score::metrics::{compute_full_metrics, CapabilityCoverage};
    use crate::client::drain::DrainVerdict;

    /// The smallest report that renders: a heuristic, read-scope, unrepeated
    /// run, which is the canary shape most runs actually have.
    #[test]
    fn extraction_availability_rejects_invalid_multiseries() {
        let controls = r#"brain_extractor_tier_runs_total{tier="pattern",status="ran"} 0
brain_extractor_tier_runs_total{tier="classifier",status="ran"} 0
brain_extractor_tier_runs_total{tier="llm",status="ran"} 0
brain_extractor_tier_runs_total{tier="llm",status="failed"} 0
brain_extractor_apply_dropped_total 0
brain_extractor_drops_total 0
brain_extractor_schema_filtered_total 0
brain_extractor_items_written_total{item_kind="entity"} 0
brain_extractor_items_written_total{item_kind="statement"} 0
brain_extractor_items_written_total{item_kind="relation"} 0
"#;
        for (index, selector) in [
            "brain_extractor_drops_total",
            "brain_extractor_tier_runs_total{tier=\"llm\",status=\"failed\"}",
            "brain_extractor_items_written_total{item_kind=\"entity\"}",
            "brain_extractor_apply_dropped_total{reason=\"<invalid>&\"}",
        ]
        .into_iter()
        .enumerate()
        {
            for (pair, (first, second)) in [("-1", "1"), ("0.5", "0.5")].into_iter().enumerate() {
                let scrape = format!("{controls}{selector} {first}\n{selector} {second}\n");
                let health = ExtractionHealth::from_metrics(
                    &crate::client::metrics::PrometheusMetrics::parse(&scrape),
                );
                let report = canary_report()
                    .with_extraction(Some(health))
                    .expect("raw invalid-series fixture");
                let output = render(&report);
                assert!(
                    output.contains("partially observed"),
                    "case {index}/{pair}: {output}"
                );
                if index == 3 {
                    assert!(
                        output.contains("&lt;invalid&gt;&amp; unobserved"),
                        "{output}"
                    );
                    assert!(!output.contains("<invalid>"), "{output}");
                }
            }
        }
    }

    #[test]
    fn extraction_availability_is_not_promoted_to_zero() {
        for (index, (scrape, expected)) in [
            ("", Some("unknown")),
            ("process_memory_resident_bytes 42\n", Some("unknown")),
            (
                "brain_extractor_apply_dropped_total 2\n",
                Some("partially observed"),
            ),
            (
                r#"brain_extractor_tier_runs_total{tier="pattern",status="ran"} 0
brain_extractor_tier_runs_total{tier="classifier",status="ran"} 0
brain_extractor_tier_runs_total{tier="llm",status="ran"} 0
brain_extractor_tier_runs_total{tier="llm",status="failed"} 0
brain_extractor_apply_dropped_total 0
brain_extractor_drops_total 0
brain_extractor_schema_filtered_total 0
brain_extractor_items_written_total{item_kind="entity"} 0
brain_extractor_items_written_total{item_kind="statement"} 0
brain_extractor_items_written_total{item_kind="relation"} 0
"#,
                None,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let health = ExtractionHealth::from_metrics(
                &crate::client::metrics::PrometheusMetrics::parse(scrape),
            );
            let report = canary_report()
                .with_extraction(Some(health))
                .expect("raw availability fixture");
            let output = render(&report);
            if let Some(expected) = expected {
                assert!(output.contains(expected), "case {index}: {output}");
                assert!(
                    !output.contains("0 tier failure(s)"),
                    "case {index}: {output}"
                );
            } else {
                assert!(
                    !output.contains("extraction metrics"),
                    "case {index}: {output}"
                );
                assert!(
                    !output.contains("item(s) dropped"),
                    "case {index}: {output}"
                );
            }
        }
    }

    fn canary_report() -> BenchmarkReport {
        BenchmarkReport::build(
            BenchmarkMeta::new("locomo", "LoCoMo", "", "heuristic", 1),
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly")
    }

    fn competitor() -> CompetitorRow {
        CompetitorRow {
            system: "GPT-4 (full-context)".to_owned(),
            accuracy: 0.58,
            source: "Maharana et al., ACL 2024".to_owned(),
            note: String::new(),
        }
    }

    /// The verdict is the one line that says "canary", and it has to be a
    /// refusal rather than a row in a protocol dump.
    #[test]
    fn a_canary_verdict_is_rendered_as_a_refusal() {
        let html = render(&canary_report());
        assert!(html.contains("class=\"refusal\""), "{html}");
        assert!(html.contains("do not quote"), "{html}");
        assert!(html.contains("canary:"), "{html}");
        assert!(
            html.contains("must not be quoted against published numbers"),
            "{html}"
        );
    }

    /// A run whose protocol clears states so, or a reader cannot tell a
    /// cleared gate from an unrendered one.
    #[test]
    fn a_cross_comparable_verdict_is_rendered_as_cleared() {
        let html = render(&repeated_report());
        assert!(html.contains("class=\"cleared\""), "{html}");
        assert!(html.contains("cross-comparable"), "{html}");
    }

    /// The bar is task completeness AND a settled write path, so the line has
    /// to name which half failed.
    #[test]
    fn the_publication_line_names_which_half_of_the_bar_failed() {
        let observed_write_path = Some(DrainBarrierStats {
            extractor_items_written: Some(5315),
            statement_rows_embedded: Some(369),
            flushed: false,
            verdict: Some(DrainVerdict::QueuesNotEmpty),
        });
        let report = repeated_report_with_observations(observed_write_path, None);
        let html = render(&report);
        assert!(html.contains("does not meet the publication bar"), "{html}");
        let cause = format!(
            "write path not settled: {}",
            DrainVerdict::QueuesNotEmpty.as_str()
        );
        assert!(html.contains(&cause), "{html}");

        let incomplete = canary_report()
            .with_drain(Some(settled_drain()))
            .expect("raw fixture drain");
        let html = render(&incomplete);
        assert!(html.contains("every task must succeed"), "{html}");
    }

    /// An unsettled drain turns every accuracy figure on the page into a
    /// floor, and the page did not say so at all.
    #[test]
    fn an_unsettled_drain_refuses_the_figures_below_it() {
        let observed_write_path = Some(DrainBarrierStats {
            extractor_items_written: Some(5315),
            statement_rows_embedded: Some(369),
            flushed: false,
            verdict: Some(DrainVerdict::QueuesNotEmpty),
        });
        let report = repeated_report_with_observations(observed_write_path, None);
        let html = render(&report);
        assert!(
            html.contains("the write-path queues still held work"),
            "{html}"
        );
        assert!(html.contains("floor, not a measurement"), "{html}");
        assert!(
            html.contains("cumulative per-process totals"),
            "a server-lifetime total must not read as this run's count: {html}"
        );
    }

    /// A metrics endpoint that never answered is not a slow extractor: it
    /// supports no claim about the write path either way.
    #[test]
    fn a_never_scraped_drain_is_not_reported_as_a_racing_extractor() {
        let observed_write_path = Some(DrainBarrierStats {
            extractor_items_written: None,
            statement_rows_embedded: None,
            flushed: false,
            verdict: Some(DrainVerdict::NeverScraped),
        });
        let report = repeated_report_with_observations(observed_write_path, None);
        let html = render(&report);
        assert!(html.contains("NOT observed at all"), "{html}");
        assert!(
            !html.contains("floor, not a measurement"),
            "a wait that observed nothing cannot bound the figures below: {html}"
        );
        assert!(
            !html.contains("0 extractor item(s) written"),
            "an unscraped counter must not print as a count of zero: {html}"
        );
    }

    /// A settled drain is the expected case and earns no line.
    #[test]
    fn a_flushed_drain_is_silent() {
        let observed_write_path = Some(DrainBarrierStats {
            extractor_items_written: Some(10),
            statement_rows_embedded: Some(10),
            flushed: true,
            verdict: Some(DrainVerdict::QueuesEmpty),
        });
        let report = repeated_report_with_observations(observed_write_path, None);
        assert!(!render(&report).contains("proven settled"));
    }

    /// Dropped input never became retrievable graph, so it caps recall before
    /// the read path is reached — and the reasons matter more than the total.
    #[test]
    fn dropped_extraction_items_are_reported_with_their_reasons() {
        let observed_write_path = Some(ExtractionHealth::from_metrics(
            &crate::client::metrics::PrometheusMetrics::parse(
                r#"brain_extractor_tier_runs_total{tier="pattern",status="ran"} 419
brain_extractor_tier_runs_total{tier="classifier",status="ran"} 419
brain_extractor_tier_runs_total{tier="llm",status="ran"} 419
brain_extractor_tier_runs_total{tier="llm",status="failed"} 0
brain_extractor_apply_dropped_total{reason="clause_object"} 32
brain_extractor_apply_dropped_total{reason="subject_unresolved"} 33
brain_extractor_drops_total 0
brain_extractor_schema_filtered_total 0
brain_extractor_items_written_total{item_kind="entity"} 179
brain_extractor_items_written_total{item_kind="statement"} 370
brain_extractor_items_written_total{item_kind="relation"} 126
"#,
            ),
        ));
        let report = repeated_report_with_observations(None, observed_write_path);
        let html = render(&report);
        assert!(html.contains("65 item(s) dropped"), "{html}");
        assert!(
            html.contains("caps recall before the read path is reached"),
            "{html}"
        );
        assert!(html.contains("clause_object 32"), "{html}");
        assert!(html.contains("subject_unresolved 33"), "{html}");
        assert!(
            html.contains("a subset of the dropped total"),
            "the reasons cover only the apply pass: {html}"
        );
    }

    /// A clean extraction earns no line either.
    #[test]
    fn clean_extraction_is_silent() {
        let observed_write_path = Some(ExtractionHealth::from_metrics(
            &crate::client::metrics::PrometheusMetrics::parse(
                r#"brain_extractor_tier_runs_total{tier="pattern",status="ran"} 419
brain_extractor_tier_runs_total{tier="classifier",status="ran"} 419
brain_extractor_tier_runs_total{tier="llm",status="ran"} 419
brain_extractor_tier_runs_total{tier="llm",status="failed"} 0
brain_extractor_apply_dropped_total 0
brain_extractor_drops_total 0
brain_extractor_schema_filtered_total 0
brain_extractor_items_written_total{item_kind="entity"} 179
brain_extractor_items_written_total{item_kind="statement"} 370
brain_extractor_items_written_total{item_kind="relation"} 126
"#,
            ),
        ));
        let report = repeated_report_with_observations(None, observed_write_path);
        assert!(!render(&report).contains("item(s) dropped"));
    }

    /// The headline is a mean over a 1.0 / 0.5 / 0.0 scale, so the same number
    /// means two different things. A partial-credit figure must carry the
    /// binary re-score a leaderboard would actually read.
    #[test]
    fn a_partial_credit_run_refuses_the_figure_and_prints_the_binary_re_score() {
        let mut report = repeated_report();
        report.metrics.accuracy = Some(0.4925);
        report.metrics.correct = 35;
        report.metrics.partial = 126;
        report.metrics.incorrect = 38;
        report.competitors.push(competitor());
        let html = render(&report);
        assert!(html.contains("PARTIAL CREDIT"), "{html}");
        assert!(html.contains("63.0 of the 98.0 scored points"), "{html}");
        assert!(html.contains("0.1759 (35/199)"), "{html}");
        assert!(html.contains("not apples-to-apples"), "{html}");
        assert!(
            html.contains("the binary re-score a leaderboard would read is 0.1759"),
            "{html}"
        );
    }

    /// Both judges score binary, so a canary run produces no partials and its
    /// regime matches the published rows exactly. The regime was never the
    /// question — the run is.
    #[test]
    fn a_canary_run_with_no_partials_is_still_refused_beside_the_rows() {
        let mut report = canary_report();
        report.metrics.graded_questions = 199;
        report.metrics.correct = 134;
        report.competitors.push(competitor());
        let html = render(&report);
        assert!(
            !html.contains("directly comparable"),
            "a canary run must not be called comparable: {html}"
        );
        assert!(
            html.contains("our figure above must NOT be quoted against the rows below"),
            "{html}"
        );
        assert!(html.contains("not cross-comparable"), "{html}");
        assert!(
            html.contains("<code>verdict</code> line above"),
            "the blocker points at the line that details it: {html}"
        );
    }

    /// The accuracy card is the number that gets screenshotted, and the
    /// highlighted row is what invites the comparison — so both carry the
    /// refusal, not only the block that explains it.
    #[test]
    fn the_refused_figure_carries_the_refusal_on_the_card_and_on_its_own_row() {
        let mut report = canary_report();
        report.metrics.accuracy = Some(0.6734);
        report.metrics.graded_questions = 199;
        report.metrics.correct = 134;
        report.competitors.push(competitor());
        let html = render(&report);
        assert!(
            html.contains(
                "<div class=\"card-badge\"><span class=\"chip b-none\">DO NOT QUOTE</span></div>"
            ),
            "{html}"
        );
        assert!(
            html.contains(
                "<th>Brain (this run) <span class=\"chip b-none\">DO NOT QUOTE</span></th>"
            ),
            "{html}"
        );
    }

    /// A regime that refuses nothing stays a quiet note, or the refusal tone
    /// means nothing.
    #[test]
    fn a_binary_llm_graded_regime_is_a_note_not_a_refusal() {
        let html = render(&repeated_report());
        assert!(
            html.contains("scoring regime: binary — no partial credits"),
            "{html}"
        );
        assert!(
            !html.contains("<span class=\"tag\">scoring</span>"),
            "{html}"
        );
    }

    /// A run that may be quoted must not be badged, or the badge means
    /// nothing.
    #[test]
    fn a_quotable_figure_is_not_badged() {
        let mut report = repeated_report();
        report.competitors.push(competitor());
        let html = render(&report);
        assert!(!html.contains("DO NOT QUOTE"), "{html}");
        assert!(html.contains("directly comparable"), "{html}");
    }

    /// The heuristic judge is binary too, so a matching regime is not a
    /// matching judge: its grades are a floor whatever arithmetic produced
    /// them.
    #[test]
    fn a_heuristically_graded_run_states_its_regime_as_unpublishable() {
        let mut report = canary_report();
        report.metrics.graded_questions = 199;
        report.metrics.correct = 134;
        let html = render(&report);
        assert!(html.contains("heuristically graded"), "{html}");
        assert!(html.contains("not publishable"), "{html}");
        assert!(
            html.contains("<span class=\"tag\">scoring</span>"),
            "a regime that refuses the figure is a refusal, not a grey note: {html}"
        );
        assert!(
            !html.contains("scoring regime: binary — no partial credits"),
            "a heuristic run must not claim comparability: {html}"
        );
    }

    /// The axes and their coverage, which reached only the JSON sidecar. An
    /// axis no question exercised is a gap, not a zero.
    #[test]
    fn the_capability_table_separates_an_unexercised_axis_from_a_measured_one() {
        let mut report = repeated_report();
        let fact_recall = report
            .metrics
            .per_capability
            .iter_mut()
            .find(|c| c.capability == Capability::FactRecall)
            .expect("every axis is reported");
        fact_recall.coverage = CapabilityCoverage::Covered;
        fact_recall.count = 10;
        fact_recall.graded_count = 10;
        fact_recall.accuracy = Some(0.7);
        let html = render(&report);
        assert!(html.contains("<h2>Per-capability</h2>"), "{html}");
        assert!(html.contains("Fact recall"), "{html}");
        assert!(html.contains("0.7000"), "{html}");
        assert!(html.contains("<tr class=\"cap-uncovered\">"), "{html}");
        assert_eq!(
            html.matches("<td>not covered</td>").count(),
            12,
            "six unexercised axes, each uncovered in accuracy and in retrieval: {html}"
        );
    }

    /// An axis measured on fewer than the minimum useful sample is marked on
    /// its own row, because that is where the figure is.
    #[test]
    fn a_low_confidence_axis_is_marked_on_its_row() {
        let mut report = repeated_report();
        let fact_recall = report
            .metrics
            .per_capability
            .iter_mut()
            .find(|c| c.capability == Capability::FactRecall)
            .expect("every axis is reported");
        fact_recall.coverage = CapabilityCoverage::Covered;
        fact_recall.count = 2;
        fact_recall.graded_count = 2;
        fact_recall.accuracy = Some(0.5);
        fact_recall.low_confidence = true;
        let html = render(&report);
        assert!(
            html.contains("<span class=\"chip b-none\">low</span>"),
            "{html}"
        );
    }

    /// An axis no question exercised has no figure to repeat, and with the
    /// table in place that reason now has a row to land on.
    #[test]
    fn an_unexercised_axis_carries_the_reason_it_has_no_spread() {
        let mut report = repeated_report();
        report
            .stability
            .as_mut()
            .expect("the fixture repeats")
            .unbounded
            .insert(
                "per_capability.fact_recall".to_owned(),
                "no question exercised this capability".to_owned(),
            );
        let html = render(&report);
        assert!(
            html.contains("no question exercised this capability"),
            "{html}"
        );
        assert!(
            !html.contains("per_capability.fact_recall"),
            "the reason is rendered beside its axis, not as a flat path: {html}"
        );
    }

    /// The report's most important single signal: a measured figure that did
    /// not clear its no-memory floor is not evidence of retrieval working at
    /// all, and it reached only the JSON sidecar.
    #[test]
    fn an_axis_whose_memory_contributed_nothing_is_marked_on_its_bracket() {
        let mut report = repeated_report();
        let mut metrics = compute_full_metrics(&[], &[]);
        let fact_recall = metrics
            .per_capability
            .iter_mut()
            .find(|c| c.capability == Capability::FactRecall)
            .expect("every axis is reported");
        fact_recall.coverage = CapabilityCoverage::Covered;
        fact_recall.count = 10;
        fact_recall.graded_count = 10;
        fact_recall.accuracy = Some(0.4);
        report.arms.push(ArmReport {
            arm: EvalArm::Measured,
            metrics,
            brackets: vec![CapabilityBracket {
                capability: Capability::FactRecall,
                metric: Some(CapabilityBracketMetric::Accuracy),
                floor: Some(0.4),
                measured: Some(0.4),
                ceiling: Some(0.9),
                position: Some(0.0),
                at_or_below_floor: true,
            }],
        });
        let html = render(&report);
        assert!(html.contains("Control arms"), "{html}");
        assert!(
            html.contains("memory contributed nothing on this axis"),
            "{html}"
        );
        assert!(html.contains("0.9000"), "the ceiling has to render: {html}");
    }

    /// The leaderboard's own weighting and denominators are undisclosed, so
    /// the table carries the limit on what may be read across it.
    #[test]
    fn the_competitor_table_states_the_leaderboard_limit() {
        let mut report = repeated_report();
        report.competitors.push(competitor());
        let html = render(&report);
        assert!(
            html.contains("not a leaderboard-comparable score"),
            "{html}"
        );
    }

    /// An ungraded run has no figure of ours at all, so the gates have nothing
    /// to refuse and must not manufacture a warning about a number that does
    /// not exist.
    #[test]
    fn an_ungraded_run_has_nothing_to_compare() {
        let mut report = canary_report();
        report.competitors.push(competitor());
        let html = render(&report);
        assert!(html.contains("nothing in this run was graded"), "{html}");
        assert!(!html.contains("DO NOT QUOTE"), "{html}");
    }
}
