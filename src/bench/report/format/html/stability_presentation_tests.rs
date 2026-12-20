use std::collections::BTreeMap;

use super::render;
use crate::bench::capability::Capability;
use crate::bench::config::RepeatScope;
use crate::bench::report::run_report::{DrainBarrierStats, ExtractionHealth};
use crate::bench::report::shape::{BenchmarkMeta, BenchmarkReport, CompetitorRow};
use crate::bench::report::stability::UNGATED_FIGURES;
use crate::bench::score::metrics::{compute_full_metrics, CapabilityCoverage};
use crate::bench::score::stats::{metric_stability, ConfidenceInterval, StabilityReport};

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
    repeated_report_with_observations(None, None)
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
        html.contains("question-sampling CI on our accuracy printed in the stability block above"),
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
        .expect("raw unstabilized competitor fixture");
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
