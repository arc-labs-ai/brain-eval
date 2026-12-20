use super::render;
use super::stability_presentation_tests::{repeated_report, repeated_report_with_observations};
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
    assert!(
        html.contains("the write path was never proven settled, so every figure is a floor"),
        "{html}"
    );

    let incomplete = canary_report();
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
        html.contains("<th>Brain (this run) <span class=\"chip b-none\">DO NOT QUOTE</span></th>"),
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
