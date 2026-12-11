//! Plain-text reporter — ASCII summary for terminal viewing.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use super::Reporter;
use crate::bench::report::shape::BenchmarkReport;

mod breakdown;
mod capability;
mod comparability;
mod competitors;
mod meta;
mod retrieval;
mod summary;
mod values;

/// Fixed-width ASCII summary.
pub struct TextReporter;

impl TextReporter {
    /// Render capability coverage as the standalone block used in run output.
    #[must_use]
    pub fn capability_block(report: &BenchmarkReport) -> String {
        capability::capability_block(report)
    }
}

impl Reporter for TextReporter {
    fn write(&self, report: &BenchmarkReport, path: &Path) -> std::io::Result<()> {
        let mut f = File::create(path)?;
        writeln!(f, "Brain eval report")?;
        writeln!(f, "=================")?;
        writeln!(f)?;
        meta::meta_block(&mut f, report)?;
        comparability::comparability_block(&mut f, report)?;
        summary::summary_block(&mut f, report)?;
        summary::latency_block(&mut f, report)?;
        summary::tokens_block(&mut f, report)?;
        retrieval::retrieval_block(&mut f, report)?;
        capability::capability_section(&mut f, report)?;
        breakdown::breakdown_block(&mut f, report)?;
        competitors::competitor_block(&mut f, report)?;
        f.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use crate::bench::report::shape::{BenchmarkMeta, BenchmarkReport};
    use crate::bench::score::metrics::{compute_full_metrics, DimensionMetrics};

    /// One tagged dimension, with its scoring counts.
    pub fn dimension(
        tag: &str,
        accuracy: Option<f64>,
        correct: usize,
        partial: usize,
        incorrect: usize,
    ) -> HashMap<String, DimensionMetrics> {
        let mut map = HashMap::new();
        map.insert(
            tag.to_owned(),
            DimensionMetrics {
                accuracy,
                count: correct + partial + incorrect,
                graded_count: correct + partial + incorrect,
                correct,
                partial,
                incorrect,
            },
        );
        map
    }

    /// The whole file, rendered once: a partial-credit run must carry the
    /// regime beside the headline, the arithmetic beside each dimension,
    /// the NDCG population beside the NDCG figures, the non-comparability
    /// warning above the competitor rows, and a readable run start.
    #[test]
    fn a_partial_credit_report_never_reads_as_binary() {
        use crate::bench::report::format::Reporter;
        use crate::bench::report::shape::CompetitorRow;
        use crate::bench::score::retrieval::RetrievalStats;

        let mut metrics = compute_full_metrics(&[], &[]);
        metrics.accuracy = Some(0.4925);
        metrics.total_questions = 199;
        metrics.graded_questions = 199;
        metrics.correct = 35;
        metrics.partial = 126;
        metrics.incorrect = 38;
        metrics
            .per_dimension
            .extend(dimension("multi_hop", Some(16.0 / 37.0), 1, 30, 6));
        metrics
            .per_dimension
            .extend(dimension("single_hop", Some(0.8), 8, 0, 2));
        metrics.retrieval = Some(RetrievalStats {
            scoring: crate::bench::score::retrieval::RetrievalScoring::EvidenceTurns,
            recall_at_1: 0.0653,
            recall_at_5: 0.1055,
            recall_at_10: 0.1457,
            ndcg_at_5: Some(0.8757),
            ndcg_at_10: Some(0.8865),
            ndcg_at_5_count: 13,
            ndcg_at_10_count: 13,
            query_count: 199,
            mrr: 0.0912,
        });
        let meta = BenchmarkMeta::new("locomo", "LoCoMo", "", "llm:openai:gpt-4o-mini@v3", 199);
        let report = BenchmarkReport::build(
            meta,
            metrics,
            vec![CompetitorRow {
                system: "GPT-4 (full-context)".to_owned(),
                accuracy: 0.58,
                source: "Maharana et al., ACL 2024".to_owned(),
                note: "Full-context baseline.".to_owned(),
            }],
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly");

        // The pid keeps two concurrent `cargo test` invocations from writing
        // the same path, as in `write_path_caveat_tests::render`.
        let out = std::env::temp_dir().join(format!(
            "brain-eval-text-reporter-partial-credit-{}.txt",
            std::process::id()
        ));
        super::TextReporter.write(&report, &out).expect("write");
        let text = std::fs::read_to_string(&out).expect("read back");
        let _ = std::fs::remove_file(&out);

        assert!(
            text.contains("scoring regime    : PARTIAL CREDIT"),
            "{text}"
        );
        assert!(text.contains("63.0 of the 98.0 scored points"), "{text}");
        assert!(
            text.contains("16.0/37 points: 1 correct, 30 partial at 0.5, 6 incorrect"),
            "{text}"
        );
        assert!(
            text.contains("NDCG@5    : 0.876 (13/199 queries)"),
            "{text}"
        );
        assert!(text.contains("only the 13 of 199 queries"), "{text}");
        assert!(
            text.contains("WARNING: not apples-to-apples"),
            "competitor block must not read as comparable: {text}"
        );
        // The run start is printed as UTC, not left to the artifact name.
        assert!(text.contains("run started : 20"), "{text}");
        assert!(text.contains("Z (unix nanos "), "{text}");
    }
}

#[cfg(test)]
mod stability_presentation_tests {
    use std::collections::BTreeMap;

    use crate::bench::capability::Capability;
    use crate::bench::config::RepeatScope;
    use crate::bench::report::format::Reporter;
    use crate::bench::report::run_report::DrainBarrierStats;
    use crate::bench::report::shape::{BenchmarkMeta, BenchmarkReport, CompetitorRow};
    use crate::bench::report::stability::UNGATED_FIGURES;
    use crate::bench::score::metrics::{compute_full_metrics, CapabilityCoverage};
    use crate::bench::score::stats::{metric_stability, ConfidenceInterval, StabilityReport};
    use crate::client::drain::DrainVerdict;

    /// `label` must be unique per test, as in `write_path_caveat_tests`: these
    /// run in parallel in one process and a shared path lets one test read
    /// another's output.
    fn render(report: &BenchmarkReport, label: &str) -> String {
        let out = std::env::temp_dir().join(format!(
            "brain-eval-stability-presentation-{}-{}.txt",
            std::process::id(),
            label
        ));
        super::TextReporter.write(report, &out).expect("write");
        let text = std::fs::read_to_string(&out).expect("read back");
        let _ = std::fs::remove_file(&out);
        text
    }

    /// Five repetitions, of which only two produced the headline accuracy —
    /// the case where the scope note's run-level arithmetic and the figure's
    /// own basis disagree. Carries one per-figure unbounded reason beside the
    /// families the note already names in aggregate.
    fn stability() -> StabilityReport {
        let mut stability = StabilityReport {
            scope: RepeatScope::Full,
            repetitions: 5,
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

    /// A binary-graded LoCoMo run, repeated, carrying [`stability`].
    fn repeated_report() -> BenchmarkReport {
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
            .with_drain(Some(DrainBarrierStats {
                flushed: true,
                verdict: Some(DrainVerdict::QueuesEmpty),
                ..DrainBarrierStats::default()
            }))
            .expect("raw fixture drain")
            .with_stability_fixture(stability())
    }

    /// The question-sampling interval is the axis that decides whether the gap
    /// to the published 0.58 row exists at all, and it has to reach the reader
    /// who meets the headline figure — not only the JSON sidecar.
    #[test]
    fn the_stability_block_prints_the_question_sampling_interval() {
        let text = render(&repeated_report(), "sampling-ci");
        assert!(
            text.contains("question sampling: accuracy 0.6734"),
            "{text}"
        );
        assert!(text.contains("95% CI ±0.0630"), "{text}");
        assert!(
            text.contains("([0.6080, 0.7340], 1000 resamples)"),
            "{text}"
        );
        assert!(
            text.contains("bounds which QUESTIONS were asked, not which repetition"),
            "{text}"
        );
    }

    /// One interval, one rendering. A report that prints it beside the
    /// headline AND again beside the competitor rows reads as two findings.
    #[test]
    fn the_sampling_interval_is_rendered_once_in_a_comparable_report() {
        let mut report = repeated_report();
        report.competitors.push(CompetitorRow {
            system: "GPT-4 (full-context)".to_owned(),
            accuracy: 0.58,
            source: "Maharana et al., ACL 2024".to_owned(),
            note: String::new(),
        });
        let text = render(&report, "sampling-ci-once");
        assert!(
            text.contains("directly comparable"),
            "the fixture must reach the branch that invites the comparison: {text}"
        );
        assert_eq!(text.matches("±0.0630").count(), 1, "{text}");
        assert_eq!(text.matches("[0.6080, 0.7340]").count(), 1, "{text}");
        assert!(
            text.contains("printed in the stability block above"),
            "the competitor caveat points at the one rendering: {text}"
        );
    }

    /// A figure's basis is classified from its OWN observed count, so a
    /// five-repetition run whose accuracy landed in two of them carries a
    /// two-sample range however the scope note describes the run. Both facts
    /// have to be on the line, or the figure reads as a five-run band.
    #[test]
    fn a_headline_figure_prints_its_basis_and_its_missing_repetitions() {
        let text = render(&repeated_report(), "basis-missing");
        assert!(
            text.contains("5 repetitions support a mean ± 2σ run-to-run band per figure"),
            "the scope note describes the run: {text}"
        );
        assert!(
            text.contains("basis range (3 of 5 repetitions produced no value)"),
            "the figure must not read as a five-run band: {text}"
        );
    }

    /// Every line of this block shares one label column, and the figure names
    /// are not bounded by the width it declared: `committed_precision` is 19
    /// characters. At a declared 18 that one line's colon sat a column right
    /// of every figure beside it, which is the alignment the block rests on.
    ///
    /// The floor is the other half: with no label past it the colon stays in
    /// the column the block's hand-padded `accuracy` and `ingestion errors`
    /// lines put it, which is column 20.
    #[test]
    fn the_stability_label_column_holds_every_line_in_one_place() {
        /// Where each label line in the block puts its colon.
        fn label_colons(text: &str) -> Vec<usize> {
            text.lines()
                .filter(|line| {
                    line.contains(": repetitions ")
                        || (line.contains(": NO SPREAD — ") && !line.contains("signal figure"))
                })
                .map(|line| line.find(':').expect("a label line carries a colon"))
                .collect()
        }

        let mut report = repeated_report();
        report
            .stability
            .as_mut()
            .expect("the fixture repeats")
            .headline
            .insert(
                "committed_precision".to_owned(),
                metric_stability(&[Some(0.60), Some(0.64)], 0.5).expect("two repetitions"),
            );
        let wide = render(&report, "wide-figure-name");
        assert!(
            wide.contains("  committed_precision: repetitions"),
            "the widest label is printed in full: {wide}"
        );
        let columns = label_colons(&wide);
        assert_eq!(
            columns.len(),
            3,
            "two bounded figures and one unbounded: {wide}"
        );
        assert!(
            columns.iter().all(|column| *column == columns[0]),
            "a wide figure name moves the whole column, got {columns:?}: {wide}"
        );

        let narrow = render(&repeated_report(), "narrow-figure-names");
        let narrow_columns = label_colons(&narrow);
        assert!(!narrow_columns.is_empty(), "{narrow}");
        assert!(
            narrow_columns.iter().all(|column| *column == 20),
            "the floor keeps the column the fixed labels use, got {narrow_columns:?}: {narrow}"
        );
        assert!(
            narrow
                .lines()
                .any(|line| line.starts_with("accuracy  ") && line.find(':') == Some(20)),
            "the fixed label this floor is measured against: {narrow}"
        );
    }

    /// A published figure with no spread must carry the reason it has none.
    /// The families the scope note names in aggregate are not repeated here.
    #[test]
    fn an_unbounded_headline_figure_prints_its_reason_once() {
        let text = render(&repeated_report(), "unbounded-headline");
        assert!(
            text.contains("NO SPREAD — no repetition produced this figure"),
            "{text}"
        );
        assert!(text.contains("context_recall"), "{text}");
        assert_eq!(
            text.matches("NO SPREAD — no repetition produced this figure")
                .count(),
            1,
            "the ungated families are named by the scope note, not repeated per figure: {text}"
        );
        for (family, _) in UNGATED_FIGURES {
            assert!(
                text.contains(family),
                "{family} must still be named by the scope note: {text}"
            );
        }
    }

    /// Every figure that carries a spread carries the gate's verdict on it, on
    /// all three surfaces that print one.
    ///
    /// The HTML page has given every bounded figure a verdict column since it
    /// grew one. Here the refusal reached a reader only through the run-level
    /// blocker beside the competitor rows, which points at this block without
    /// naming the figure — and a spread cannot answer it either, because a
    /// single observation is refused whatever its spread.
    #[test]
    fn every_bounded_figure_carries_the_gates_verdict_on_it() {
        let mut report = repeated_report();
        report.metrics.per_dimension.extend(super::tests::dimension(
            "multi_hop",
            Some(0.4324),
            1,
            30,
            6,
        ));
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
        stability.per_dimension.insert(
            "multi_hop".to_owned(),
            metric_stability(&[Some(0.4324), Some(0.6824)], 0.5).expect("two repetitions"),
        );
        let mut figures = BTreeMap::new();
        figures.insert(
            "accuracy".to_owned(),
            metric_stability(&[Some(0.7), Some(0.65)], 0.5).expect("two repetitions"),
        );
        stability
            .per_capability
            .insert("fact_recall".to_owned(), figures);

        let text = render(&report, "per-figure-verdict");
        // Every spread in the fixture is inside the 0.5 tolerance, so the gate
        // passes all three figures — and a cleared gate has to say so, or a
        // reader cannot tell it from a gate that was never rendered.
        assert_eq!(
            text.matches("verdict stable — full ingest + read repetitions")
                .count(),
            3,
            "the headline figure, the dimension and the capability axis each carry a \
             verdict: {text}"
        );
        assert!(
            text.contains("basis range (3 of 5 repetitions produced no value)  verdict stable"),
            "the verdict follows the basis on the headline line: {text}"
        );
        assert!(
            text.contains("median 0.5574, basis range, verdict stable"),
            "and follows it on the per-dimension line: {text}"
        );
        assert!(
            text.contains("median 0.6750, basis range, verdict stable"),
            "and on the per-capability line: {text}"
        );

        // A figure the gate REFUSED is the case the run-level blocker beside
        // the competitor rows sends a reader here to find, and the one the
        // block could not answer.
        report
            .stability
            .as_mut()
            .expect("the fixture repeats")
            .headline
            .insert(
                "accuracy".to_owned(),
                metric_stability(&[Some(0.9), Some(0.1)], 0.05).expect("two repetitions"),
            );
        let refused = render(&report, "per-figure-verdict-refused");
        assert!(
            refused.contains(
                "verdict UNSTABLE or UNREPEATED — full ingest + read repetitions; do not quote"
            ),
            "a refused figure must name itself: {refused}"
        );
        assert!(
            refused.contains("accuracy          : repetitions [0.9, 0.1]"),
            "beside the figure it refused: {refused}"
        );
    }

    /// A dimension the published run has no row for still reaches the page.
    ///
    /// `add_dimensions` keys the gate over the UNION of the repetitions' tags,
    /// so a tag only a later repetition produced carries a spread that the
    /// per-dimension table has no row for. `is_unstable` counts it, so it can
    /// refuse the whole run from a place no reader could see.
    #[test]
    fn a_dimension_the_published_run_lacks_still_prints_its_spread() {
        let mut report = repeated_report();
        assert!(
            report.metrics.per_dimension.is_empty(),
            "the fixture's published run must have no dimension rows"
        );
        report
            .stability
            .as_mut()
            .expect("the fixture repeats")
            .per_dimension
            .insert(
                "knowledge_update".to_owned(),
                metric_stability(&[None, Some(0.42)], 0.5).expect("one repetition produced it"),
            );
        assert!(
            report.is_unstable(),
            "a single observation is refused, which is what makes this visible"
        );
        let text = render(&report, "orphan-dimension");
        assert!(
            text.contains("knowledge_update"),
            "a figure that refuses the run must be named: {text}"
        );
        assert!(text.contains("verdict UNSTABLE or UNREPEATED"), "{text}");
    }

    /// Each benchmark declares, through `Benchmark::signal_metric`, the figure
    /// it asks to be judged on. The retrieval block names the METRIC; without
    /// this line a reader cannot tell which of the headline spreads bounds the
    /// number they are about to quote, or whether it is bounded at all — and a
    /// run with no LLM judge bounds no context recall, which is the default.
    #[test]
    fn the_stability_block_names_the_figure_whose_spread_governs_the_signal_metric() {
        let mut report = repeated_report();
        let stability = report.stability.as_mut().expect("the fixture repeats");
        stability.headline.insert(
            "context_recall".to_owned(),
            metric_stability(&[Some(0.71), Some(0.74)], 0.5).expect("two repetitions"),
        );
        stability.unbounded.remove("context_recall");
        stability.signal_figure = Some("context_recall".to_owned());
        let bounded = render(&report, "signal-figure");
        assert!(
            bounded.contains(
                "signal figure: context_recall bounds the declared signal metric \
                 (context recall) — observed range over 2 repetitions (min..max), \
                 NOT a confidence interval"
            ),
            "{bounded}"
        );

        // The fixture's own signal metric is unbounded, which must not read as
        // bounded by omission.
        let unbounded = render(&repeated_report(), "signal-figure-unbounded");
        assert!(
            unbounded.contains(
                "signal figure: NO SPREAD — the declared signal metric (context recall) \
                 is not among the bounded figures below"
            ),
            "{unbounded}"
        );
    }

    /// At five repetitions a figure carries a real `mean ± 2σ` noise band, and
    /// that is a different claim from a range of two: the metric is expected to
    /// wander within the interval, not merely to have been observed at its
    /// ends. Printed as a bare min..max spread, the repetitions that bought the
    /// stronger statistic buy a reader nothing.
    #[test]
    fn a_band_figure_prints_its_interval_and_a_range_figure_does_not() {
        let mut report = repeated_report();
        let stability = report.stability.as_mut().expect("the fixture repeats");
        stability.headline.insert(
            "mrr".to_owned(),
            metric_stability(
                &[Some(0.60), Some(0.62), Some(0.64), Some(0.66), Some(0.68)],
                0.5,
            )
            .expect("five repetitions"),
        );
        let text = render(&report, "band-interval");
        assert!(
            text.contains("spread 0.0800  median 0.6400  basis band 0.6400 ±0.0632 (mean ± 2σ)"),
            "{text}"
        );
        // The headline accuracy landed in two of the five repetitions, so it
        // supports no interval and its line carries the basis name alone.
        assert!(
            text.contains("spread 0.0453  median 0.6507  basis range"),
            "{text}"
        );
        assert!(
            !text.contains("basis range 0."),
            "a two-observation figure must not print an interval: {text}"
        );
    }

    /// The reason a dimension has no spread belongs beside its own row, not in
    /// the headline list: a bare tag printed among the headline figures reads
    /// as a headline figure.
    #[test]
    fn the_reason_a_dimension_has_no_spread_is_printed_beside_its_own_row_only() {
        let mut report = repeated_report();
        report
            .metrics
            .per_dimension
            .extend(super::tests::dimension("multi_hop", None, 0, 0, 0));
        let stability = report.stability.as_mut().expect("the fixture repeats");
        stability.unbounded.insert(
            "multi_hop".to_owned(),
            "no repetition produced this figure".to_owned(),
        );
        let text = render(&report, "dimension-unbounded");
        assert!(
            text.contains("    stability: NO SPREAD — no repetition produced this figure"),
            "{text}"
        );
        assert_eq!(
            text.matches("multi_hop").count(),
            1,
            "the tag belongs to the per-dimension table, not the headline list: {text}"
        );
    }

    /// The per-capability table is where a reader meets a capability's
    /// figures, so that is where its spread basis and its unbounded figures
    /// belong.
    #[test]
    fn a_capability_figure_carries_its_basis_and_its_unbounded_reasons() {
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

        let text = render(&report, "capability-basis");
        assert!(
            text.contains(
                "stability accuracy: repetitions [0.7, 0.65], spread 0.0500, median 0.6750, \
                 basis range (3 of 5 repetitions produced no value)"
            ),
            "{text}"
        );
        assert!(
            text.contains("stability ndcg_at_5: NO SPREAD — no repetition produced this figure"),
            "{text}"
        );
        assert!(
            !text.contains("per_capability.fact_recall"),
            "the key is rendered beside its own axis, not as a flat path: {text}"
        );
    }
}

#[cfg(test)]
mod write_path_caveat_tests {

    use super::*;
    use crate::bench::report::format::Reporter;
    use crate::bench::report::run_report::{DrainBarrierStats, ExtractionHealth};
    use crate::bench::report::shape::BenchmarkMeta;
    use crate::bench::score::metrics::compute_full_metrics;
    use crate::client::drain::DrainVerdict;

    /// The smallest report that renders: a read-only run with nothing to say
    /// about the write path, which each test then gives one fact to.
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
                let report = sample_report()
                    .with_extraction(Some(health))
                    .expect("raw invalid-series fixture");
                let output = render(&report, &format!("invalid-series-{index}-{pair}"));
                assert!(
                    output.contains("partially observed"),
                    "case {index}/{pair}: {output}"
                );
                if index == 3 {
                    assert!(output.contains("<invalid>& unobserved"), "{output}");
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
            let report = sample_report()
                .with_extraction(Some(health))
                .expect("raw availability fixture");
            let output = render(&report, &format!("availability-{index}"));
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

    fn sample_report() -> BenchmarkReport {
        let meta = BenchmarkMeta::new("locomo", "LoCoMo", "", "heuristic", 1);
        BenchmarkReport::build(
            meta,
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly")
    }

    /// `label` must be unique per test: these run in parallel in one process,
    /// so a shared path lets one test read another's output — which is how
    /// this helper first "proved" a flushed drain printed a DRAIN line.
    fn render(report: &BenchmarkReport, label: &str) -> String {
        let out = std::env::temp_dir().join(format!(
            "brain-eval-write-path-caveat-{}-{}.txt",
            std::process::id(),
            label
        ));
        super::TextReporter.write(report, &out).expect("write");
        let text = std::fs::read_to_string(&out).expect("read back");
        let _ = std::fs::remove_file(&out);
        text
    }

    /// An unsettled drain must reach the summary, because it is the one fact
    /// that turns an accuracy figure into a lower bound.
    ///
    /// Its counters must NOT read as this run's output. They are cumulative
    /// per-process Prometheus counters read absolutely: two archived runs of
    /// the same corpus report 5527 and 5315 extractor items — it went down,
    /// so those were separate server processes.
    #[test]
    fn an_unflushed_drain_warns_in_the_summary() {
        let mut report = sample_report();
        let observed_write_path = Some(DrainBarrierStats {
            extractor_items_written: Some(5315),
            statement_rows_embedded: Some(369),
            flushed: false,
            verdict: Some(DrainVerdict::QueuesNotEmpty),
        });
        report = report
            .with_drain(observed_write_path)
            .expect("raw fixture assembly");
        let text = render(&report, "unflushed");
        assert!(text.contains("DRAIN"), "{text}");
        assert!(text.contains("NOT proven settled"), "{text}");
        assert!(text.contains("floor, not a measurement"), "{text}");
        assert!(text.contains("cumulative per-process totals"), "{text}");
        assert!(
            !text.contains("(5315 extractor item(s) written"),
            "a server-lifetime total must not be printed as this run's count: {text}"
        );
        // The verdict names the laggard's stage, which is the difference
        // between a reader going to look at a queue and a reader guessing.
        assert!(
            text.contains("the write-path queues still held work"),
            "{text}"
        );
    }

    /// Each unsettled verdict is a different thing to go and fix, and the
    /// line has to carry which one — a reader handed only "not proven settled"
    /// goes looking at the extractor whatever actually happened.
    #[test]
    fn every_unsettled_verdict_names_itself_in_the_summary() {
        for (label, verdict) in [
            ("queues", DrainVerdict::QueuesNotEmpty),
            ("counters", DrainVerdict::CountersStillMoving),
            ("gauge", DrainVerdict::GaugeLost),
            ("unscraped", DrainVerdict::NeverScraped),
        ] {
            let mut report = sample_report();
            let observed_write_path = Some(DrainBarrierStats {
                extractor_items_written: Some(5315),
                statement_rows_embedded: Some(369),
                flushed: false,
                verdict: Some(verdict),
            });
            report = report
                .with_drain(observed_write_path)
                .expect("raw fixture assembly");
            let text = render(&report, label);
            assert!(
                text.contains(verdict.as_str()),
                "the DRAIN line must say {verdict:?}: {text}"
            );
        }
    }

    /// A metrics endpoint that never answered is not a slow extractor.
    ///
    /// Both arrive here as `flushed: false`, and the line used to read the
    /// same for either: "reads may have raced extraction ... a floor, not a
    /// measurement". That is a claim about the write path, and an
    /// unreachable endpoint supports no claim about it — the thing to go and
    /// fix is almost always the metrics address. The counters cannot settle
    /// it either: they are `None`, because nothing looked.
    #[test]
    fn a_never_scraped_drain_is_not_reported_as_a_racing_extractor() {
        let mut report = sample_report();
        let observed_write_path = Some(DrainBarrierStats {
            extractor_items_written: None,
            statement_rows_embedded: None,
            flushed: false,
            verdict: Some(DrainVerdict::NeverScraped),
        });
        report = report
            .with_drain(observed_write_path)
            .expect("raw fixture assembly");
        let text = render(&report, "never-scraped");
        assert!(
            text.contains("the metrics endpoint never answered a single scrape"),
            "{text}"
        );
        assert!(text.contains("NOT observed at all"), "{text}");
        assert!(
            !text.contains("floor, not a measurement"),
            "a wait that observed nothing cannot bound the figures below: {text}"
        );
        assert!(
            !text.contains("0 extractor item(s) written"),
            "an unscraped counter must not print as a count of zero: {text}"
        );
    }

    /// A drain recorded before the verdict existed. `reports/` holds such
    /// artifacts and a read-only run renders them, so the line has to admit
    /// the gap rather than pick one of the six causes.
    #[test]
    fn a_verdict_less_drain_says_so_instead_of_guessing() {
        let mut report = sample_report();
        let observed_write_path = Some(DrainBarrierStats::default());
        report = report
            .with_drain(observed_write_path)
            .expect("raw fixture assembly");
        let text = render(&report, "no-verdict");
        assert!(text.contains("records no reason"), "{text}");
        assert!(text.contains("No drain counter was observed"), "{text}");
        assert!(
            !text.contains("0 extractor item(s) written"),
            "an unscraped counter must not print as a count of zero: {text}"
        );
    }

    /// The publication bar requires task completeness and a settled write
    /// path. An ingesting run needs a recorded settled drain to qualify.
    #[test]
    fn an_unflushed_drain_fails_the_publication_bar() {
        let mut report = sample_report();
        let task_evidence = crate::bench::report::shape::task_completeness(&[], &[]);
        report = report
            .with_task_completeness(task_evidence)
            .expect("raw fixture assembly");
        report = report
            .with_drain(Some(DrainBarrierStats {
                flushed: true,
                verdict: Some(DrainVerdict::QueuesEmpty),
                ..DrainBarrierStats::default()
            }))
            .expect("raw fixture assembly");
        assert!(
            report.meets_publication_bar(),
            "a complete run with a settled drain clears the bar"
        );
        let observed_write_path = Some(DrainBarrierStats {
            extractor_items_written: Some(5315),
            statement_rows_embedded: Some(369),
            flushed: false,
            verdict: Some(DrainVerdict::QueuesNotEmpty),
        });
        report = report
            .with_drain(observed_write_path)
            .expect("raw fixture assembly");
        assert!(!report.meets_publication_bar());
        let text = render(&report, "bar");
        assert!(text.contains("publication_bar=false"), "{text}");
        let cause = format!(
            "write path not settled: {}",
            DrainVerdict::QueuesNotEmpty.as_str()
        );
        assert!(
            text.contains(&cause),
            "the line must name which half of the bar failed: {text}"
        );
    }

    /// A settled drain is the expected case and earns no line.
    #[test]
    fn a_flushed_drain_is_silent() {
        let mut report = sample_report();
        let observed_write_path = Some(DrainBarrierStats {
            extractor_items_written: Some(10),
            statement_rows_embedded: Some(10),
            flushed: true,
            verdict: Some(DrainVerdict::QueuesEmpty),
        });
        report = report
            .with_drain(observed_write_path)
            .expect("raw fixture assembly");
        assert!(!render(&report, "flushed").contains("DRAIN"));
    }

    /// Dropped input caps recall before retrieval is reached, so it is
    /// reported even though it is not an error.
    ///
    /// The reasons matter more than the total: `dropped: 65` alone cannot
    /// distinguish a corpus the schema rejects from one a new normalisation
    /// rule prunes, and establishing which took a forensic reconstruction
    /// from the stored graph rows. The scrape had the labels all along.
    #[test]
    fn dropped_extraction_items_warn_in_the_summary() {
        let mut report = sample_report();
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
        report = report
            .with_extraction(observed_write_path)
            .expect("raw fixture assembly");
        let text = render(&report, "dropped");
        assert!(text.contains("EXTRACTION"), "{text}");
        assert!(text.contains("65 item(s) dropped"), "{text}");
        assert!(text.contains("clause_object 32"), "{text}");
        assert!(text.contains("subject_unresolved 33"), "{text}");
        assert!(
            text.contains("a subset of the dropped total"),
            "the reasons cover only the apply pass, so they need not sum to \
             `dropped`: {text}"
        );
    }

    /// A clean extraction earns no line either.
    #[test]
    fn clean_extraction_is_silent() {
        let mut report = sample_report();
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
        report = report
            .with_extraction(observed_write_path)
            .expect("raw fixture assembly");
        assert!(!render(&report, "clean").contains("EXTRACTION"));
    }

    /// A read-only run has neither value, and must not grow a caveat it
    /// cannot support.
    #[test]
    fn absent_write_path_evidence_prints_nothing() {
        let report = sample_report();
        let text = render(&report, "absent");
        assert!(!text.contains("DRAIN"), "{text}");
        assert!(!text.contains("EXTRACTION"), "{text}");
    }
}

/// The encode stage latency table, whose figures are the truncating ranks
/// `aggregate_stage_latency` computes rather than any average.
#[cfg(test)]
mod stage_latency_tests {
    use crate::bench::report::format::Reporter;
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

    /// The first figure of this table is the p50 order statistic, never the
    /// mean of two middle observations. Four durations settle it: the rank
    /// answers 30 where a median answers 25, so a column headed `median`
    /// named a figure the aggregator does not compute.
    ///
    /// The row's bytes are pinned whole: `p50` and `p95` are labels of one
    /// width, so the two figure columns line up with each other.
    #[test]
    fn the_stage_table_names_the_percentile_it_prints() {
        let mut report = BenchmarkReport::build(
            BenchmarkMeta::new("locomo", "LoCoMo", "", "heuristic", 0),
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
        let out = std::env::temp_dir().join(format!(
            "brain-eval-text-stage-latency-{}.txt",
            std::process::id()
        ));
        super::TextReporter.write(&report, &out).expect("write");
        let text = std::fs::read_to_string(&out).expect("read back");
        let _ = std::fs::remove_file(&out);

        let table = text
            .split_once("Encode stage latency (per-memory trace, µs)\n")
            .expect("the stage table renders")
            .1;
        let rows: Vec<&str> = table.lines().take(2).collect();
        assert_eq!(rows[0], "------------------------------------------");
        assert_eq!(
            rows[1],
            "  persist          p50       30  p95       40  failures    0  timeouts    0"
        );
        assert!(
            !rows[1].contains("median"),
            "the figure is the p50 rank, not a median: {}",
            rows[1]
        );
    }
}
