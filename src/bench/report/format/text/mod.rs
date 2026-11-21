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
mod scoring;
mod summary;
mod values;

pub(crate) use capability::capability_block;

/// Fixed-width ASCII summary.
pub struct TextReporter;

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
    pub(super) fn dimension(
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
        );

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
mod write_path_caveat_tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::bench::report::format::Reporter;
    use crate::bench::report::run_report::{DrainBarrierStats, ExtractionHealth};
    use crate::bench::report::shape::BenchmarkMeta;
    use crate::bench::score::metrics::compute_full_metrics;
    use crate::client::drain::DrainVerdict;

    /// The smallest report that renders: a read-only run with nothing to say
    /// about the write path, which each test then gives one fact to.
    fn sample_report() -> BenchmarkReport {
        let meta = BenchmarkMeta::new("locomo", "LoCoMo", "", "heuristic", 1);
        BenchmarkReport::build(
            meta,
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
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
        report.drain = Some(DrainBarrierStats {
            extractor_items_written: Some(5315),
            statement_rows_embedded: Some(369),
            flushed: false,
            verdict: Some(DrainVerdict::QueuesNotEmpty),
        });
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

    /// The six verdicts are six different things to go and fix, and the line
    /// has to carry which one — a reader handed only "not proven settled"
    /// goes looking at the extractor whatever actually happened.
    #[test]
    fn every_unsettled_verdict_names_itself_in_the_summary() {
        for (label, verdict) in [
            ("queues", DrainVerdict::QueuesNotEmpty),
            ("hype", DrainVerdict::HypeStillRefreshing),
            ("counters", DrainVerdict::CountersStillMoving),
            ("gauge", DrainVerdict::GaugeLost),
            ("unscraped", DrainVerdict::NeverScraped),
        ] {
            let mut report = sample_report();
            report.drain = Some(DrainBarrierStats {
                extractor_items_written: Some(5315),
                statement_rows_embedded: Some(369),
                flushed: false,
                verdict: Some(verdict),
            });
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
        report.drain = Some(DrainBarrierStats {
            extractor_items_written: None,
            statement_rows_embedded: None,
            flushed: false,
            verdict: Some(DrainVerdict::NeverScraped),
        });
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
        report.drain = Some(DrainBarrierStats::default());
        let text = render(&report, "no-verdict");
        assert!(text.contains("records no reason"), "{text}");
        assert!(text.contains("No drain counter was observed"), "{text}");
        assert!(
            !text.contains("0 extractor item(s) written"),
            "an unscraped counter must not print as a count of zero: {text}"
        );
    }

    /// The publication bar is task completeness AND a settled write path. A
    /// run whose reads raced extraction was publishable — and directly
    /// comparable to a settled one — on task completeness alone.
    #[test]
    fn an_unflushed_drain_fails_the_publication_bar() {
        let mut report = sample_report();
        report.meta.task_completeness.meets_publication_bar = true;
        assert!(
            report.meets_publication_bar(),
            "a complete run with no drain recorded clears the bar"
        );
        report.drain = Some(DrainBarrierStats {
            extractor_items_written: Some(5315),
            statement_rows_embedded: Some(369),
            flushed: false,
            verdict: Some(DrainVerdict::QueuesNotEmpty),
        });
        assert!(!report.meets_publication_bar());
        let text = render(&report, "bar");
        assert!(text.contains("publication_bar=false"), "{text}");
        assert!(
            text.contains("the write path was never proven settled"),
            "the line must name which half of the bar failed: {text}"
        );
    }

    /// A settled drain is the expected case and earns no line.
    #[test]
    fn a_flushed_drain_is_silent() {
        let mut report = sample_report();
        report.drain = Some(DrainBarrierStats {
            extractor_items_written: Some(10),
            statement_rows_embedded: Some(10),
            flushed: true,
            verdict: Some(DrainVerdict::QueuesEmpty),
        });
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
        report.extraction = Some(ExtractionHealth {
            tier_ran_pattern: 419,
            tier_ran_classifier: 419,
            tier_ran_llm: 419,
            tier_failed: 0,
            dropped: 65,
            dropped_by_reason: [
                ("clause_object".to_owned(), 32),
                ("subject_unresolved".to_owned(), 33),
            ]
            .into_iter()
            .collect(),
            entities: 179,
            statements: 370,
            relations: 126,
        });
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
        report.extraction = Some(ExtractionHealth {
            tier_ran_pattern: 419,
            tier_ran_classifier: 419,
            tier_ran_llm: 419,
            tier_failed: 0,
            dropped: 0,
            dropped_by_reason: BTreeMap::new(),
            entities: 179,
            statements: 370,
            relations: 126,
        });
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
