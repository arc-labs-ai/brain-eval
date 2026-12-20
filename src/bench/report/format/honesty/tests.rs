use super::regime::partial_share;
use super::{
    drain_caveat, scored_points, Blocker, BlockerDetail, CompetitorComparison, ScoringRegime,
};
use crate::bench::config::RepeatScope;
use crate::bench::core::outcome::Verdict;
use crate::bench::report::run_report::DrainBarrierStats;
use crate::bench::report::shape::{BenchmarkMeta, BenchmarkReport};
use crate::bench::score::metrics::compute_full_metrics;
use crate::client::drain::DrainVerdict;

/// The grading scale lives in [`Verdict::score`]; this module only
/// reconstructs the points from the counts. Derived from that function
/// rather than from the literal 0.5, so a change to the scale fails here
/// instead of silently making every scored-points figure wrong.
#[test]
fn scored_points_follow_the_scorers_scale() {
    let correct = 35;
    let partial = 126;
    let expected =
        correct as f64 * Verdict::Correct.score() + partial as f64 * Verdict::Partial.score();
    assert!((scored_points(correct, partial) - expected).abs() < f64::EPSILON);
    assert!((scored_points(0, 0) - 0.0).abs() < f64::EPSILON);
}

/// A run that earned no points at all has no denominator for the share,
/// and a percentage of nothing is not 100%.
#[test]
fn a_zero_point_run_carries_no_partial_share() {
    assert!((partial_share(0.0, 0.0) - 0.0).abs() < f64::EPSILON);
}

#[test]
fn the_regime_of_a_partial_credit_run_quantifies_the_share() {
    let regime = ScoringRegime::of(35, 126, 199, "llm:openai:gpt-4o-mini@v3");
    assert!(regime.refuses());
    let note = regime.statement();
    assert!(note.contains("PARTIAL CREDIT"), "{note}");
    assert!(note.contains("126 partial answer(s) at 0.5"), "{note}");
    assert!(note.contains("63.0 of the 98.0 scored points"), "{note}");
    assert!(note.contains("64.3% of the figure"), "{note}");
    assert!(note.contains("0.1759 (35/199)"), "{note}");
    assert!(note.contains("Do NOT quote"), "{note}");
}

#[test]
fn a_partial_free_llm_graded_run_is_binary_and_refuses_nothing() {
    let regime = ScoringRegime::of(134, 0, 199, "llm:openai:gpt-4o-mini@v3");
    assert_eq!(regime, ScoringRegime::BinaryJudged { graded: 199 });
    assert!(!regime.refuses());
    let note = regime.statement();
    assert!(note.starts_with("binary"), "{note}");
    assert!(note.contains("directly comparable"), "{note}");
}

/// The heuristic judge is binary too, so the partial-free branch does not
/// imply an LLM-graded run. A matching regime is not a matching judge.
#[test]
fn a_heuristically_graded_run_refuses_its_own_figure() {
    let regime = ScoringRegime::of(134, 0, 199, "heuristic");
    assert_eq!(regime, ScoringRegime::BinaryHeuristic { graded: 199 });
    assert!(regime.refuses());
    let note = regime.statement();
    assert!(note.contains("heuristically graded"), "{note}");
    assert!(note.contains("not publishable"), "{note}");
    assert!(
        !note.contains("directly comparable"),
        "a heuristic run must not claim comparability: {note}"
    );
}

#[test]
fn an_ungraded_run_claims_no_regime() {
    let regime = ScoringRegime::of(0, 0, 0, "heuristic");
    assert_eq!(regime, ScoringRegime::NotMeasured);
    assert!(!regime.refuses());
    let note = regime.statement();
    assert!(note.contains("not measured"), "{note}");
    assert!(!note.contains("binary"), "{note}");
}

/// The gates come off the report, not off the scoring counts: a heuristic,
/// read-scope, unrepeated, debug-built run is a canary whose task set
/// nonetheless completed.
#[test]
fn the_blockers_read_the_protocol_off_the_report() {
    let mut meta = BenchmarkMeta::new("test", "Test", "", "heuristic", 0);
    let task_evidence = crate::bench::report::shape::task_completeness(&[], &[]);
    meta = meta
        .with_task_completeness(task_evidence)
        .expect("raw fixture assembly");
    let report = BenchmarkReport::build(
        meta,
        compute_full_metrics(&[], &[]),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .expect("raw fixture assembly");
    assert_eq!(Blocker::of(&report), vec![Blocker::Protocol]);
}

/// Three gates, three different runs to do again, so each names its own
/// remedy and points at its own line of the report.
#[test]
fn each_blocker_points_at_the_line_that_details_it() {
    assert_eq!(
        Blocker::Protocol.detail(),
        BlockerDetail::Line {
            line: "verdict",
            states: "names the conditions that failed",
        }
    );
    assert_eq!(
        Blocker::PublicationBar.detail(),
        BlockerDetail::Line {
            line: "PUBLICATION",
            states: "names which half of it failed",
        }
    );
    assert_eq!(
        Blocker::Instability.detail(),
        BlockerDetail::Block("see the stability block above")
    );
    // The claim names the gate and nothing else: the detail is where the
    // reader is sent, so the claim must not pre-empt it in either medium.
    for blocker in [
        Blocker::Protocol,
        Blocker::PublicationBar,
        Blocker::Instability,
    ] {
        assert!(!blocker.claim().contains('`'), "{}", blocker.claim());
        assert!(!blocker.claim().contains('<'), "{}", blocker.claim());
    }
}

/// An ungraded run has no figure of ours, so the comparison is classified
/// before the gates are consulted and no gate can manufacture a warning
/// about a number that does not exist.
#[test]
fn an_ungraded_comparison_outranks_every_gate() {
    assert_eq!(
        CompetitorComparison::of(0, 0, 0, true, None),
        CompetitorComparison::NothingGraded
    );
    assert_eq!(CompetitorComparison::NothingGraded.refusal_label(), None);
    let statement = CompetitorComparison::NothingGraded.statement();
    assert!(
        statement.contains("nothing in this run was graded"),
        "{statement}"
    );
}

/// The comparable branch is the only one that invites the comparison, so it
/// is the one that bounds it by the question-sampling interval — and points
/// at the block that prints the numbers rather than printing them twice.
#[test]
fn a_comparable_binary_run_is_bounded_by_the_sampling_interval() {
    let bounded = CompetitorComparison::of(
        134,
        0,
        199,
        false,
        Some(crate::bench::score::stats::ConfidenceInterval {
            point: 0.6734,
            lower: 0.608,
            upper: 0.734,
            level: 0.95,
            resamples: 1000,
        }),
    )
    .statement();
    assert!(bounded.contains("directly comparable"), "{bounded}");
    assert!(
        bounded.contains("question-sampling CI on our accuracy printed in the stability block"),
        "{bounded}"
    );
    assert!(
        !bounded.contains("0.0630") && !bounded.contains("0.6080"),
        "the interval is printed beside the headline accuracy, not twice: {bounded}"
    );

    let unbounded = CompetitorComparison::of(134, 0, 199, false, None).statement();
    assert!(unbounded.contains("directly comparable"), "{unbounded}");
    assert!(!unbounded.contains("question-sampling"), "{unbounded}");
    assert!(!unbounded.contains("stability block"), "{unbounded}");
}

/// Both judges score binary, so a canary run produces no partials and its
/// regime matches the published rows exactly. The regime was never the
/// question — the run is.
#[test]
fn a_blocked_binary_run_shares_only_its_regime() {
    let statement = CompetitorComparison::of(134, 0, 199, true, None).statement();
    assert!(
        !statement.contains("directly comparable"),
        "a canary run must not be called comparable: {statement}"
    );
    assert!(
        statement.contains("the regime is the only thing this run shares with them"),
        "{statement}"
    );
}

/// A half credit is a defensive path, not a dead one: the re-score
/// arithmetic still has to print, and it carries the medium-neutral label
/// the renderer tones in its own way.
#[test]
fn a_partial_credit_comparison_carries_the_binary_re_score() {
    let comparison = CompetitorComparison::of(35, 126, 199, true, None);
    assert_eq!(comparison.refusal_label(), Some("not apples-to-apples"));
    let statement = comparison.statement();
    assert!(statement.contains("0.1759 (35/199)"), "{statement}");
    assert!(statement.contains("64.3% of the figure"), "{statement}");
    assert!(
        !statement.contains("not apples-to-apples"),
        "the label is stated once, by the renderer: {statement}"
    );
}

/// A metrics endpoint that never answered is not a slow extractor: it
/// supports no claim about the write path either way, so the caveat must
/// not call the figures below a floor.
#[test]
fn a_never_scraped_drain_is_not_reported_as_a_racing_extractor() {
    let caveat = drain_caveat(&DrainBarrierStats {
        extractor_items_written: None,
        statement_rows_embedded: None,
        flushed: false,
        verdict: Some(DrainVerdict::NeverScraped),
    });
    assert!(caveat.contains("NOT observed at all"), "{caveat}");
    assert!(caveat.contains("unattested"), "{caveat}");
    assert!(
        !caveat.contains("floor, not a measurement"),
        "a wait that observed nothing cannot bound the figures below: {caveat}"
    );
    assert!(
        !caveat.contains("0 extractor item(s) written"),
        "an unscraped counter must not print as a count of zero: {caveat}"
    );
}

fn assert_unobserved(outcome: crate::client::drain::DrainOutcome) {
    assert_eq!(outcome.verdict, DrainVerdict::Unobserved);
    assert!(!outcome.settled());
    assert!(!outcome.proved());
    let serialized = serde_json::to_value(&outcome.stats).expect("serialize observation");
    assert_eq!(
        serialized,
        serde_json::json!({
            "verdict": "unobserved",
            "flushed": false,
            "extractor_items_written": null,
            "statement_rows_embedded": null,
        })
    );
    let caveat = drain_caveat(&outcome.stats);
    assert!(caveat.contains("settlement was unobserved"), "{caveat}");
    assert!(caveat.contains("unattested"), "{caveat}");
    assert!(!caveat.contains("floor"), "{caveat}");
}

#[tokio::test]
async fn missing_metrics_url_is_unobserved() {
    assert_unobserved(crate::client::drain::observe_write_path(None, "test", None).await);
}

#[tokio::test]
async fn unsuccessful_metrics_response_is_unobserved() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind metrics stub");
    let addr = listener.local_addr().expect("metrics stub address");
    let url = reqwest::Url::parse(&format!("http://{addr}/custom-metrics?job=eval"))
        .expect("metrics URL");
    let serve = async {
        let (mut stream, _) = listener.accept().await.expect("accept scrape");
        let mut request_line = vec![0; b"GET /custom-metrics?job=eval HTTP/1.1\r\n".len()];
        stream
            .read_exact(&mut request_line)
            .await
            .expect("read metrics request");
        assert_eq!(request_line, b"GET /custom-metrics?job=eval HTTP/1.1\r\n");
        stream
            .write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n")
            .await
            .expect("reply unavailable");
    };
    let ((), outcome) = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        tokio::join!(
            serve,
            crate::client::drain::observe_write_path(Some(&url), "test", None),
        )
    })
    .await
    .expect("metrics request completed");
    assert_unobserved(outcome);
}

/// Every other give-up observed the pipeline still working, which is what
/// makes the figures below a lower bound — and its counters are the
/// server's lifetime totals, not this run's.
#[test]
fn an_unsettled_drain_bounds_the_figures_from_underneath() {
    let caveat = drain_caveat(&DrainBarrierStats {
        extractor_items_written: Some(5315),
        statement_rows_embedded: Some(369),
        flushed: false,
        verdict: Some(DrainVerdict::QueuesNotEmpty),
    });
    assert!(caveat.contains("NOT proven settled"), "{caveat}");
    assert!(caveat.contains("floor, not a measurement"), "{caveat}");
    assert!(caveat.contains("cumulative per-process totals"), "{caveat}");
    assert!(
        !caveat.contains("(5315 extractor item(s) written"),
        "a server-lifetime total must not read as this run's count: {caveat}"
    );
}

/// An archived report from before the verdict existed admits the gap
/// rather than picking one of the six causes.
#[test]
fn a_verdict_less_drain_says_so_instead_of_guessing() {
    let caveat = drain_caveat(&DrainBarrierStats::default());
    assert!(caveat.contains("records no reason"), "{caveat}");
    assert!(caveat.contains("No drain counter was observed"), "{caveat}");
}

/// Every verdict names itself, or a reader handed only "not proven
/// settled" goes looking at the extractor whatever actually happened.
#[test]
fn every_unsettled_verdict_names_itself() {
    for verdict in [
        DrainVerdict::QueuesNotEmpty,
        DrainVerdict::HypeStillRefreshing,
        DrainVerdict::CountersStillMoving,
        DrainVerdict::GaugeLost,
        DrainVerdict::NeverScraped,
    ] {
        let caveat = drain_caveat(&DrainBarrierStats {
            extractor_items_written: Some(5315),
            statement_rows_embedded: Some(369),
            flushed: false,
            verdict: Some(verdict),
        });
        assert!(
            caveat.contains(verdict.as_str()),
            "the caveat must say {verdict:?}: {caveat}"
        );
    }
}

/// A read-scope run is a canary, which keeps the fixture below honest: its
/// own metadata is what the protocol gate reads.
#[test]
fn a_read_scope_run_is_a_protocol_blocker() {
    let meta = BenchmarkMeta::new("test", "Test", "", "llm:openai:model@v1", 1)
        .repetition_fixture(RepeatScope::Read, 3);
    let report = BenchmarkReport::build(
        meta,
        compute_full_metrics(&[], &[]),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .expect("raw fixture assembly");
    assert!(Blocker::of(&report).contains(&Blocker::Protocol));
}
