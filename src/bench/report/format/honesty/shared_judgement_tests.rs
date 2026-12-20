use std::sync::atomic::{AtomicUsize, Ordering};

use super::{drain_caveat, Blocker, ScoringRegime};
use crate::bench::config::RepeatScope;
use crate::bench::report::format::esc;
use crate::bench::report::format::html::HtmlReporter;
use crate::bench::report::format::text::TextReporter;
use crate::bench::report::format::Reporter;
use crate::bench::report::run_report::DrainBarrierStats;
use crate::bench::report::shape::{BenchmarkMeta, BenchmarkReport, CompetitorRow};
use crate::bench::score::metrics::compute_full_metrics;
use crate::bench::score::stats::{metric_stability, StabilityReport};
use crate::client::drain::DrainVerdict;

fn competitor() -> CompetitorRow {
    CompetitorRow {
        system: "GPT-4 (full-context)".to_owned(),
        accuracy: 0.58,
        source: "Maharana et al., ACL 2024".to_owned(),
        note: String::new(),
    }
}

/// A heuristic, read-scope, unrepeated run: the canary shape most runs
/// actually have, with a graded figure so the regime has something to
/// classify.
fn canary() -> BenchmarkReport {
    let mut report = BenchmarkReport::build(
        BenchmarkMeta::new("locomo", "LoCoMo", "", "heuristic", 1),
        compute_full_metrics(&[], &[]),
        vec![competitor()],
        Vec::new(),
        Vec::new(),
    )
    .expect("raw fixture assembly");
    report.metrics.accuracy = Some(0.6734);
    report.metrics.graded_questions = 199;
    report.metrics.correct = 134;
    report
}

/// A run whose protocol, task set and repetitions all clear — the only
/// shape that reaches the branch inviting the comparison.
fn comparable_with_drain(drain: Option<DrainBarrierStats>) -> BenchmarkReport {
    let mut metrics = compute_full_metrics(&[], &[]);
    metrics.accuracy = Some(0.6734);
    metrics.total_questions = 199;
    metrics.graded_questions = 199;
    metrics.correct = 134;
    metrics.incorrect = 65;
    let meta = BenchmarkMeta::new("locomo", "LoCoMo", "", "llm:openai:gpt-4o-mini@v3", 199)
        .repetition_fixture(RepeatScope::Full, 5);
    let report = BenchmarkReport::build(meta, metrics, vec![competitor()], Vec::new(), Vec::new())
        .expect("raw fixture assembly");
    let report = report.with_drain(drain).expect("raw fixture drain");
    let mut stability = StabilityReport {
        scope: RepeatScope::Full,
        repetitions: 5,
        ..StabilityReport::default()
    };
    stability.headline.insert(
        "accuracy".to_owned(),
        metric_stability(&[Some(0.6734), Some(0.6731)], 0.5).expect("two repetitions"),
    );
    report.with_stability_fixture(stability)
}

fn comparable() -> BenchmarkReport {
    comparable_with_drain(None)
}

/// A partial-credit run, which is the branch both renderers assemble out
/// of a label and a body rather than one sentence.
fn partial_credit() -> BenchmarkReport {
    let mut report = comparable();
    report.metrics.accuracy = Some(0.4925);
    report.metrics.correct = 35;
    report.metrics.partial = 126;
    report.metrics.incorrect = 38;
    report
}

/// A run whose write path was observed still working, so every figure is a
/// floor.
fn unsettled_drain() -> BenchmarkReport {
    let observed_write_path = Some(DrainBarrierStats {
        extractor_items_written: Some(5315),
        statement_rows_embedded: Some(369),
        flushed: false,
        verdict: Some(DrainVerdict::QueuesNotEmpty),
    });
    comparable_with_drain(observed_write_path)
}

/// A run whose metrics endpoint never answered, which supports no claim
/// about the write path either way.
fn never_scraped() -> BenchmarkReport {
    let observed_write_path = Some(DrainBarrierStats {
        extractor_items_written: None,
        statement_rows_embedded: None,
        flushed: false,
        verdict: Some(DrainVerdict::NeverScraped),
    });
    comparable_with_drain(observed_write_path)
}

/// A failed scrape with no complete observation says settlement is
/// unattested, not that the figures form a measured lower bound.
fn unobserved() -> BenchmarkReport {
    let drain = Some(DrainBarrierStats {
        extractor_items_written: None,
        statement_rows_embedded: None,
        flushed: false,
        verdict: Some(DrainVerdict::Unobserved),
    });
    comparable_with_drain(drain)
}

/// Renderings so far in this process. Two tests in this module render the
/// same fixture under the same name, and they run in parallel in one
/// process, so the path is made unique per CALL rather than per fixture:
/// a shared path lets one rendering read — or delete — another's output.
static RENDERS: AtomicUsize = AtomicUsize::new(0);

/// Both reporters, over one report. `label` names the fixture in the
/// assertion messages and does not have to be unique.
fn render_both(report: &BenchmarkReport, label: &str) -> (String, String) {
    let dir = std::env::temp_dir();
    let unique = format!(
        "{}-{}",
        std::process::id(),
        RENDERS.fetch_add(1, Ordering::Relaxed)
    );
    let text_path = dir.join(format!("brain-eval-shared-judgement-{unique}-{label}.txt"));
    let html_path = dir.join(format!("brain-eval-shared-judgement-{unique}-{label}.html"));
    TextReporter.write(report, &text_path).expect("write text");
    HtmlReporter.write(report, &html_path).expect("write html");
    let text = std::fs::read_to_string(&text_path).expect("read back text");
    let html = std::fs::read_to_string(&html_path).expect("read back html");
    let _ = std::fs::remove_file(&text_path);
    let _ = std::fs::remove_file(&html_path);
    (text, html)
}

#[test]
fn real_repeated_report_names_later_execution_failures_in_text_and_html() {
    use crate::bench::report::shape::{
        DerivationObservations, IngestObservations, RepetitionBlockReason, TaskCompleteness,
    };

    let clean = BenchmarkReport::measured_repetition_fixture();
    let first_accuracy = clean.metrics.accuracy;
    let cause = "later <ingest> refused & unsafe";
    let later = BenchmarkReport::measured_repetition_fixture();
    let mut results = later.per_question;
    results[0].retrieval_failed = true;
    let meta = later
        .meta
        .with_task_completeness(TaskCompleteness::from_observations(
            &["q1".to_owned()],
            &results,
            IngestObservations::new(1, Some(cause.to_owned())),
            DerivationObservations::default(),
        ))
        .expect("raw task observations");
    let failed = BenchmarkReport::build(
        meta,
        compute_full_metrics(&results, &[]),
        Vec::new(),
        results,
        Vec::new(),
    )
    .expect("raw fixture assembly");
    let report = BenchmarkReport::from_repetitions(
        vec![
            clean,
            failed,
            BenchmarkReport::measured_repetition_fixture(),
        ],
        0.0,
        RepeatScope::Full,
    )
    .expect("matching raw observations construct a repeated report");
    assert_eq!(report.metrics.accuracy, first_accuracy);
    assert!(!report.meets_publication_bar());
    assert!(Blocker::of(&report).contains(&Blocker::PublicationBar));
    let evidence = report
        .meta
        .task_completeness
        .repetition_evidence()
        .expect("all-run evidence");
    assert!(evidence.blockers().iter().any(|blocker| {
        blocker.run_index() == 2
            && matches!(blocker.reason(), RepetitionBlockReason::FailedIngest {
                    conversations: 1,
                    cause: Some(original),
                } if original == cause)
    }));
    let (text, html) = render_both(&report, "later-ingest-refusal");
    assert!(text.contains("publication_bar=false"), "{text}");
    let refusal = shared_publication_refusal(&text, &html);
    assert!(refusal.contains("run 2: 1 failed task(s)"), "{refusal}");
    assert!(
        refusal.contains("run 2: 1 conversation(s) failed ingest"),
        "{refusal}"
    );
    assert!(text.contains(cause), "{text}");
    assert!(html.contains("run 2"), "{html}");
    assert!(
        html.contains("later &lt;ingest&gt; refused &amp; unsafe"),
        "{html}"
    );
    assert!(!html.contains("<ingest>"), "unescaped cause: {html}");
}

#[test]
fn repeated_fresh_runs_report_unattested_settlement() {
    let runs = (0..3)
        .map(|_| {
            BenchmarkReport::measured_repetition_fixture()
                .with_drain(Some(DrainBarrierStats {
                    verdict: Some(DrainVerdict::Unobserved),
                    ..DrainBarrierStats::default()
                }))
                .expect("raw fixture drain")
        })
        .collect();
    let report = BenchmarkReport::from_repetitions(runs, 0.0, RepeatScope::Full)
        .expect("compatible fresh passes");
    assert_eq!(report.meta.task_completeness.failed, 0);
    assert!(!report.meets_publication_bar());
    let (text, html) = render_both(&report, "repeated-unobserved");
    let refusal = shared_publication_refusal(&text, &html);
    assert!(refusal.starts_with("write-path settlement was unattested"));
    assert!(refusal.contains("run 3: write path not settled"));
    for artifact in [&text, &html] {
        assert!(!artifact.contains("every task must succeed"), "{artifact}");
        assert!(!artifact.contains("is a floor"), "{artifact}");
    }
}

#[test]
fn repeated_external_replay_reports_its_protocol_blocker() {
    let runs = (0..3)
        .map(|_| {
            let raw = BenchmarkReport::measured_repetition_fixture();
            let meta = raw
                .meta
                .with_repeat_scope(RepeatScope::Read)
                .expect("raw read scope")
                .with_corpus_caveats(vec!["external corpus evidence".to_owned()])
                .expect("raw corpus caveats");
            BenchmarkReport::build(meta, raw.metrics, Vec::new(), raw.per_question, Vec::new())
                .expect("raw replay fixture")
        })
        .collect();
    let report = BenchmarkReport::from_repetitions(runs, 0.0, RepeatScope::Read)
        .expect("compatible replay passes");
    assert_eq!(report.meta.task_completeness.failed, 0);
    assert!(report.drain.is_none());
    assert!(!report.meets_publication_bar());
    let (text, html) = render_both(&report, "external-replay");
    let refusal = shared_publication_refusal(&text, &html);
    assert!(refusal.contains("run 1: read-scope"), "{refusal}");
    assert!(!refusal.contains("write"), "{refusal}");
    assert!(!refusal.contains("task"), "{refusal}");
}

#[test]
fn both_reporters_state_the_same_scoring_regime() {
    for (label, report) in [
        ("canary", canary()),
        ("comparable", comparable()),
        ("partial", partial_credit()),
    ] {
        let regime = ScoringRegime::of(
            report.metrics.correct,
            report.metrics.partial,
            report.metrics.graded_questions,
            &report.meta.judge_type,
        );
        let statement = regime.statement();
        let (text, html) = render_both(&report, label);
        assert!(
            text.contains(&statement),
            "{label}: the text report states a regime this module did not reach: {text}"
        );
        assert!(
            html.contains(&esc(&statement)),
            "{label}: the HTML page states a regime this module did not reach: {html}"
        );
    }
}

/// A gate that fires has to fire on both surfaces, and a gate that clears
/// has to be silent on both. A report refused in the file and quotable on
/// the page is the failure this test exists for.
#[test]
fn both_reporters_refuse_on_the_same_gates() {
    for (label, report) in [
        ("canary", canary()),
        ("comparable", comparable()),
        ("partial", partial_credit()),
        ("unsettled", unsettled_drain()),
    ] {
        let blockers = Blocker::of(&report);
        let (text, html) = render_both(&report, label);
        for blocker in [
            Blocker::Protocol,
            Blocker::PublicationBar,
            Blocker::Instability,
        ] {
            let fired = blockers.contains(&blocker);
            let claim = blocker.claim();
            assert_eq!(
                text.contains(claim),
                fired,
                "{label}: the text report disagrees with this module about {blocker:?}: {text}"
            );
            assert_eq!(
                html.contains(claim),
                fired,
                "{label}: the HTML page disagrees with this module about {blocker:?}: {html}"
            );
        }
        // The run-level refusal is one sentence, and a report that prints
        // it on one surface only lets a reader pick the surface that
        // agrees with them.
        let refused = "must NOT be quoted against the rows below";
        let expected = !blockers.is_empty() && report.metrics.graded_questions > 0;
        assert_eq!(text.contains(refused), expected, "{label}: {text}");
        assert_eq!(html.contains(refused), expected, "{label}: {html}");
    }
}

fn assert_publication_refusal(text: &str, html: &str, cause: &str) {
    assert_eq!(shared_publication_refusal(text, html), cause);
}

fn shared_publication_refusal<'a>(text: &'a str, html: &str) -> &'a str {
    let wording = text
        .lines()
        .find_map(|line| line.strip_prefix("PUBLICATION  : "))
        .expect("text publication refusal");
    assert!(
        html.contains(&format!(
            "<span class=\"tag\">publication</span>{}</div>",
            esc(wording)
        )),
        "{html}"
    );
    wording
        .strip_prefix("does not meet the publication bar; ")
        .expect("publication refusal prefix")
}

#[test]
fn both_reporters_state_the_same_drain_caveat() {
    let floor = "the write path was never proven settled, so every figure is a floor";
    let unattested = "write-path settlement was unattested";
    for (label, report, cause) in [
        ("unsettled", unsettled_drain(), floor),
        ("unscraped", never_scraped(), unattested),
        ("unobserved", unobserved(), unattested),
    ] {
        assert!(report.meta.task_completeness.meets_publication_bar);
        assert!(!report.meets_publication_bar());
        let drain = report.drain.as_ref().expect("the fixture carries a drain");
        let caveat = drain_caveat(drain);
        let (text, html) = render_both(&report, label);
        assert!(text.contains(&caveat), "{label}: {text}");
        assert!(html.contains(&esc(&caveat)), "{label}: {html}");
        assert_publication_refusal(&text, &html, cause);
        if cause == unattested {
            assert!(!text.contains("is a floor"), "{label}: {text}");
            assert!(!html.contains("is a floor"), "{label}: {html}");
        }
    }
}

#[test]
fn unconfirmed_ack_completion_is_unattested_at_read_time_in_both_formats() {
    let drain = DrainBarrierStats::declared_stages_unconfirmed_at_read();
    let report = comparable_with_drain(Some(drain));
    assert!(!report.meets_publication_bar());
    let (text, html) = render_both(&report, "unconfirmed-ack");
    let cause = "write-path completion was unattested when reads started";
    assert_publication_refusal(
        &text,
        &html,
        DrainVerdict::DeclaredStagesUnconfirmedAtRead.as_str(),
    );
    for artifact in [&text, &html] {
        assert!(artifact.contains(cause));
        assert!(artifact.contains("Accuracy figures are unattested."));
        assert!(!artifact.contains("is a floor"));
    }
}

/// A settled write path is the expected case and earns no caveat on either
/// surface, or the caveat's absence stops meaning anything.
#[test]
fn neither_reporter_invents_a_drain_caveat() {
    let observed_write_path = Some(DrainBarrierStats {
        extractor_items_written: Some(10),
        statement_rows_embedded: Some(10),
        flushed: true,
        verdict: Some(DrainVerdict::QueuesEmpty),
    });
    let report = comparable_with_drain(observed_write_path);
    let (text, html) = render_both(&report, "flushed");
    assert!(!text.contains("NOT proven settled"), "{text}");
    assert!(!html.contains("NOT proven settled"), "{html}");
}
