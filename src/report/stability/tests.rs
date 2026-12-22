use super::{build_stability_report, signal_figure, stability_scope_note, UNGATED_FIGURES};
use crate::bench::config::RepeatScope;
use crate::bench::core::outcome::{AnswerKind, QuestionResult, Verdict};
use crate::bench::score::metrics::{compute_full_metrics, SignalMetric};
use crate::bench::score::stats::{SpreadBasis, StabilityVerdict, MIN_BAND_REPETITIONS};
use crate::domain::QuestionType;
use crate::report::shape::{BenchmarkMeta, BenchmarkReport};

fn question(id: &str, qtype: QuestionType, verdict: Verdict) -> QuestionResult {
    QuestionResult {
        question_id: id.to_owned(),
        question_type: qtype,
        dataset_category: None,
        question: String::new(),
        ground_truth: String::new(),
        system_answer: String::new(),
        answer_kind: AnswerKind::Single,
        verdict,
        score: verdict.score(),
        write_latency_ms: 0,
        read_latency_ms: 0,
        tokens_write: 0,
        tokens_read: 0,
        synth_tokens: None,
        memories_retrieved: 1,
        retrieved_memory_contents: vec!["memory".to_owned()],
        judge_reasoning: String::new(),
        context_supported: Some(true),
        context_support_reasoning: String::new(),
        ingestion_failed: false,
        retrieval_failed: false,
        write_attempted: 0,
        write_stored: 0,
        write_deduplicated: 0,
        recall_degraded: None,
        evidence_ranks: None,
    }
}

/// One repetition: four questions over two dimensions, `correct` of them
/// graded right.
fn repetition(correct: usize) -> BenchmarkReport {
    let verdicts = (0..4).map(|i| {
        if i < correct {
            Verdict::Correct
        } else {
            Verdict::Incorrect
        }
    });
    let results: Vec<QuestionResult> = verdicts
        .enumerate()
        .map(|(i, verdict)| {
            let qtype = if i < 2 {
                QuestionType::SingleHop
            } else {
                QuestionType::MultiHop
            };
            question(&format!("q{i}"), qtype, verdict)
        })
        .collect();
    let metrics = compute_full_metrics(&results, &[]);
    let meta = BenchmarkMeta::new("locomo", "LoCoMo", "", "llm:test", results.len());
    BenchmarkReport::build(meta, metrics, Vec::new(), results, Vec::new())
        .expect("raw fixture assembly")
}

/// One repetition whose questions carry a ground truth that is present in
/// what was retrieved, so `compute_retrieval_stats` produces every
/// retrieval figure — including NDCG, which it withholds when no query
/// ranked a relevant memory in its top 10. [`repetition`] leaves `ground_truth` empty, which the retrieval
/// scorer reads as "no query was made", and a report with no retrieval
/// figures cannot show that a signal metric naming one resolves.
fn retrieving_repetition() -> BenchmarkReport {
    let results: Vec<QuestionResult> = (0..4)
        .map(|i| {
            let mut result = question(&format!("q{i}"), QuestionType::SingleHop, Verdict::Correct);
            result.ground_truth = "the gold fact".to_owned();
            result.retrieved_memory_contents = vec!["the gold fact".to_owned()];
            result
        })
        .collect();
    let metrics = compute_full_metrics(&results, &[]);
    let meta = BenchmarkMeta::new("locomo", "LoCoMo", "", "llm:test", results.len());
    BenchmarkReport::build(meta, metrics, Vec::new(), results, Vec::new())
        .expect("raw fixture assembly")
}

#[test]
fn read_scope_note_refuses_to_claim_reproducibility() {
    let note = stability_scope_note(RepeatScope::Read, 3);
    assert!(
        note.contains("do NOT bound run-to-run ingest variance"),
        "{note}"
    );
    assert!(note.contains("ingest"), "{note}");
}

/// The headline failure mode: a three-run spread printed as an interval.
#[test]
fn a_sub_threshold_repetition_count_is_named_a_range_not_an_interval() {
    let note = stability_scope_note(RepeatScope::Full, MIN_BAND_REPETITIONS - 1);
    assert!(note.contains("RANGE, not a confidence interval"), "{note}");
}

#[test]
fn the_band_threshold_unlocks_an_interval_statement() {
    let note = stability_scope_note(RepeatScope::Full, MIN_BAND_REPETITIONS);
    assert!(note.contains("run-to-run band"), "{note}");
}

/// One observation states its limit without claiming evidence of repetition.
#[test]
fn one_observation_does_not_claim_repeatability() {
    let note = stability_scope_note(RepeatScope::Read, 1);
    assert!(
        note.contains("one observation cannot establish repeatability"),
        "{note}"
    );
    assert!(note.contains("each figure's own basis"), "{note}");
}

/// A figure family outside the gate must be named in the note, or it reads
/// as covered.
#[test]
fn the_scope_note_names_every_unrepeated_family() {
    let note = stability_scope_note(RepeatScope::Full, 5);
    for (family, _) in UNGATED_FIGURES {
        assert!(note.contains(family), "{family} missing from: {note}");
    }
}

/// The gap this file closes: the per-dimension breakdown is published and
/// was not gated, so a dimension could move 25 points between repetitions
/// with nothing said about it.
#[test]
fn public_first_report_with_empty_tail_is_valid() {
    let first = repetition(2);
    let stability = crate::report::build_stability_report(&first, &[], 0.0, RepeatScope::Full);
    assert_eq!(stability.repetitions, 1);
    let accuracy = stability
        .headline
        .get("accuracy")
        .expect("first report accuracy");
    assert_eq!(accuracy.repetitions, vec![0.5]);
    assert_eq!(accuracy.samples(), 1);
    assert_eq!(accuracy.basis, SpreadBasis::Point);
    assert_eq!(stability.signal_figure.as_deref(), Some("context_recall"));
}

#[test]
fn per_dimension_accuracy_is_gated() {
    // Repetition 1 gets both single_hop questions right; repetition 2 gets
    // one. The headline moves 0.25 and so does single_hop.
    let stability =
        build_stability_report(&repetition(2), &[repetition(1)], 0.0, RepeatScope::Read);
    assert_eq!(stability.repetitions, 2);
    let dimension = stability
        .per_dimension
        .get("single_hop")
        .expect("single_hop is published, so it must be gated");
    assert!((dimension.spread - 0.5).abs() < 1e-9, "{dimension:?}");
    assert_eq!(dimension.verdict, StabilityVerdict::Unstable);
    assert_eq!(dimension.basis, SpreadBasis::Range);
    assert!(stability.is_unstable());
}

/// A figure no repetition produced must be named, not omitted: omitted, it
/// renders as a naked point estimate beside figures carrying a spread.
#[test]
fn a_figure_without_observations_is_recorded_as_unbounded() {
    let mut reports = [repetition(2), repetition(2)];
    for report in &mut reports {
        report.metrics.context_recall = None;
    }
    let (first, rest) = reports.split_first().expect("test reports are nonempty");
    let stability = build_stability_report(first, rest, 0.0, RepeatScope::Read);
    assert!(!stability.headline.contains_key("context_recall"));
    assert_eq!(
        stability
            .unbounded
            .get("context_recall")
            .map(String::as_str),
        Some("no repetition produced this figure")
    );
    // ...and the families outside the gate are named unconditionally.
    for (family, _) in UNGATED_FIGURES {
        assert!(stability.unbounded.contains_key(*family), "{family}");
    }
}

/// Both uncertainty axes have to reach the report, because quoting a
/// headline against a baseline needs both.
#[test]
fn the_report_carries_the_signal_figure_and_a_sampling_interval() {
    let stability =
        build_stability_report(&repetition(2), &[repetition(3)], 0.0, RepeatScope::Read);
    assert_eq!(
        stability.signal_figure.as_deref(),
        Some("context_recall"),
        "LoCoMo's default signal metric"
    );
    let ci = stability
        .accuracy_sampling_ci
        .expect("graded questions supply a sample");
    assert!(ci.lower <= ci.point && ci.point <= ci.upper);
    assert!(
        ci.half_width() > stability.headline["accuracy"].spread / 2.0,
        "at n=4 the sampling interval dwarfs a two-run spread: {ci:?}"
    );
}

/// Every signal metric must name a figure a BUILT report actually carries
/// a spread for, or `build_stability_report` leaves `signal_figure` empty
/// and the report stops saying which spread governs the figure the
/// benchmark asked to be judged on.
///
/// Asserted against the built report, not a list. This test used to
/// compare `signal_figure` against a local literal array that restated
/// `add_headline`'s keys, so renaming `ndcg_at_5` in `add_headline` left
/// the test green while every `NdcgAt5` benchmark silently lost its signal
/// figure.
#[test]
fn every_signal_metric_resolves_to_a_headline_figure() {
    let stability = build_stability_report(
        &retrieving_repetition(),
        &[retrieving_repetition()],
        0.0,
        RepeatScope::Read,
    );
    for metric in [SignalMetric::ContextRecall, SignalMetric::NdcgAt5] {
        let figure = signal_figure(metric);
        assert!(
            stability.headline.contains_key(figure),
            "{} resolves to {figure:?}, which the report's headline does not \
                 carry; its keys are {:?}",
            metric.id(),
            stability.headline.keys().collect::<Vec<_>>(),
        );
    }
}
