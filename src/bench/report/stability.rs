//! Assemble stability figures for repeated benchmark reports.
//!
//! This report-layer assembly collects every figure the report publishes with
//! a spread; the arithmetic remains in [`crate::bench::score::stats`].
//!
//! WHAT THIS COVERS. The gate covers the accuracy and retrieval families:
//! headline accuracy, committed-answer precision, the per-dimension accuracy
//! breakdown, every per-capability figure, and every retrieval cut (including
//! whichever one the benchmark declares as its signal metric).
//!
//! THE INVARIANT. Every figure the report publishes ends up in exactly one of
//! two places: a [`MetricStability`] entry carrying its spread, or
//! [`StabilityReport::unbounded`] carrying the reason it has none — see
//! [`UNGATED_FIGURES`] for the ones named there unconditionally. A figure in
//! neither would be a bare point estimate sitting beside figures that carry a
//! spread, with nothing to tell a reader which is which, and that is the exact
//! failure this file exists to prevent.

use std::collections::BTreeMap;

use crate::bench::capability::Capability;
use crate::bench::config::RepeatScope;
use crate::bench::report::shape::BenchmarkReport;
use crate::bench::score::metrics::{CapabilityCoverage, CapabilityMetrics, SignalMetric};
use crate::bench::score::stats::{
    bootstrap_ci, metric_stability, MetricStability, StabilityReport, MIN_BAND_REPETITIONS,
};

type HeadlineExtractor = fn(&BenchmarkReport) -> Option<f64>;
type CapabilityExtractor = fn(&CapabilityMetrics) -> Option<f64>;
type HeadlineExtractorTable = [(&'static str, HeadlineExtractor); 9];
type CapabilityExtractorTable = [(&'static str, CapabilityExtractor); 6];

/// Published figures this gate does not bound, each with its own reason.
///
/// Two different reasons live here, and the distinction matters to a reader
/// deciding what to trust:
///
/// CANNOT BE REPEATED UNDER READ SCOPE. Only the first repetition ingests —
/// the rest reconnect to the corpus it left behind. Write latency, token
/// totals and encode-side write quality therefore exist in ONE repetition and
/// are absent from the others, so a spread over them would be a spread of one
/// observation dressed up as several. Read latency is repeated but measures
/// the host the eval ran on rather than the system under test, so agreement
/// between repetitions says nothing about Brain. Bounding any of these needs
/// [`RepeatScope::Full`], where every repetition ingests.
///
/// REPEATABLE BUT NOT YET GATED. The dataset-native category breakdown and the
/// control-arm sub-reports are ordinary accuracy figures that a repetition
/// could bound. They are named here so they do not render as naked point
/// estimates beside figures that carry a spread; closing them means extending
/// this module, not changing the protocol.
pub const UNGATED_FIGURES: &[(&str, &str)] = &[
    (
        "arms",
        "repeatable, not yet gated: each control arm carries its own accuracy sub-report",
    ),
    (
        "latency.read",
        "repeated, but bounds the eval host's timing rather than the system under test",
    ),
    (
        "latency.write",
        "only the ingesting repetition writes under read scope",
    ),
    (
        "per_category",
        "repeatable, not yet gated: dataset-native category accuracy",
    ),
    (
        "tokens",
        "accumulated per repetition; not a property of the corpus being measured",
    ),
    (
        "write_quality",
        "only the ingesting repetition writes under read scope",
    ),
];

/// State exactly which source of variance a stability figure bounds.
pub const fn stability_verdict_label(scope: RepeatScope, stable: bool) -> &'static str {
    match (scope, stable) {
        (RepeatScope::Read, true) => "read-stable only — bounds read variance over a single ingest; does NOT bound run-to-run ingest variance; do not quote as reproducible",
        (RepeatScope::Read, false) => "UNSTABLE or UNREPEATED — read repetitions bound only read variance over a single ingest; run-to-run ingest variance NOT covered; do not quote",
        (RepeatScope::Full, true) => "stable — full ingest + read repetitions",
        (RepeatScope::Full, false) => "UNSTABLE or UNREPEATED — full ingest + read repetitions; do not quote",
    }
}

/// State the scope covered by every stability figure in the text report, and
/// the estimator that `repetitions` observations can actually support.
///
/// The second half is the part that stops a misquote. At three repetitions the
/// figures below carry an observed range, and a range is not an interval; the
/// note says so in the same breath as the numbers rather than leaving a reader
/// to infer it from the repetition count.
///
/// `repetitions` is the observed count from [`StabilityReport::repetitions`].
/// Finalized metadata and comparability carry the same count.
pub fn stability_scope_note(scope: RepeatScope, repetitions: usize) -> String {
    let scope_clause = match scope {
        RepeatScope::Read => "read-scope figures bound read variance over a single ingest; they do NOT bound run-to-run ingest variance; do not quote as reproducible".to_owned(),
        RepeatScope::Full => format!("each figure is an ingest band across {repetitions} full ingests"),
    };
    // A single observation cannot establish variation between runs.
    let estimator_clause = if repetitions < 2 {
        "one observation cannot establish repeatability; read each figure's own basis for the arithmetic behind it"
            .to_owned()
    } else if repetitions < MIN_BAND_REPETITIONS {
        format!(
            "{repetitions} repetitions give an observed min..max RANGE, not a confidence interval \
             (an interval needs {MIN_BAND_REPETITIONS})"
        )
    } else {
        format!("{repetitions} repetitions support a mean ± 2σ run-to-run band per figure")
    };
    format!(
        "{scope_clause}. Arithmetic: {estimator_clause}. Not bounded here: {}",
        UNGATED_FIGURES
            .iter()
            .map(|(family, _)| *family)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// The headline figure that carries a benchmark's declared signal metric.
///
/// `SubstringRecall` resolves to `recall_at_1` because that is the cut the
/// benchmarks declaring it read as their headline (see
/// `crate::bench::score::retrieval::RetrievalStats::recall_at_1`); the other
/// two name their figure directly.
const fn signal_figure(metric: SignalMetric) -> &'static str {
    match metric {
        SignalMetric::ContextRecall => "context_recall",
        SignalMetric::SubstringRecall => "recall_at_1",
        SignalMetric::NdcgAt5 => "ndcg_at_5",
    }
}

#[derive(Clone, Copy)]
struct NonemptyReports<'a> {
    first: &'a BenchmarkReport,
    rest: &'a [BenchmarkReport],
}

impl<'a> NonemptyReports<'a> {
    fn first(self) -> &'a BenchmarkReport {
        self.first
    }

    fn len(self) -> usize {
        1 + self.rest.len()
    }

    fn iter(self) -> impl Iterator<Item = &'a BenchmarkReport> {
        std::iter::once(self.first).chain(self.rest.iter())
    }
}

/// Assemble headline, per-dimension and per-capability stability figures from
/// repeated reports.
///
/// `first` is the run whose metrics are published, so the question-sampling
/// interval is computed from its per-question scores. Repetition figures span
/// it and every report in `rest`. A first report is required even when the tail
/// is empty.
///
/// A first report with an empty tail is a valid one-observation summary.
/// Statistical construction does not establish measurement eligibility:
///
/// ```
/// use brain_eval::bench::config::RepeatScope;
/// use brain_eval::bench::report::{build_stability_report, BenchmarkMeta, BenchmarkReport};
/// use brain_eval::bench::score::metrics::compute_full_metrics;
/// let first = BenchmarkReport::build(
///     BenchmarkMeta::new("example", "Example", "", "heuristic", 0)
///         .with_repeat_scope(RepeatScope::Full).expect("raw fixture assembly"),
///     compute_full_metrics(&[], &[]),
///     Vec::new(), Vec::new(), Vec::new(),
/// ).expect("raw fixture assembly");
/// let summary = build_stability_report(&first, &[], 0.0, RepeatScope::Full);
/// assert_eq!(summary.repetitions, 1);
/// assert!(!first.is_cross_comparable());
/// ```
///
/// An empty slice cannot supply the required first report:
///
/// ```compile_fail,E0308
/// use brain_eval::bench::config::RepeatScope;
/// use brain_eval::bench::report::{build_stability_report, BenchmarkReport};
/// let empty: &[BenchmarkReport] = &[];
/// let _ = build_stability_report(empty, &[], 0.0, RepeatScope::Full);
/// ```
pub fn build_stability_report(
    first: &BenchmarkReport,
    rest: &[BenchmarkReport],
    tolerance: f64,
    scope: RepeatScope,
) -> StabilityReport {
    let reports = NonemptyReports { first, rest };
    let mut stability = StabilityReport {
        scope,
        repetitions: reports.len(),
        ..StabilityReport::default()
    };
    for (family, reason) in UNGATED_FIGURES {
        stability
            .unbounded
            .insert((*family).to_owned(), (*reason).to_owned());
    }

    add_headline(&mut stability, reports, tolerance);
    add_dimensions(&mut stability, reports, tolerance);
    add_capabilities(&mut stability, reports, tolerance);

    let declared = signal_figure(reports.first().meta.signal_metric);
    if stability.headline.contains_key(declared) {
        stability.signal_figure = Some(declared.to_owned());
    }
    stability.accuracy_sampling_ci = bootstrap_ci(&graded_scores(reports.first()));
    stability
}

/// Per-question graded scores of one run — the sample the headline accuracy is
/// the mean of, and therefore the one a sampling interval must resample.
/// Ungraded questions are excluded for the same reason
/// `crate::bench::score::metrics` excludes them from the accuracy denominator.
fn graded_scores(report: &BenchmarkReport) -> Vec<f64> {
    report
        .per_question
        .iter()
        .filter(|q| q.verdict.is_graded())
        .map(|q| q.score)
        .collect()
}

/// Record a figure under its spread, or under the reason it has none.
///
/// `observations` carries one slot per repetition so a figure only some
/// repetitions produced is counted honestly rather than silently shortened.
fn record(
    figures: &mut BTreeMap<String, MetricStability>,
    unbounded: &mut BTreeMap<String, String>,
    name: &str,
    observations: &[Option<f64>],
    tolerance: f64,
) {
    match metric_stability(observations, tolerance) {
        Some(metric) => {
            figures.insert(name.to_owned(), metric);
        }
        None => {
            unbounded.insert(
                name.to_owned(),
                "no repetition produced this figure".to_owned(),
            );
        }
    }
}

fn add_headline(stability: &mut StabilityReport, reports: NonemptyReports<'_>, tolerance: f64) {
    let headline: HeadlineExtractorTable = [
        ("accuracy", |r: &BenchmarkReport| r.metrics.accuracy),
        ("context_recall", |r: &BenchmarkReport| {
            r.metrics.context_recall.as_ref().map(|m| m.supported_rate)
        }),
        // The precision of answers the router COMMITTED to — described in
        // `AnswerShapeMetrics` as the hard invariant, and published as a bare
        // number. It belongs in the accuracy family, not beside the latency
        // figures a repetition cannot bound.
        ("committed_precision", |r: &BenchmarkReport| {
            r.metrics.answer_shape.committed_precision
        }),
        ("recall_at_1", |r: &BenchmarkReport| {
            r.metrics.retrieval.as_ref().map(|m| m.recall_at_1)
        }),
        ("recall_at_5", |r: &BenchmarkReport| {
            r.metrics.retrieval.as_ref().map(|m| m.recall_at_5)
        }),
        ("recall_at_10", |r: &BenchmarkReport| {
            r.metrics.retrieval.as_ref().map(|m| m.recall_at_10)
        }),
        ("ndcg_at_5", |r: &BenchmarkReport| {
            r.metrics.retrieval.as_ref().and_then(|m| m.ndcg_at_5)
        }),
        ("ndcg_at_10", |r: &BenchmarkReport| {
            r.metrics.retrieval.as_ref().and_then(|m| m.ndcg_at_10)
        }),
        ("mrr", |r: &BenchmarkReport| {
            r.metrics.retrieval.as_ref().map(|m| m.mrr)
        }),
    ];
    for (name, extract) in headline {
        let observations: Vec<Option<f64>> = reports.iter().map(extract).collect();
        record(
            &mut stability.headline,
            &mut stability.unbounded,
            name,
            &observations,
            tolerance,
        );
    }
}

/// Per-dimension accuracy across repetitions.
///
/// The dimension set is the UNION over repetitions, not the first report's
/// keys: a dimension whose every question went ungraded in one repetition
/// still exists, and keying off one report would hide that it moved.
fn add_dimensions(stability: &mut StabilityReport, reports: NonemptyReports<'_>, tolerance: f64) {
    let mut tags: Vec<&str> = reports
        .iter()
        .flat_map(|r| r.metrics.per_dimension.keys().map(String::as_str))
        .collect();
    tags.sort_unstable();
    tags.dedup();
    for tag in tags {
        let observations: Vec<Option<f64>> = reports
            .iter()
            .map(|r| r.metrics.per_dimension.get(tag).and_then(|d| d.accuracy))
            .collect();
        record(
            &mut stability.per_dimension,
            &mut stability.unbounded,
            tag,
            &observations,
            tolerance,
        );
    }
}

/// One capability's metrics within one repetition, or `None` when that
/// repetition did not report the axis at all.
fn capability_of(report: &BenchmarkReport, cap: Capability) -> Option<&CapabilityMetrics> {
    report
        .metrics
        .per_capability
        .iter()
        .find(|m| m.capability == cap)
}

fn add_capabilities(stability: &mut StabilityReport, reports: NonemptyReports<'_>, tolerance: f64) {
    let capability_metrics: CapabilityExtractorTable = [
        ("recall_at_1", |m: &CapabilityMetrics| {
            m.retrieval.as_ref().map(|r| r.recall_at_1)
        }),
        ("recall_at_5", |m: &CapabilityMetrics| {
            m.retrieval.as_ref().map(|r| r.recall_at_5)
        }),
        ("recall_at_10", |m: &CapabilityMetrics| {
            m.retrieval.as_ref().map(|r| r.recall_at_10)
        }),
        ("ndcg_at_5", |m: &CapabilityMetrics| {
            m.retrieval.as_ref().and_then(|r| r.ndcg_at_5)
        }),
        ("ndcg_at_10", |m: &CapabilityMetrics| {
            m.retrieval.as_ref().and_then(|r| r.ndcg_at_10)
        }),
        ("mrr", |m: &CapabilityMetrics| {
            m.retrieval.as_ref().map(|r| r.mrr)
        }),
    ];
    for capability in &reports.first().metrics.per_capability {
        let cap = capability.capability;
        // An axis no question exercised has no figure to repeat. Saying that
        // once beats inserting an empty map a reader has to interpret.
        if capability.coverage == CapabilityCoverage::NotCovered {
            stability.unbounded.insert(
                format!("per_capability.{}", cap.id()),
                "no question exercised this capability".to_owned(),
            );
            continue;
        }
        let mut figures = BTreeMap::new();
        let mut unbounded = BTreeMap::new();
        let accuracy: Vec<Option<f64>> = reports
            .iter()
            .map(|r| capability_of(r, cap).and_then(|m| m.accuracy))
            .collect();
        record(
            &mut figures,
            &mut unbounded,
            "accuracy",
            &accuracy,
            tolerance,
        );
        let context_recall: Vec<Option<f64>> = reports
            .iter()
            .map(|r| {
                capability_of(r, cap)
                    .and_then(|m| m.context_recall.as_ref().map(|c| c.supported_rate))
            })
            .collect();
        record(
            &mut figures,
            &mut unbounded,
            "context_recall",
            &context_recall,
            tolerance,
        );
        for (name, extract) in capability_metrics {
            let observations: Vec<Option<f64>> = reports
                .iter()
                .map(|r| capability_of(r, cap).and_then(extract))
                .collect();
            record(&mut figures, &mut unbounded, name, &observations, tolerance);
        }
        for (name, reason) in unbounded {
            stability
                .unbounded
                .insert(format!("per_capability.{}.{name}", cap.id()), reason);
        }
        stability
            .per_capability
            .insert(cap.id().to_owned(), figures);
    }
}

#[cfg(test)]
mod tests {
    use super::{build_stability_report, signal_figure, stability_scope_note, UNGATED_FIGURES};
    use crate::bench::config::RepeatScope;
    use crate::bench::core::instance::QuestionType;
    use crate::bench::core::outcome::{AnswerKind, QuestionResult, Verdict};
    use crate::bench::report::shape::{BenchmarkMeta, BenchmarkReport};
    use crate::bench::score::metrics::{compute_full_metrics, SignalMetric};
    use crate::bench::score::stats::{SpreadBasis, StabilityVerdict, MIN_BAND_REPETITIONS};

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
    /// retrieval cut — including NDCG, which it suppresses when recall@10 is
    /// zero. [`repetition`] leaves `ground_truth` empty, which the retrieval
    /// scorer reads as "no query was made", and a report with no retrieval
    /// figures cannot show that a signal metric naming one resolves.
    fn retrieving_repetition() -> BenchmarkReport {
        let results: Vec<QuestionResult> = (0..4)
            .map(|i| {
                let mut result =
                    question(&format!("q{i}"), QuestionType::SingleHop, Verdict::Correct);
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
        let stability =
            crate::bench::report::build_stability_report(&first, &[], 0.0, RepeatScope::Full);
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
        for metric in [
            SignalMetric::ContextRecall,
            SignalMetric::SubstringRecall,
            SignalMetric::NdcgAt5,
        ] {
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
}
