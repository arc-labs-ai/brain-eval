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
//! two places: a [`MetricStability`](crate::bench::score::stats::MetricStability) entry carrying its spread, or
//! [`StabilityReport::unbounded`] carrying the reason it has none — see
//! [`UNGATED_FIGURES`] for the ones named there unconditionally. A figure in
//! neither would be a bare point estimate sitting beside figures that carry a
//! spread, with nothing to tell a reader which is which, and that is the exact
//! failure this file exists to prevent.

use crate::bench::config::RepeatScope;
use crate::bench::report::shape::BenchmarkReport;
use crate::bench::score::metrics::{EvalMetrics, SignalMetric};
use crate::bench::score::stats::{bootstrap_ci, StabilityReport, MIN_BAND_REPETITIONS};

mod figures;

use figures::{add_capabilities, add_dimensions, add_headline};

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
    build_stability_from_metrics(
        first,
        rest.iter().map(|report| &report.metrics),
        tolerance,
        scope,
    )
}

pub fn build_stability_from_metrics<'a>(
    first: &'a BenchmarkReport,
    rest: impl ExactSizeIterator<Item = &'a EvalMetrics> + Clone,
    tolerance: f64,
    scope: RepeatScope,
) -> StabilityReport {
    let repetitions = 1 + rest.len();
    let metrics = std::iter::once(&first.metrics).chain(rest);
    let mut stability = StabilityReport {
        scope,
        repetitions,
        ..StabilityReport::default()
    };
    for (family, reason) in UNGATED_FIGURES {
        stability
            .unbounded
            .insert((*family).to_owned(), (*reason).to_owned());
    }

    add_headline(&mut stability, metrics.clone(), tolerance);
    add_dimensions(&mut stability, metrics.clone(), tolerance);
    add_capabilities(&mut stability, &first.metrics, metrics, tolerance);

    let declared = signal_figure(first.meta.signal_metric);
    if stability.headline.contains_key(declared) {
        stability.signal_figure = Some(declared.to_owned());
    }
    stability.accuracy_sampling_ci = bootstrap_ci(&graded_scores(first));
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

#[cfg(test)]
mod tests;
