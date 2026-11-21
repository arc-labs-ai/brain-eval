//! Formatting for the optional figures: a value the run did not measure
//! prints as its own absence rather than as a zero.

use crate::bench::config::RepeatScope;
use crate::bench::report::stability::stability_verdict_label;
use crate::bench::score::stats::{MetricStability, StabilityVerdict};

/// The repetitions that produced no value for one figure, for a line that
/// prints that figure's spread.
///
/// A figure observed in two of five repetitions carries a two-sample spread,
/// and the basis printed beside it is classified from those two — not from the
/// run's repetition count, which the scope note states. Empty when every
/// repetition produced the figure.
pub(super) fn missing_repetitions(metric: &MetricStability) -> String {
    if metric.missing == 0 {
        return String::new();
    }
    format!(
        " ({} of {} repetitions produced no value)",
        metric.missing,
        metric.samples() + metric.missing
    )
}

/// The gate's verdict on one figure, and the source of variance that verdict
/// bounds.
///
/// Every line that carries a spread carries this too. A spread alone does not
/// say whether the gate passed — a single observation is refused whatever its
/// spread, because nothing was repeated — and the run-level refusal beside the
/// competitor rows sends a reader to this block without naming the figure.
pub(super) fn stability_verdict(scope: RepeatScope, metric: &MetricStability) -> String {
    format!(
        "verdict {}",
        stability_verdict_label(scope, metric.verdict == StabilityVerdict::Stable)
    )
}

/// One headline figure's line: the repetitions behind it, its spread, its
/// median, the basis that spread rests on, and the gate's verdict on it.
///
/// `width` is the label column the whole block shares, so one wide figure
/// name moves every line's colon rather than only its own.
pub(super) fn spread_line(
    name: &str,
    scope: RepeatScope,
    metric: &MetricStability,
    width: usize,
) -> String {
    format!(
        "  {name:<width$}: repetitions {:?}  spread {:.4}  median {:.4}  {}{}  {}",
        metric.repetitions,
        metric.spread,
        metric.median,
        spread_basis(metric),
        missing_repetitions(metric),
        stability_verdict(scope, metric)
    )
}

/// The basis of a figure's spread, carrying the band's own interval wherever
/// the repetition count supports one.
///
/// A band figure supports a claim a range figure does not: the metric is
/// expected to wander within `mean ± z·stddev` across repetitions, where a
/// range reports only the two extremes that happened to be drawn. The basis
/// name alone states neither, so the repetitions that bought the stronger
/// statistic would buy a reader nothing.
///
/// `mean` and `stddev` reach the page only through a band. Below
/// `MIN_BAND_REPETITIONS` the Bessel-corrected stddev has at most three degrees
/// of freedom, so printing it beside a two-run range publishes a figure whose
/// own sampling error is wider than the quantity it appears to bound.
pub(super) fn spread_basis(metric: &MetricStability) -> String {
    metric.band.map_or_else(
        || format!("basis {}", metric.basis.id()),
        |band| {
            format!(
                "basis band {:.4} ±{:.4} (mean ± {}σ)",
                band.mean,
                band.z * band.stddev,
                band.z
            )
        },
    )
}

pub(super) fn latency(value: Option<u64>) -> String {
    value.map_or_else(|| "unavailable".to_owned(), |value| format!("{value} ms"))
}

pub(super) fn rate(value: Option<f64>) -> String {
    value.map_or_else(|| "unavailable".to_owned(), |value| format!("{value:.4}"))
}

pub(super) fn accuracy(value: Option<f64>) -> String {
    value.map_or_else(|| "unavailable".to_owned(), |value| format!("{value:.4}"))
}

pub(super) fn format_ndcg(value: Option<f64>) -> String {
    value.map_or_else(|| "n/a".to_owned(), |score| format!("{score:.3}"))
}
