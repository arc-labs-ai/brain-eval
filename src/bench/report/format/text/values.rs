//! Formatting for the optional figures: a value the run did not measure
//! prints as its own absence rather than as a zero.

use crate::bench::score::stats::MetricStability;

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
