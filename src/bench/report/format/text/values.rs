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
