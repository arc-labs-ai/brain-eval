//! Formatting for the optional figures: a value the run did not measure
//! prints as its own absence rather than as a zero.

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
