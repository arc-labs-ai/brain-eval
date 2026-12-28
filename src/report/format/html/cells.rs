//! Small cell and card renderers shared by every page section.

use std::fmt::Write as _;

use crate::bench::core::outcome::{AnswerKind, Verdict};
use crate::report::format::esc;

/// CSS class + label for a verdict (drives the row/chip colour).
pub fn verdict_class(v: Verdict) -> (&'static str, &'static str) {
    match v {
        Verdict::Correct => ("v-correct", "correct"),
        Verdict::Partial => ("v-partial", "partial"),
        Verdict::Incorrect => ("v-incorrect", "incorrect"),
        // Its own chip, not "incorrect". A retrieval-only run grades nothing,
        // and a report that renders that as a wall of failures is worse than
        // one that says plainly that no answer was judged.
        Verdict::NotJudged => ("v-notjudged", "not judged"),
    }
}

pub fn answer_kind_label(k: AnswerKind) -> &'static str {
    match k {
        AnswerKind::Single => "single",
        AnswerKind::Many => "many",
        AnswerKind::Passages => "passages",
        AnswerKind::None => "none",
        AnswerKind::Error => "error",
    }
}

/// A percentage bar cell (0.0..=1.0) — a slim inline meter behind the number.
pub fn pct_bar(value: f64) -> String {
    let pct = (value.clamp(0.0, 1.0) * 100.0).round() as u32;
    format!(
        "<div class=\"bar\"><div class=\"bar-fill\" style=\"width:{pct}%\"></div>\
         <span class=\"bar-label\">{value:.4}</span></div>"
    )
}

pub fn pct_bar_opt(value: Option<f64>) -> String {
    value.map_or_else(|| "not covered".to_owned(), pct_bar)
}

pub fn latency(value: Option<u64>) -> String {
    value.map_or_else(|| "unavailable".to_owned(), |value| format!("{value} ms"))
}

pub fn rate(value: Option<f64>) -> String {
    value.map_or_else(|| "unavailable".to_owned(), |value| format!("{value:.4}"))
}

pub fn meta_item(h: &mut String, label: &str, value_html: &str) {
    let _ = write!(
        h,
        "<div class=\"meta-item\"><span class=\"ml\">{}</span><span class=\"mv\">{}</span></div>",
        esc(label),
        value_html
    );
}

/// `badge_html` is this renderer's own static markup, never run data: a
/// refusal that belongs on the figure itself rather than only in the block
/// that explains it.
pub fn stat_card(
    h: &mut String,
    label: &str,
    value: &str,
    sub: &str,
    tone: &str,
    badge_html: &str,
) {
    let _ = write!(
        h,
        "<div class=\"card {tone}\"><div class=\"card-label\">{}</div>\
         <div class=\"card-value\">{}</div><div class=\"card-sub\">{}</div>{badge_html}</div>",
        esc(label),
        esc(value),
        esc(sub)
    );
}
