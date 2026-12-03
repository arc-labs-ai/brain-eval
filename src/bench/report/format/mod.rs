//! Pluggable reporters: write a [`crate::bench::report::shape::BenchmarkReport`]
//! to disk in one of several formats. Currently JSON, text, and a
//! self-contained HTML page.
//!
//! The private `honesty` module holds the judgement every reporter has to
//! state — the scoring
//! regime, the run-level gates, the drain caveat and the competitor
//! comparison — as facts rather than as prose, so two reporters cannot reach
//! two verdicts about one run.

use std::path::Path;

use crate::bench::report::shape::BenchmarkReport;

mod honesty;
pub mod html;
pub mod json;
pub mod run_json;
pub mod text;

/// Trait every reporter implements. Stateless.
pub trait Reporter {
    /// Write `report` to `path`. Caller pre-creates the parent dir.
    ///
    /// # Errors
    ///
    /// Returns the underlying `io::Error` on filesystem / serialization
    /// failure.
    fn write(&self, report: &BenchmarkReport, path: &Path) -> std::io::Result<()>;
}

/// HTML-escape a string for safe interpolation into element text / attributes.
fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(c),
        }
    }
    out
}
