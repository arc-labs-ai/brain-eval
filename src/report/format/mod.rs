//! Pluggable reporters: write a [`crate::report::shape::BenchmarkReport`]
//! to disk in one of several formats. Currently JSON, text, and a
//! self-contained HTML page.
//!
//! The private `honesty` module holds the judgement every reporter has to
//! state — the scoring
//! regime, the run-level gates, the drain caveat and the competitor
//! comparison — as facts rather than as prose, so two reporters cannot reach
//! two verdicts about one run.

use std::path::Path;

use crate::report::shape::BenchmarkReport;

pub mod degraded;
mod honesty;
pub mod html;
pub mod json;
pub mod run_json;
pub mod text;

fn format_judge_temperature(temperature: Option<f64>) -> String {
    match temperature {
        Some(value) => value.to_string(),
        None => "not set".to_owned(),
    }
}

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

#[cfg(test)]
mod judge_temperature_tests {
    use super::format_judge_temperature;

    #[test]
    fn formats_recorded_and_absent_judge_temperature() {
        assert_eq!(format_judge_temperature(Some(0.0)), "0");
        assert_eq!(format_judge_temperature(Some(0.25)), "0.25");
        assert_eq!(format_judge_temperature(None), "not set");
    }
}
