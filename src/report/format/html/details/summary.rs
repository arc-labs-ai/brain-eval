//! The metrics and competitors sections, and the complete raw JSON.

use std::io::{self, Write};

use super::markup::{field, optional, text, HtmlEscapingWriter};
use super::timing::{ingest_latency, read_latency, SKIPPED_WRITES};
use crate::bench::core::outcome::AnswerKind;
use crate::report::run_report::{RunMode, RunReport};

fn percentile_coverage(total: usize, placeholders: usize) -> String {
    match (total, placeholders) {
        (0, _) => "no samples".to_owned(),
        (_, 0) => format!("all {total} samples were measured"),
        _ => format!("{placeholders} of {total} samples are placeholders"),
    }
}

fn write_percentile_coverage(report: &RunReport) -> String {
    let conversations = &report.write.conversations;
    let mode = report.run.mode;
    let has_percentiles = report.metrics.latency.write_ack_p50_ms.is_some()
        || report.metrics.latency.write_ack_p95_ms.is_some();
    let placeholders = conversations
        .iter()
        .filter(|row| {
            !ingest_latency(
                mode,
                row.write_latency_ms,
                row.ingest_failed,
                row.attempted,
                row.stored,
            )
            .is_measured()
        })
        .count();

    if mode == RunMode::ReadOnly && has_percentiles && conversations.is_empty() {
        return "all samples are skipped-write placeholders (sample count unavailable)".to_owned();
    }

    // Full write coverage is unavailable when a recorded failure may account for
    // a write sample without a conversation ledger row.
    let ledger_may_be_incomplete = has_percentiles
        && (conversations.is_empty()
            || report.read.per_question.iter().any(|row| {
                let result = &row.result;
                result.answer_kind == AnswerKind::Error
                    && result.retrieval_failed
                    && result.write_latency_ms == 0
                    && result.write_attempted == 0
                    && result.write_stored == 0
            }));
    if ledger_may_be_incomplete {
        format!("{placeholders} of {} recorded conversation samples are placeholders (full percentile coverage unavailable)", conversations.len())
    } else {
        percentile_coverage(conversations.len(), placeholders)
    }
}

pub fn write_summary_evidence<W: Write>(report: &RunReport, out: &mut W) -> io::Result<()> {
    out.write_all(b"<section class=\"audit-section\" id=\"audit-metrics\"><h3>Metrics</h3><dl class=\"audit-fields\">")?;
    field(out, "Accuracy", optional(report.metrics.accuracy.as_ref()))?;
    field(out, "Questions", report.metrics.total_questions.to_string())?;
    field(
        out,
        "Graded questions",
        report.metrics.graded_questions.to_string(),
    )?;
    field(
        out,
        "Correct / partial / incorrect",
        format!(
            "{} / {} / {}",
            report.metrics.correct, report.metrics.partial, report.metrics.incorrect
        ),
    )?;
    field(
        out,
        "Retrieval errors",
        report.metrics.retrieval_errors.to_string(),
    )?;
    field(
        out,
        "Ingestion errors",
        report.metrics.ingestion_errors.to_string(),
    )?;
    let latency = &report.metrics.latency;
    for (label, p50, p95) in [
        (
            "Write ack latency p50 / p95 (ms)",
            latency.write_ack_p50_ms,
            latency.write_ack_p95_ms,
        ),
        (
            "Write settle latency p50 / p95 (ms)",
            latency.write_settle_p50_ms,
            latency.write_settle_p95_ms,
        ),
    ] {
        field(
            out,
            label,
            if report.run.mode == RunMode::ReadOnly {
                SKIPPED_WRITES.to_owned()
            } else {
                format!("{} / {}", optional(p50), optional(p95))
            },
        )?;
    }
    field(
        out,
        "Read latency p50 / p95 (ms)",
        format!(
            "{} / {}",
            optional(report.metrics.latency.read_p50_ms),
            optional(report.metrics.latency.read_p95_ms)
        ),
    )?;
    field(out, "Average server write / read tokens", "Unmeasured")?;
    let questions = &report.read.per_question;
    let read_placeholders = questions
        .iter()
        .filter(|row| !read_latency(&row.result).is_measured())
        .count();
    field(
        out,
        "Latency percentile coverage",
        format!(
            "Write: {}. Read: {}.",
            write_percentile_coverage(report),
            percentile_coverage(questions.len(), read_placeholders)
        ),
    )?;
    if let Some(retrieval) = &report.metrics.retrieval {
        field(out, "Retrieval MRR", format!("{:.4}", retrieval.mrr))?;
        field(out, "Retrieval queries", retrieval.query_count.to_string())?;
    } else {
        field(
            out,
            "Retrieval metrics",
            "Unavailable (no scoreable retrieval population)",
        )?;
    }
    if let Some(context) = &report.metrics.context_recall {
        field(
            out,
            "Answer-supporting context recall",
            format!(
                "{:.4} ({}/{} judged; {} questions in population)",
                context.supported_rate, context.n_supported, context.n_judged, context.n_questions
            ),
        )?;
    } else {
        field(
            out,
            "Answer-supporting context recall",
            "Unavailable (not measured)",
        )?;
    }
    out.write_all(b"</dl></section><section class=\"audit-section\" id=\"audit-competitors\"><h3>Competitors</h3>")?;
    if report.competitors.is_empty() {
        out.write_all(b"<p>No competitor rows are recorded for this benchmark.</p>")?;
    } else {
        out.write_all(b"<table><thead><tr><th>System</th><th>Accuracy</th><th>Source</th><th>Note</th></tr></thead><tbody>")?;
        for competitor in &report.competitors {
            out.write_all(b"<tr><td>")?;
            text(out, &competitor.system)?;
            write!(out, "</td><td>{:.4}</td><td>", competitor.accuracy)?;
            text(out, &competitor.source)?;
            out.write_all(b"</td><td>")?;
            text(out, &competitor.note)?;
            out.write_all(b"</td></tr>")?;
        }
        out.write_all(b"</tbody></table>")?;
    }
    out.write_all(b"</section>")
}

pub fn write_raw_json<W: Write>(report: &RunReport, out: &mut W) -> io::Result<()> {
    out.write_all(b"<details class=\"audit-raw\"><summary>Complete raw RunReport JSON</summary><pre><code id=\"audit-raw-json\">")?;
    {
        let mut escaped = HtmlEscapingWriter::new(&mut *out);
        serde_json::to_writer_pretty(&mut escaped, report)?;
    }
    out.write_all(b"</code></pre></details>")
}
