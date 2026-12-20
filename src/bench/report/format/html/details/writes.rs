//! The writes-and-lifecycles section: encode totals, drain, extraction health and stage latency.

use std::io::{self, Write};

use super::conversation::write_conversation;
use super::markup::{field, observed, text, write_list, HtmlEscapingWriter};
use super::timing::SKIPPED_WRITES;
use crate::bench::report::run_report::{RunMode, RunReport};

pub fn write_writes<W: Write>(report: &RunReport, out: &mut W) -> io::Result<()> {
    let write_report = &report.write;
    write!(
        out,
        "<section class=\"audit-section\" id=\"audit-write\"><h3>Writes and lifecycles</h3>\
         <p>Encode totals: {} attempted, {} stored, {} deduplicated.</p>",
        write_report.summary.total_attempted,
        write_report.summary.total_stored,
        write_report.summary.total_deduplicated
    )?;
    match &write_report.drain {
        Some(drain) => write_drain(drain, out)?,
        None => out.write_all(b"<p>Drain observation unavailable (not recorded).</p>")?,
    }
    match &write_report.extraction {
        Some(extraction) => {
            out.write_all(b"<div><h4>Extraction health (captured scrape)</h4><p>")?;
            text(out, &extraction.health_tag())?;
            out.write_all(b"</p>")?;
            if let Some(caveat) = extraction.caveat() {
                out.write_all(b"<p>Observed caveat: ")?;
                text(out, &caveat)?;
                out.write_all(b"</p>")?;
            }
            let mut reasons = extraction.apply_drop_reasons().peekable();
            if reasons.peek().is_some() {
                out.write_all(b"<p>apply-pass drop reasons: ")?;
                write_list(
                    &mut HtmlEscapingWriter::new(&mut *out),
                    reasons,
                    "",
                    |out, (reason, count)| match count {
                        Some(count) => write!(out, "{reason} {count}"),
                        None => write!(out, "{reason} unobserved"),
                    },
                )?;
                out.write_all(b" (a subset of the dropped total; enqueue and schema-filter drops carry no reason label)</p>")?;
            }
            out.write_all(b"</div>")?;
        }
        None => {
            out.write_all(b"<p>Extraction health unavailable (no observation recorded).</p>")?
        }
    }
    if write_report.stage_latency.is_empty() {
        out.write_all(
            b"<p>Encode-stage latency evidence unavailable (no stage summaries recorded).</p>",
        )?;
    } else {
        out.write_all(b"<h4>Encode-stage latency</h4><table><thead><tr><th>Stage</th><th>Samples</th><th>p50 (us)</th><th>p95 (us)</th><th>Failures</th><th>Timeouts</th></tr></thead><tbody>")?;
        for stage in &write_report.stage_latency {
            out.write_all(b"<tr><td>")?;
            text(out, &stage.stage)?;
            let percentile = |value: u64| {
                if stage.timeout_count == 0 {
                    value.to_string()
                } else if stage.timeout_count == stage.samples {
                    "Unavailable (all samples timed out)".to_owned()
                } else {
                    format!("{value} (includes timeout placeholders)")
                }
            };
            write!(
                out,
                "</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
                stage.samples,
                percentile(stage.p50_us),
                percentile(stage.p95_us),
                stage.failure_count,
                stage.timeout_count
            )?;
        }
        out.write_all(b"</tbody></table>")?;
    }
    if write_report.conversations.is_empty() {
        if report.run.mode == RunMode::ReadOnly {
            write!(out, "<p>Conversation write records: {SKIPPED_WRITES}.</p>")?;
        } else {
            out.write_all(b"<p>Conversation write records unavailable (none recorded).</p>")?;
        }
    } else {
        out.write_all(b"<nav aria-label=\"Conversation records\"><ul>")?;
        for (index, conversation) in write_report.conversations.iter().enumerate() {
            write!(
                out,
                "<li><a href=\"#audit-conversation-{index}\">Conversation {} · ",
                index + 1
            )?;
            text(out, &conversation.conversation_id)?;
            out.write_all(b"</a></li>")?;
        }
        out.write_all(b"</ul></nav>")?;
        for (index, conversation) in write_report.conversations.iter().enumerate() {
            write_conversation(index, conversation, report.run.mode, out)?;
        }
    }
    out.write_all(b"</section>")
}

fn write_drain<W: Write>(
    drain: &crate::bench::report::run_report::DrainBarrierStats,
    out: &mut W,
) -> io::Result<()> {
    out.write_all(b"<div><h4>Drain observation</h4><dl class=\"audit-fields\">")?;
    field(out, "Pipeline settled", drain.flushed.to_string())?;
    field(
        out,
        "Drain verdict",
        drain
            .verdict
            .map_or("Not recorded in this artifact", |verdict| verdict.as_str()),
    )?;
    field(
        out,
        "Extractor items written",
        observed(drain.extractor_items_written),
    )?;
    field(
        out,
        "Statement rows embedded",
        observed(drain.statement_rows_embedded),
    )?;
    out.write_all(b"</dl></div>")
}
