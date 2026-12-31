//! The questions-and-retrieval section: one record per question with its retrieved memories.

use std::io::{self, Write};

use super::graph::write_graph;
use super::markup::{field, field_with, observed, optional, text, write_list};
use super::timing::{ingest_latency, read_latency};
use crate::bench::synthesize::evidence::{claim_line, set_block, write_paths};
use crate::report::run_report::{QuestionRecord, RunMode, RunReport};

pub fn write_reads<W: Write>(report: &RunReport, out: &mut W) -> io::Result<()> {
    write!(
        out,
        "<section class=\"audit-section\" id=\"audit-read\"><h3>Questions and retrieval</h3>\
         <p>{} question record(s); {} failure(s) attributed to retrieval misses, {} to answer \
         drops, {} to abstentions, and {} remain unattributed.</p>",
        report.read.per_question.len(),
        report.read.failure_attribution.fail_retrieval,
        report.read.failure_attribution.fail_answer_drop,
        report.read.failure_attribution.fail_abstention,
        report.read.failure_attribution.fail_unattributed,
    )?;
    if report.read.per_question.is_empty() {
        out.write_all(
            b"<p>Question-level read evidence unavailable (no records in the report).</p>",
        )?;
    } else {
        out.write_all(b"<nav aria-label=\"Question records\"><ul>")?;
        for (index, record) in report.read.per_question.iter().enumerate() {
            write!(
                out,
                "<li><a href=\"#audit-question-{index}\">Question {} · ",
                index + 1
            )?;
            text(out, &record.result.question_id)?;
            write!(out, " · {:?}</a></li>", record.result.verdict)?;
        }
        out.write_all(b"</ul></nav>")?;
        for (index, record) in report.read.per_question.iter().enumerate() {
            write_question(index, record, report.run.mode, out)?;
        }
    }
    out.write_all(b"</section>")
}

fn write_question<W: Write>(
    index: usize,
    record: &QuestionRecord,
    mode: RunMode,
    out: &mut W,
) -> io::Result<()> {
    let result = &record.result;
    write!(
        out,
        "<details class=\"audit-entry\" id=\"audit-question-{index}\"><summary>Question {} · ",
        index + 1
    )?;
    text(out, &result.question_id)?;
    write!(
        out,
        " · {:?} · {:?} ({:.3})</summary><dl class=\"audit-fields\">",
        result.question_type, result.verdict, result.score
    )?;
    field(out, "Question", &result.question)?;
    field(out, "Ground truth", &result.ground_truth)?;
    field(out, "System answer", &result.system_answer)?;
    field(
        out,
        "Dataset category",
        result
            .dataset_category
            .as_deref()
            .unwrap_or("Unavailable (not recorded)"),
    )?;
    field(out, "Answer kind", format!("{:?}", result.answer_kind))?;
    field(out, "Judge reasoning", &result.judge_reasoning)?;
    field(
        out,
        "Context supported",
        optional(result.context_supported.as_ref()),
    )?;
    field(
        out,
        "Context support reasoning",
        &result.context_support_reasoning,
    )?;
    let write_latency = ingest_latency(
        mode,
        result.write_latency_ms,
        result.ingestion_failed,
        result.write_attempted,
        result.write_stored,
    );
    let read_latency = read_latency(result);
    field(
        out,
        "Write / read latency (ms)",
        format!("{write_latency} / {read_latency}"),
    )?;
    field(out, "Server write / read tokens", "Unmeasured")?;
    field(out, "Synthesis tokens", observed(result.synth_tokens))?;
    field(
        out,
        "Failure attribution",
        record
            .fail_stage
            .map_or_else(|| "None recorded".to_owned(), |stage| format!("{stage:?}")),
    )?;
    field(
        out,
        "Ingest / retrieval failed",
        format!("{} / {}", result.ingestion_failed, result.retrieval_failed),
    )?;
    if !record.sets.is_empty() {
        out.write_all(b"<dt>Sets</dt><dd><pre>")?;
        text(out, &set_block(&record.sets, ""))?;
        out.write_all(b"</pre></dd>")?;
    }
    if !record.paths.is_empty() {
        let mut paths = String::new();
        write_paths(&mut paths, &record.paths, &[]);
        let body = paths
            .split_once('\n')
            .map_or(paths.as_str(), |(_, body)| body);
        out.write_all(b"<dt>Paths</dt><dd><pre>")?;
        text(out, body)?;
        out.write_all(b"</pre></dd>")?;
    }
    out.write_all(b"</dl><h4>Retrieved memories</h4>")?;
    if result.retrieval_failed {
        out.write_all(b"<p>Retrieval evidence unavailable (recall failed or was skipped).</p>")?;
    } else if !read_latency.is_measured() {
        out.write_all(b"<p>Retrieval evidence unavailable (no completed read).</p>")?;
    } else if record.retrieved.is_empty() && result.memories_retrieved > 0 {
        write!(
            out,
            "<p>Ranked retrieval details unavailable (recorded hit count: {}).</p>",
            result.memories_retrieved
        )?;
    } else if record.retrieved.is_empty() {
        out.write_all(b"<p>No memories returned (recorded count: 0).</p>")?;
    } else {
        for (memory_index, memory) in record.retrieved.iter().enumerate() {
            write!(
                out,
                "<details class=\"audit-entry\"><summary>Rank {} · memory ",
                memory_index + 1
            )?;
            text(out, &memory.memory_id)?;
            write!(
                out,
                " · fused {:.4} · similarity {:.4}</summary><dl class=\"audit-fields\">",
                memory.fused_score, memory.similarity_score
            )?;
            field(out, "Memory id", &memory.memory_id)?;
            field(out, "Memory text", &memory.text)?;
            field(out, "Similarity score", memory.similarity_score.to_string())?;
            field(out, "Fused score", memory.fused_score.to_string())?;
            field(out, "Rerank score", optional(memory.rerank_score.as_ref()))?;
            field(out, "Confidence", memory.confidence.to_string())?;
            field_with(out, "Contributing retrievers", |escaped| {
                write_list(
                    escaped,
                    &memory.contributing_retrievers,
                    "None recorded",
                    |out, value| out.write_all(value.as_bytes()),
                )
            })?;
            if !memory.claims.is_empty() {
                let lines: Vec<String> = memory.claims.iter().map(claim_line).collect();
                out.write_all(b"<dt>Claims</dt><dd><pre>")?;
                text(out, &lines.join("\n"))?;
                out.write_all(b"</pre></dd>")?;
            }
            if let Some(graph) = &memory.graph {
                write_graph(out, "Captured graph", graph)?;
            } else {
                out.write_all(
                    b"<p>Graph evidence unavailable (not captured or not returned).</p>",
                )?;
            }
            out.write_all(b"</dl></details>")?;
        }
    }
    if let Some(trace) = &record.plan_trace {
        write!(
            out,
            "<details><summary>Captured query trace · {:.3} ms</summary><pre>",
            trace.total_latency_ms
        )?;
        text(out, &trace.trace_text)?;
        out.write_all(b"</pre></details>")?;
    } else {
        out.write_all(b"<p>Query trace unavailable (not captured or not returned).</p>")?;
    }
    out.write_all(b"</details>")
}
