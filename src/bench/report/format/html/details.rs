//! Exhaustive, offline evidence embedded in the shareable HTML report.

use std::fmt;
use std::io::{self, Write};

use crate::bench::core::outcome::{AnswerKind, QuestionResult};
use crate::bench::report::format::format_judge_temperature;
use crate::bench::report::run_report::{
    ConversationWrite, MemoryGraph, MemoryLifecycle, MemoryLifecycleStage, QuestionRecord, RunMode,
    RunReport,
};

/// Stream the lossless run artifact as navigable, escaped JSON sections.
pub fn write<W: Write>(report: &RunReport, destination: &mut W) -> io::Result<()> {
    destination.write_all(
        b"<section class=\"panel audit-evidence\" id=\"run-evidence\">\
           <h2>Detailed run evidence</h2>\
           <p class=\"note\">This offline report embeds the complete structured run record, \
           including its schema version. \
           Expand a section and use your browser's search to inspect every question, retrieved \
           memory, write lifecycle, trace, and provenance value. The standalone \
           <code>.run.json</code> artifact contains the same records.</p>\
           <nav aria-label=\"Run evidence sections\"><ul>\
           <li><a href=\"#audit-run\">Method and provenance</a></li>\
           <li><a href=\"#audit-write\">Writes and lifecycles</a></li>\
           <li><a href=\"#audit-read\">Questions and retrieval</a></li>\
           <li><a href=\"#audit-metrics\">Metrics</a></li>\
           <li><a href=\"#audit-competitors\">Competitors</a></li>\
           <li><a href=\"#audit-raw-json\">Complete raw JSON</a></li>\
           </ul></nav>",
    )?;
    write_methodology(report, destination)?;
    write_writes(report, destination)?;
    write_reads(report, destination)?;
    write_summary_evidence(report, destination)?;
    write_raw_json(report, destination)?;
    destination.write_all(b"</section>")
}

fn write_methodology<W: Write>(report: &RunReport, out: &mut W) -> io::Result<()> {
    let run = &report.run;
    write!(
        out,
        "<section class=\"audit-section\" id=\"audit-run\"><h3>Method and provenance</h3>\
         <p>Run report schema version: {}</p><dl class=\"audit-fields\">",
        report.schema_version
    )?;
    field(
        out,
        "Benchmark",
        format_args!("{} ({})", run.benchmark_name, run.benchmark_id),
    )?;
    field(out, "Dataset source URL", &run.benchmark_url)?;
    field(out, "Instances selected", run.instance_count.to_string())?;
    field(
        out,
        "Full dataset instances",
        optional(run.full_instance_count),
    )?;
    field(out, "Run mode", format!("{:?}", run.mode))?;
    field(out, "Judge type", &run.judge_type)?;
    field(out, "Judge model", &run.judge_model)?;
    field(out, "Retrieval only", run.retrieval_only.to_string())?;
    field(out, "Judge prompt version", &run.judge_prompt_version)?;
    field(out, "Judge prompt SHA-256", &run.judge_prompt_sha256)?;
    field(
        out,
        "Judge temperature",
        format_judge_temperature(run.judge_temperature),
    )?;
    field(
        out,
        "Heuristic judge fallbacks",
        run.judge_heuristic_fallbacks.to_string(),
    )?;
    field(out, "Brain server version", &run.server_version)?;
    field(out, "brain-eval version", &run.brain_eval_version)?;
    field(out, "Build profile", &run.build_profile)?;
    field(out, "Concurrency", run.concurrency.to_string())?;
    field(
        out,
        "Top-k / max results",
        format!("{} / {}", run.top_k, run.max_results),
    )?;
    field(out, "Question cap", optional(run.max_questions))?;
    match &run.question_types {
        Some(values) => field_with(out, "Question types", |escaped| {
            write_list(escaped, values, "Empty recorded filter", |out, value| {
                out.write_all(value.as_bytes())
            })
        })?,
        None => field(out, "Question types", "All (no filter recorded)")?,
    }
    field(out, "Repetitions", run.repetitions.to_string())?;
    field(out, "Repeat scope", format!("{:?}", run.repeat_scope))?;
    field(out, "Ingest wait policy", format!("{:?}", run.ingest_wait))?;
    field(
        out,
        "Run started (Unix ns)",
        run.run_started_unix_nanos.to_string(),
    )?;
    field(
        out,
        "Run finished (Unix ns)",
        run.run_finished_unix_nanos.to_string(),
    )?;
    field(out, "Repository commit", &run.pipeline_code.git_commit)?;
    field(out, "Repository dirty", run.pipeline_code.dirty.to_string())?;
    field(
        out,
        "Input budget",
        format!("{} tokens", run.context_budget.input_tokens),
    )?;
    field(
        out,
        "Requests trimmed to budget",
        run.context_budget.requests_trimmed.to_string(),
    )?;
    field(
        out,
        "Candidates dropped to budget",
        run.context_budget.candidates_dropped.to_string(),
    )?;
    field(
        out,
        "Context trimming applied",
        run.context_budget.trimming_applied.to_string(),
    )?;
    for (label, counts) in [
        (
            "Question counts by type",
            &run.question_counts.by_question_type,
        ),
        (
            "Question counts by dataset category",
            &run.question_counts.by_dataset_category,
        ),
    ] {
        field_with(out, label, |escaped| {
            write_list(
                escaped,
                counts,
                "No counts recorded",
                |out, (key, count)| write!(out, "{key}: {count}"),
            )
        })?;
    }
    field(
        out,
        "Task failures / missing / duplicates",
        format!(
            "{} / {} / {}",
            run.task_completeness.failed,
            run.task_completeness.missing,
            run.task_completeness.duplicated
        ),
    )?;
    field(
        out,
        "Incomplete derivations",
        format!(
            "{} total · {} failed · {} timed out · {} unobserved",
            run.task_completeness.incomplete_derivation,
            run.task_completeness.incomplete_derivation_failed,
            run.task_completeness.incomplete_derivation_timed_out,
            run.task_completeness.incomplete_derivation_unobserved
        ),
    )?;
    field(
        out,
        "Meets publication bar",
        run.task_completeness.meets_publication_bar.to_string(),
    )?;
    field(
        out,
        "Top-k violations / contract errors",
        format!(
            "{} / {}",
            run.contract_errors.top_k_violations, run.contract_errors.total_errors
        ),
    )?;
    field(
        out,
        "Dataset bundles",
        run.dataset_bundles.len().to_string(),
    )?;
    for (index, bundle) in run.dataset_bundles.iter().enumerate() {
        field(
            out,
            &format!("Dataset bundle {}", index + 1),
            format_args!(
                "{} · {} bytes · SHA-256 {}",
                bundle.path, bundle.size_bytes, bundle.sha256
            ),
        )?;
    }
    out.write_all(b"</dl></section>")
}

fn write_reads<W: Write>(report: &RunReport, out: &mut W) -> io::Result<()> {
    write!(
        out,
        "<section class=\"audit-section\" id=\"audit-read\"><h3>Questions and retrieval</h3>\
         <p>{} question record(s); {} failure(s) attributed to retrieval misses, {} to answer \
         drops, {} to abstentions, and {} remain unattributed.</p>",
        report.read.per_question.len(),
        report.read.failure_attribution.fail_retrieval,
        report.read.failure_attribution.fail_answer_drop,
        report.read.failure_attribution.fail_abstention,
        report.read.failure_attribution.fail_wrong,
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

fn write_writes<W: Write>(report: &RunReport, out: &mut W) -> io::Result<()> {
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

const SKIPPED_WRITES: &str = "Unavailable (read-only run skipped writes)";

enum Timing {
    Measured(u64),
    Partial(u64),
    Unavailable(&'static str),
}

impl Timing {
    fn is_measured(&self) -> bool {
        matches!(self, Self::Measured(_))
    }
}

impl fmt::Display for Timing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Measured(ms) => write!(f, "{ms}"),
            Self::Partial(ms) => write!(f, "{ms} (partial: successful-session timings only)"),
            Self::Unavailable(label) => f.write_str(label),
        }
    }
}

fn read_latency(result: &QuestionResult) -> Timing {
    if result.retrieval_failed {
        Timing::Unavailable("Unavailable (read failed or was skipped)")
    } else if result.answer_kind == AnswerKind::Error {
        Timing::Unavailable("Unavailable (no completed read)")
    } else {
        Timing::Measured(result.read_latency_ms)
    }
}

fn ingest_latency(
    mode: RunMode,
    latency_ms: u64,
    ingest_failed: bool,
    attempted: u64,
    stored: u64,
) -> Timing {
    if mode == RunMode::ReadOnly {
        Timing::Unavailable(SKIPPED_WRITES)
    } else {
        let session_confirmed = latency_ms != 0 || attempted != 0 || stored != 0;
        match (ingest_failed, session_confirmed) {
            (true, true) => Timing::Partial(latency_ms),
            (true, false) => Timing::Unavailable("Unavailable (no successful session confirmed)"),
            (false, true) => Timing::Measured(latency_ms),
            (false, false) => {
                Timing::Unavailable("Unavailable (zero duration or write timing unconfirmed)")
            }
        }
    }
}

fn write_conversation<W: Write>(
    index: usize,
    conversation: &ConversationWrite,
    mode: RunMode,
    out: &mut W,
) -> io::Result<()> {
    write!(out, "<details class=\"audit-entry\" id=\"audit-conversation-{index}\"><summary>Conversation {} · ", index + 1)?;
    text(out, &conversation.conversation_id)?;
    write!(
        out,
        " · {} attempted / {} stored / {} deduplicated</summary><dl class=\"audit-fields\">",
        conversation.attempted, conversation.stored, conversation.deduplicated
    )?;
    field(out, "Space id", &conversation.space_id)?;
    field(
        out,
        "Write latency (ms)",
        ingest_latency(
            mode,
            conversation.write_latency_ms,
            conversation.ingest_failed,
            conversation.attempted,
            conversation.stored,
        ),
    )?;
    field(out, "Ingest failed", conversation.ingest_failed.to_string())?;
    let capture = ConversationGraphCapture::from_record(conversation);
    field(out, "Conversation graph export", capture.label())?;
    if let Some(error) = &conversation.extraction_capture_error {
        field(out, "Recorded graph export error", error)?;
    }
    field(
        out,
        "Completion observation",
        if conversation.completion_observation_incomplete {
            "Incomplete; the stream ended or could not reconcile all pending stages"
        } else {
            "No incomplete observation recorded"
        },
    )?;
    field(
        out,
        "Pending / unobserved pending stages",
        format!(
            "{} / {}",
            conversation.pending_stage_count, conversation.unobserved_pending_stage_count
        ),
    )?;
    out.write_all(b"</dl>")?;
    out.write_all(b"<details><summary>Conversation-wide graph evidence</summary><p>")?;
    text(out, capture.label())?;
    out.write_all(b"</p>")?;
    if matches!(
        capture,
        ConversationGraphCapture::Partial | ConversationGraphCapture::Complete
    ) {
        for extraction in &conversation.memory_extractions {
            out.write_all(b"<details><summary>Conversation graph export ")?;
            text(out, &extraction.memory_id)?;
            let graph = &extraction.graph;
            write!(
                out,
                " · Observed rows: {} entities, {} statements, {} relations</summary>",
                graph.entities.len(),
                graph.statements.len(),
                graph.relations.len()
            )?;
            write_graph_rows(out, graph)?;
            out.write_all(b"</details>")?;
        }
    }
    out.write_all(b"</details>")?;
    if conversation.memory_lifecycles.is_empty() {
        out.write_all(
            b"<p>Per-memory lifecycle evidence unavailable (no lifecycle records recorded).</p>",
        )?;
    } else {
        out.write_all(b"<h4>Per-memory write lifecycles</h4>")?;
        for lifecycle in &conversation.memory_lifecycles {
            write_lifecycle(lifecycle, out)?;
        }
    }
    out.write_all(b"</details>")
}

enum ConversationGraphCapture {
    Unavailable,
    Incomplete,
    Partial,
    Complete,
}

impl ConversationGraphCapture {
    fn from_record(conversation: &ConversationWrite) -> Self {
        let exports = &conversation.memory_extractions;
        if conversation.extraction_capture_error.is_none()
            && conversation.extraction_capture_complete
            && !exports.is_empty()
        {
            Self::Complete
        } else if exports.iter().any(|export| !export.graph.is_empty()) {
            Self::Partial
        } else if conversation.extraction_capture_error.is_some() || !exports.is_empty() {
            Self::Incomplete
        } else {
            Self::Unavailable
        }
    }

    fn label(&self) -> &'static str {
        match self {
            Self::Unavailable => "Unavailable (no export evidence recorded)",
            Self::Incomplete => "Incomplete (no graph rows observed)",
            Self::Partial => "Incomplete (partial graph rows observed)",
            Self::Complete => "Complete",
        }
    }
}

fn write_lifecycle<W: Write>(lifecycle: &MemoryLifecycle, out: &mut W) -> io::Result<()> {
    out.write_all(b"<details><summary>Memory lifecycle - ")?;
    text(out, &lifecycle.memory_id)?;
    write!(
        out,
        "</summary><dl class=\"audit-fields\"><dt>LSN</dt><dd>{}</dd>",
        lifecycle.lsn
    )?;
    field(out, "Text SHA-256", &lifecycle.text_sha256)?;
    field(
        out,
        "Issued (Unix ns)",
        lifecycle.issued_at_unix_nanos.to_string(),
    )?;
    field(
        out,
        "Returned (Unix ns)",
        lifecycle.returned_at_unix_nanos.to_string(),
    )?;
    field(
        out,
        "Fully written (Unix ns)",
        optional(lifecycle.fully_written_at_unix_nanos),
    )?;
    field(
        out,
        "Total latency (us)",
        optional(lifecycle.total_latency_us),
    )?;
    for (label, synchronous) in [
        ("Synchronous latency (us)", true),
        ("Asynchronous latency (us)", false),
    ] {
        let timings = lifecycle
            .stages
            .iter()
            .filter(|stage| MemoryLifecycleStage::is_synchronous(&stage.name) == synchronous)
            .map(MemoryLifecycleStage::measured_latency_us);
        field(out, label, captured_stage_latency(timings))?;
    }
    field_with(out, "Pending stages", |escaped| {
        write_list(
            escaped,
            &lifecycle.pending_stages,
            "None recorded",
            |out, stage| write!(out, "{stage:?}"),
        )
    })?;
    field(
        out,
        "Observed completions",
        lifecycle.observed_completions.len().to_string(),
    )?;
    field(out, "Stage records", lifecycle.stages.len().to_string())?;
    out.write_all(b"</dl>")?;
    if lifecycle.observed_completions.is_empty() {
        out.write_all(b"<p>No stage completion events were observed.</p>")?;
    } else {
        out.write_all(b"<h5>Observed completion events</h5><ul>")?;
        for completion in &lifecycle.observed_completions {
            write!(
                out,
                "<li>{:?} · {:?} · observed at Unix ns {}</li>",
                completion.stage_kind, completion.outcome, completion.observed_at_unix_nanos
            )?;
        }
        out.write_all(b"</ul>")?;
    }
    if lifecycle.stages.is_empty() {
        out.write_all(b"<p>No stage timing records were captured.</p>")?;
    } else {
        out.write_all(b"<table><thead><tr><th>Stage</th><th>Status</th><th>Latency (us)</th></tr></thead><tbody>")?;
        for stage in &lifecycle.stages {
            out.write_all(b"<tr><td>")?;
            text(out, &stage.name)?;
            out.write_all(b"</td><td>")?;
            text(out, &stage.status)?;
            write!(
                out,
                "</td><td>{}</td></tr>",
                optional(stage.measured_latency_us())
            )?;
        }
        out.write_all(b"</tbody></table>")?;
    }
    out.write_all(b"</details>")
}

fn captured_stage_latency(timings: impl Iterator<Item = Option<u64>>) -> String {
    let mut latency_us = 0;
    let mut measured = 0;
    let mut missing = 0;
    for timing in timings {
        if let Some(timing) = timing {
            latency_us += timing;
            measured += 1;
        } else {
            missing += 1;
        }
    }
    match (measured, missing) {
        (0, 0) => "Unavailable (no stage timing records captured)".to_owned(),
        (0, _) => format!("Unavailable ({missing} stage timing record(s) timed out)"),
        (_, 0) => format!("{latency_us} (sum of {measured} captured stage timing record(s))"),
        _ => format!(
            "{latency_us} (sum of {measured} captured stage timing record(s); {missing} timed out)"
        ),
    }
}

fn write_graph<W: Write>(out: &mut W, title: &str, graph: &MemoryGraph) -> io::Result<()> {
    out.write_all(b"<details><summary>")?;
    text(out, title)?;
    write!(
        out,
        " · {} entities, {} statements, {} relations</summary>",
        graph.entities.len(),
        graph.statements.len(),
        graph.relations.len()
    )?;
    if graph.is_empty() {
        out.write_all(
            b"<p>Graph captured; it contains zero entities, statements, and relations.</p>",
        )?;
    }
    write_graph_rows(out, graph)?;
    out.write_all(b"</details>")
}

fn write_graph_rows<W: Write>(out: &mut W, graph: &MemoryGraph) -> io::Result<()> {
    for entity in &graph.entities {
        out.write_all(b"<p>Entity: ")?;
        text(out, &entity.name)?;
        out.write_all(b" - type ")?;
        text(out, &entity.type_qname)?;
        out.write_all(b"</p>")?;
    }
    for statement in &graph.statements {
        out.write_all(b"<p>Statement: ")?;
        text(out, &statement.subject)?;
        out.write_all(b" --")?;
        text(out, &statement.predicate)?;
        out.write_all(b" -> ")?;
        text(out, &statement.object)?;
        write!(out, " (confidence {:.4})</p>", statement.confidence)?;
    }
    for relation in &graph.relations {
        out.write_all(b"<p>Relation: ")?;
        text(out, &relation.subject)?;
        out.write_all(b" --")?;
        text(out, &relation.predicate)?;
        out.write_all(b" -> ")?;
        text(out, &relation.object)?;
        out.write_all(b"</p>")?;
    }
    Ok(())
}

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
    let has_percentiles = report.metrics.latency.write_p50_ms.is_some()
        || report.metrics.latency.write_p95_ms.is_some();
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

fn write_summary_evidence<W: Write>(report: &RunReport, out: &mut W) -> io::Result<()> {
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
    field(
        out,
        "Write latency p50 / p95 (ms)",
        if report.run.mode == RunMode::ReadOnly {
            SKIPPED_WRITES.to_owned()
        } else {
            format!(
                "{} / {}",
                optional(report.metrics.latency.write_p50_ms),
                optional(report.metrics.latency.write_p95_ms)
            )
        },
    )?;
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
        field(
            out,
            "Retrieval recall@1 / @5 / @10",
            format!(
                "{:.4} / {:.4} / {:.4}",
                retrieval.recall_at_1, retrieval.recall_at_5, retrieval.recall_at_10
            ),
        )?;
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

fn write_raw_json<W: Write>(report: &RunReport, out: &mut W) -> io::Result<()> {
    out.write_all(b"<details class=\"audit-raw\"><summary>Complete raw RunReport JSON</summary><pre><code id=\"audit-raw-json\">")?;
    {
        let mut escaped = HtmlEscapingWriter::new(&mut *out);
        serde_json::to_writer_pretty(&mut escaped, report)?;
    }
    out.write_all(b"</code></pre></details>")
}

fn field<W: Write>(out: &mut W, label: &str, value: impl fmt::Display) -> io::Result<()> {
    field_with(out, label, |escaped| write!(escaped, "{value}"))
}

fn field_with<W: Write>(
    out: &mut W,
    label: &str,
    value: impl FnOnce(&mut HtmlEscapingWriter<&mut W>) -> io::Result<()>,
) -> io::Result<()> {
    out.write_all(b"<dt>")?;
    text(out, label)?;
    out.write_all(b"</dt><dd>")?;
    value(&mut HtmlEscapingWriter::new(&mut *out))?;
    out.write_all(b"</dd>")
}

fn write_list<W: Write, T>(
    out: &mut HtmlEscapingWriter<W>,
    entries: impl IntoIterator<Item = T>,
    empty: &str,
    mut write_entry: impl FnMut(&mut HtmlEscapingWriter<W>, T) -> io::Result<()>,
) -> io::Result<()> {
    let mut entries = entries.into_iter();
    let Some(first) = entries.next() else {
        return out.write_all(empty.as_bytes());
    };
    write_entry(out, first)?;
    for entry in entries {
        out.write_all(b", ")?;
        write_entry(out, entry)?;
    }
    Ok(())
}

fn text<W: Write>(out: &mut W, value: &str) -> io::Result<()> {
    let mut escaped = HtmlEscapingWriter::new(out);
    escaped.write_all(value.as_bytes())
}

fn observed(value: Option<u64>) -> String {
    value.map_or_else(
        || "Unavailable (not observed)".to_owned(),
        |value| format!("{value} (observed)"),
    )
}

fn optional<T: std::fmt::Display>(value: Option<T>) -> String {
    value.map_or_else(
        || "Unavailable (not recorded)".to_owned(),
        |value| value.to_string(),
    )
}

/// Escapes HTML metacharacters while preserving arbitrary UTF-8 byte runs.
struct HtmlEscapingWriter<W> {
    destination: W,
}

impl<W> HtmlEscapingWriter<W> {
    fn new(destination: W) -> Self {
        Self { destination }
    }
}

impl<W: Write> Write for HtmlEscapingWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let mut run_start = 0;
        for (index, byte) in bytes.iter().enumerate() {
            let entity = match byte {
                b'&' => Some(b"&amp;".as_slice()),
                b'<' => Some(b"&lt;".as_slice()),
                b'>' => Some(b"&gt;".as_slice()),
                b'"' => Some(b"&quot;".as_slice()),
                b'\'' => Some(b"&#39;".as_slice()),
                _ => None,
            };
            if let Some(entity) = entity {
                self.destination.write_all(&bytes[run_start..index])?;
                self.destination.write_all(entity)?;
                run_start = index + 1;
            }
        }
        self.destination.write_all(&bytes[run_start..])?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.destination.flush()
    }
}

#[cfg(test)]
mod tests {
    use std::io::{self, BufWriter, Write};

    use super::{write, HtmlEscapingWriter};
    use crate::bench::report::format::html::{
        write_complete_page, HtmlReporter, REPORT_CLOSE, REPORT_FOOTER,
    };
    use crate::bench::report::run_report::RunReport;
    use crate::bench::report::shape::{BenchmarkMeta, BenchmarkReport};
    use crate::bench::score::metrics::{
        compute_full_metrics, ConversationWriteCounts, WriteQualityMetrics,
    };

    fn report() -> RunReport {
        let metrics = compute_full_metrics(&[], &[]);
        let mut fixture: serde_json::Value = serde_json::from_str(
            r#"{
                "schema_version": 2,
                "run": {
                    "benchmark_id": "audit-fixture",
                    "benchmark_name": "Audit <script>alert(1)</script>",
                    "benchmark_url": "",
                    "instance_count": 1,
                    "endpoint": "127.0.0.1:9090",
                    "namespace": "audit-space",
                    "max_results": 10,
                    "mode": "ingest",
                    "judge_type": "heuristic",
                    "judge_model": "heuristic",
                    "judge_prompt_version": "v1",
                    "judge_prompt_sha256": "abc",
                    "judge_temperature": 0.0,
                    "judge_heuristic_fallbacks": 0,
                    "run_started_unix_nanos": 10,
                    "run_finished_unix_nanos": 20
                },
            "write": {"summary": {}},
                "read": {
                    "per_question": [{
                        "question_id": "q-1",
                        "question_type": "single_hop",
                        "dataset_category": null,
                        "question": "Where is Alice?",
                        "ground_truth": "Paris",
                        "system_answer": "Paris",
                        "answer_kind": "single",
                        "verdict": "correct",
                        "score": 1.0,
                        "write_latency_ms": 2,
                        "read_latency_ms": 3,
                        "tokens_write": 0,
                        "tokens_read": 0,
                        "synth_tokens": null,
                        "memories_retrieved": 1,
                        "retrieved_memory_contents": ["Alice lives in Paris"],
                        "judge_reasoning": "The answer matches.",
                        "context_supported": true,
                        "context_support_reasoning": "The memory supports the answer.",
                        "ingestion_failed": false,
                        "retrieval_failed": false,
                        "write_attempted": 1,
                        "write_stored": 1,
                        "write_deduplicated": 0,
                        "retrieved": [{
                            "memory_id": "42",
                            "text": "Alice lives in Paris",
                            "ingested_at": 1,
                            "similarity_score": 0.91,
                            "fused_score": 0.88,
                            "rerank_score": null,
                            "confidence": 0.8,
                            "contributing_retrievers": ["semantic"],
                            "graph": null
                        }],
                        "fail_stage": null,
                        "plan_trace": null
                    }],
                    "failure_attribution": {
                        "fail_retrieval": 0,
                        "fail_answer_drop": 0,
                        "fail_abstention": 0,
                        "fail_wrong": 0
                    }
                },
                "competitors": []
            }"#,
        )
        .expect("JSON fixture");
        fixture["metrics"] = serde_json::to_value(metrics).expect("metrics fixture");
        fixture["write"]["summary"] =
            serde_json::to_value(WriteQualityMetrics::default()).expect("write summary fixture");
        serde_json::from_value(fixture).expect("fixture report")
    }

    fn captured_report() -> RunReport {
        let mut value = serde_json::to_value(report()).expect("base fixture");
        value["run"]["benchmark_url"] = serde_json::json!("https://example.test/benchmark");
        value["run"]["dataset_bundles"] = serde_json::json!([{
            "path": "dataset <img src=x onerror=alert(1)>",
            "size_bytes": 8,
            "sha256": "abc123"
        }]);
        value["read"]["per_question"][0]["question"] =
            serde_json::json!("Where is <script>alert(1)</script>? https://evil.test");
        value["read"]["per_question"][0]["ground_truth"] =
            serde_json::json!("<b>Paris</b> & 'France'");
        value["read"]["per_question"][0]["system_answer"] =
            serde_json::json!("<svg onload=alert(1)>");
        value["read"]["per_question"][0]["plan_trace"] = serde_json::json!({
            "trace_text": "route <script>alert(1)</script> & retrieve https://evil.test",
            "total_latency_ms": 4.25
        });
        value["read"]["per_question"][0]["retrieved"][0]["text"] =
            serde_json::json!("Memory <img src=x onerror=alert(1)> & details");
        value["read"]["per_question"][0]["retrieved"][0]["graph"] = serde_json::json!({
            "entities": [{"name": "<script>Entity</script>", "type_qname": "brain:Person"}],
            "statements": [{"subject": "Alice", "predicate": "worksAt", "object": "Acme", "confidence": 0.9}],
            "relations": [{
                "subject": "Alice",
                "predicate": "employedBy",
                "object": "Acme",
                "polarity": "positive",
                "modality": "actual",
                "recurrence": "single"
            }]
        });
        value["write"]["drain"] = serde_json::json!({
            "extractor_items_written": 0,
            "statement_rows_embedded": 0,
            "flushed": true,
            "verdict": "queues_empty"
        });
        value["write"]["extraction"] = serde_json::json!({
            "tier_ran_pattern": 0,
            "tier_ran_classifier": 0,
            "tier_ran_llm": 0,
            "tier_failed": 0,
            "dropped": {"availability": "measured", "value": 0},
            "dropped_by_reason": {},
            "entities": 0,
            "statements": 0,
            "relations": 0
        });
        value["write"]["conversations"] = serde_json::json!([{
            "conversation_id": "c0",
            "space_id": "space-1",
            "write_latency_ms": 25,
            "attempted": 1,
            "stored": 1,
            "deduplicated": 0,
            "stored_memory_ids": ["42"],
            "memory_extractions": [{
                "memory_id": "conversation:c0",
                "graph": {
                    "entities": [{"name": "Alice", "type_qname": "brain:Person"}],
                    "statements": [],
                    "relations": []
                }
            }],
            "extraction_capture_complete": true,
            "extraction_capture_error": null,
            "memory_lifecycles": [{
                "memory_id": "42",
                "lsn": 7,
                "text_sha256": "deadbeef",
                "issued_at_unix_nanos": 100,
                "returned_at_unix_nanos": 200,
                "pending_stages": [],
                "observed_completions": [],
                "fully_written_at_unix_nanos": 300,
                "synchronous_latency_us": 15,
                "async_latency_us": 4,
                "estimated_async_started_at_unix_nanos": 115,
                "total_latency_us": 19,
                "stages": [
                    {"name": "persist", "status": "ok", "latency_us": 15},
                    {"name": "extract", "status": "ok", "latency_us": 4}
                ]
            }],
            "completion_observation_incomplete": false,
            "pending_stage_count": 0,
            "unobserved_pending_stage_count": 0,
            "ingest_failed": false
        }]);
        serde_json::from_value(value).expect("captured fixture")
    }

    fn partial_report() -> RunReport {
        let mut value = serde_json::to_value(captured_report()).expect("captured fixture");
        value["write"]["drain"]["flushed"] = serde_json::json!(false);
        value["write"]["drain"]["extractor_items_written"] = serde_json::json!(0);
        value["write"]["drain"]["statement_rows_embedded"] = serde_json::Value::Null;
        value["write"]["drain"]["verdict"] = serde_json::json!("queues_not_empty");
        value["write"]["extraction"] = serde_json::json!({
            "tier_ran_pattern": 3,
            "tier_ran_classifier": null,
            "tier_ran_llm": null,
            "tier_failed": 1,
            "dropped": {"availability": "partial", "known": 2, "observed_families": 1},
            "dropped_by_reason": {"schema": 2},
            "entities": null,
            "statements": null,
            "relations": null
        });
        value["write"]["conversations"][0]["extraction_capture_complete"] =
            serde_json::json!(false);
        value["write"]["conversations"][0]["extraction_capture_error"] =
            serde_json::json!("<script>capture failed</script>");
        value["write"]["conversations"][0]["completion_observation_incomplete"] =
            serde_json::json!(true);
        value["write"]["conversations"][0]["pending_stage_count"] = serde_json::json!(2);
        value["write"]["conversations"][0]["unobserved_pending_stage_count"] = serde_json::json!(1);
        value["write"]["conversations"][0]["memory_lifecycles"][0]["stages"][0]["status"] =
            serde_json::json!("failed");
        serde_json::from_value(value).expect("partial fixture")
    }

    fn summary(report: &RunReport) -> BenchmarkReport {
        let meta = BenchmarkMeta::new(
            report.run.benchmark_id.as_str(),
            report.run.benchmark_name.as_str(),
            report.run.benchmark_url.as_str(),
            report.run.judge_type.as_str(),
            report.run.instance_count,
        );
        BenchmarkReport::build(
            meta,
            report.metrics.clone(),
            report.competitors.clone(),
            Vec::new(),
            Vec::new(),
        )
        .expect("summary fixture")
    }

    fn production_page(report: &RunReport, label: &str) -> String {
        let summary = summary(report);
        let path = std::env::temp_dir().join(format!(
            "brain-eval-complete-html-{}-{label}.html",
            std::process::id()
        ));
        HtmlReporter
            .write_complete(&summary, report, &path)
            .expect("production HTML writer");
        let html = std::fs::read_to_string(&path).expect("read complete report");
        let _ = std::fs::remove_file(path);
        html
    }

    fn assert_raw_round_trip(report: &RunReport, html: &str) {
        let start = html
            .find("<code id=\"audit-raw-json\">")
            .expect("raw JSON block")
            + "<code id=\"audit-raw-json\">".len();
        let end = html[start..].find("</code>").expect("raw JSON end") + start;
        let decoded = decode_html(&html[start..end]);
        let expected = serde_json::to_string_pretty(report).expect("canonical JSON");
        assert_eq!(decoded, expected);
        let parsed: RunReport = serde_json::from_str(&decoded).expect("decode RunReport");
        assert_eq!(
            serde_json::to_string_pretty(&parsed).expect("re-encode RunReport"),
            expected
        );
    }

    fn decode_html(value: &str) -> String {
        value
            .replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&gt;", ">")
            .replace("&lt;", "<")
            .replace("&amp;", "&")
    }

    fn typed_entry<'a>(html: &'a str, id: &str) -> &'a str {
        html.split_once(&format!("id=\"{id}\""))
            .expect("typed entry")
            .1
            .split_once("</section>")
            .expect("typed section end")
            .0
    }

    #[test]
    fn typed_fields_stream_full_escaped_values_and_counts() {
        use serde_json::json;

        let long = "<é>&\"'".repeat(4096);
        let escaped = "&lt;é&gt;&amp;&quot;&#39;".repeat(4096);
        let mut value = serde_json::to_value(captured_report()).expect("captured fixture");
        value["run"]["benchmark_name"] = json!(long);
        value["run"]["benchmark_id"] = json!(long);
        value["run"]["dataset_bundles"][0]["path"] = json!(long);
        value["run"]["dataset_bundles"][0]["sha256"] = json!(long);
        value["run"]["question_types"] = json!([long, "second & filter"]);
        value["run"]["question_counts"]["by_question_type"] = json!({(long.clone()): 7});
        value["run"]["question_counts"]["by_dataset_category"] =
            json!({(long.clone()): 8, "z <last>": 9});
        value["read"]["per_question"][0]["dataset_category"] = json!(long);
        value["read"]["per_question"][0]["retrieved"][0]["contributing_retrievers"] =
            json!([long, "second & retriever"]);
        value["write"]["conversations"][0]["memory_lifecycles"][0]["pending_stages"] =
            json!([2, 1]);
        value["write"]["extraction"]["dropped_by_reason"] =
            json!({(long): 0, "missing <count>": null, "observed & positive": 2});

        let report = serde_json::from_value(value).expect("long field fixture");
        let mut bytes = Vec::new();
        write(&report, &mut bytes).expect("write audit");
        let html = String::from_utf8(bytes).expect("UTF-8 HTML");
        let method = typed_entry(&html, "audit-run");
        for field in [
            format!("Benchmark</dt><dd>{escaped} ({escaped})</dd>"),
            format!("Dataset bundle 1</dt><dd>{escaped} · 8 bytes · SHA-256 {escaped}</dd>"),
            format!("Question types</dt><dd>{escaped}, second &amp; filter</dd>"),
            format!("Question counts by type</dt><dd>{escaped}: 7</dd>"),
            format!(
                "Question counts by dataset category</dt><dd>{escaped}: 8, z &lt;last&gt;: 9</dd>"
            ),
        ] {
            assert!(method.contains(&field));
        }
        let question = typed_entry(&html, "audit-question-0");
        assert!(question.contains(&format!("Dataset category</dt><dd>{escaped}</dd>")));
        assert!(question.contains(&format!(
            "Contributing retrievers</dt><dd>{escaped}, second &amp; retriever</dd>"
        )));
        let writes = typed_entry(&html, "audit-write");
        assert!(writes.contains("Pending stages</dt><dd>Extractor, TemporalEdge</dd>"));
        assert!(writes.contains(&format!(
            "apply-pass drop reasons: {escaped} 0, missing &lt;count&gt; unobserved, observed &amp; positive 2 (a subset of the dropped total;"
        )));
        assert!(!html.contains("<é>"));
        assert_raw_round_trip(&report, &html);
    }

    #[test]
    fn typed_fields_distinguish_empty_and_absent_evidence() {
        use serde_json::json;

        for (filter, expected) in [
            (json!(null), "All (no filter recorded)"),
            (json!([]), "Empty recorded filter"),
        ] {
            let mut value = serde_json::to_value(captured_report()).expect("captured fixture");
            value["run"]["question_types"] = filter;
            value["read"]["per_question"][0]["retrieved"][0]["contributing_retrievers"] = json!([]);
            let report = serde_json::from_value(value).expect("empty field fixture");
            let mut bytes = Vec::new();
            write(&report, &mut bytes).expect("write audit");
            let html = String::from_utf8(bytes).expect("UTF-8 HTML");
            let method = typed_entry(&html, "audit-run");
            assert!(method.contains(&format!("Question types</dt><dd>{expected}</dd>")));
            assert!(method.contains("Question counts by type</dt><dd>No counts recorded</dd>"));
            let question = typed_entry(&html, "audit-question-0");
            assert!(question.contains("Dataset category</dt><dd>Unavailable (not recorded)</dd>"));
            assert!(question.contains("Contributing retrievers</dt><dd>None recorded</dd>"));
            let writes = typed_entry(&html, "audit-write");
            assert!(writes.contains("Pending stages</dt><dd>None recorded</dd>"));
            assert!(!writes.contains("apply-pass drop reasons:"));
            assert_raw_round_trip(&report, &html);
        }
    }

    #[test]
    fn detailed_report_embeds_all_sections_safely_without_external_resources() {
        let base = report();
        assert_eq!(base.run.judge_temperature, Some(0.0));
        let html = production_page(&base, "absent");
        assert!(html.contains("<dt>Judge temperature</dt><dd>0</dd>"));
        assert!(html.contains("id=\"audit-run\""));
        assert!(html.contains("Run report schema version: 2"));
        assert!(html.contains("id=\"audit-write\""));
        assert!(html.contains("id=\"audit-read\""));
        assert!(html.contains("id=\"audit-metrics\""));
        assert!(html.contains("id=\"audit-competitors\""));
        assert!(html.contains("id=\"audit-raw-json\""));
        assert!(html.contains("Where is Alice?"));
        assert!(html.contains("Alice lives in Paris"));
        assert!(html.contains("Drain observation unavailable (not recorded)."));
        assert!(html.contains("Extraction health unavailable (no observation recorded)."));
        assert!(html.contains("Graph evidence unavailable (not captured or not returned)."));
        assert!(html.contains("Query trace unavailable (not captured or not returned)."));
        assert!(html.contains("<header class=\"hdr\">"));
        assert!(html.contains("class=\"cards\""));
        assert!(html.contains("Audit &lt;script&gt;alert(1)&lt;/script&gt;"));
        assert!(!html.contains("<script>alert(1)</script>"));
        assert!(!html.contains("src=\""));
        assert!(!html.contains("onerror="));
        assert_raw_round_trip(&base, &html);
    }

    #[test]
    fn typed_questions_distinguish_unavailable_retrieval_and_observed_results() {
        use serde_json::json;

        let base = serde_json::to_value(report()).expect("base fixture");
        let empty = "No memories returned (recorded count: 0).";
        for (label, kind, ingest_failed, recall_failed, hits, ranked, expected) in [
            (
                "failed-recall",
                "error",
                false,
                true,
                0,
                false,
                "Retrieval evidence unavailable (recall failed or was skipped).",
            ),
            (
                "pre-read-failure",
                "error",
                true,
                false,
                0,
                false,
                "Retrieval evidence unavailable (no completed read).",
            ),
            (
                "missing-ranked-details",
                "single",
                false,
                false,
                1,
                false,
                "Ranked retrieval details unavailable (recorded hit count: 1).",
            ),
            ("empty-recall", "none", false, false, 0, false, empty),
            (
                "empty-after-incomplete-ingest",
                "none",
                true,
                false,
                0,
                false,
                empty,
            ),
            (
                "hits-after-incomplete-ingest",
                "single",
                true,
                false,
                1,
                true,
                "Rank 1 · memory 42",
            ),
        ] {
            let mut value = base.clone();
            let question = &mut value["read"]["per_question"][0];
            question["answer_kind"] = json!(kind);
            question["ingestion_failed"] = json!(ingest_failed);
            question["retrieval_failed"] = json!(recall_failed);
            question["memories_retrieved"] = json!(hits);
            if !ranked && hits > 0 {
                question
                    .as_object_mut()
                    .expect("question object")
                    .remove("retrieved");
            }
            if hits == 0 {
                question["retrieved"] = json!([]);
                question["retrieved_memory_contents"] = json!([]);
                question["system_answer"] = json!("");
            }
            if kind == "error" {
                if ingest_failed {
                    question["write_latency_ms"] = json!(0);
                    question["write_attempted"] = json!(0);
                    question["write_stored"] = json!(0);
                }
                question["read_latency_ms"] = json!(0);
                question["verdict"] = json!("incorrect");
                question["score"] = json!(0.0);
                question["context_supported"] = json!(null);
                question["context_support_reasoning"] = json!("");
                question["judge_reasoning"] = json!("<script>read error</script>");
            } else {
                question["synth_tokens"] = json!(0);
            }
            let report = serde_json::from_value(value).expect("question fixture");
            let html = production_page(&report, label);
            let entry = typed_entry(&html, "audit-question-0");
            assert!(entry.contains(expected), "{label}");
            assert_eq!(entry.contains(empty), expected == empty, "{label}");
            assert!(entry.contains("Server write / read tokens</dt><dd>Unmeasured</dd>"));
            let timings = match (kind, ingest_failed) {
                ("error", true) => "Unavailable (no successful session confirmed) / Unavailable (no completed read)",
                ("error", false) => "2 / Unavailable (read failed or was skipped)",
                (_, true) => "2 (partial: successful-session timings only) / 3",
                _ => "2 / 3",
            };
            assert!(
                entry.contains(&format!("Write / read latency (ms)</dt><dd>{timings}</dd>")),
                "{label}"
            );
            if kind == "error" {
                assert!(entry.contains("&lt;script&gt;read error&lt;/script&gt;"));
                assert!(!html.contains("<script>read error</script>"));
                assert!(entry.contains("Synthesis tokens</dt><dd>Unavailable (not observed)</dd>"));
            } else {
                assert!(entry.contains("Synthesis tokens</dt><dd>0 (observed)</dd>"));
            }
            assert!(typed_entry(&html, "audit-metrics")
                .contains("Average server write / read tokens</dt><dd>Unmeasured</dd>"));
            assert_raw_round_trip(&report, &html);
        }
    }

    #[test]
    fn read_only_timing_preserves_a_completed_zero_ms_read() {
        use serde_json::json;

        let mut value = serde_json::to_value(report()).expect("base fixture");
        value["run"]["mode"] = json!("read_only");
        let question = &mut value["read"]["per_question"][0];
        question["write_latency_ms"] = json!(0);
        question["write_attempted"] = json!(0);
        question["write_stored"] = json!(0);
        question["read_latency_ms"] = json!(0);
        value["metrics"]["latency"]["write_p50_ms"] = json!(0);
        value["metrics"]["latency"]["write_p95_ms"] = json!(0);
        value["metrics"]["latency"]["read_p50_ms"] = json!(0);
        value["metrics"]["latency"]["read_p95_ms"] = json!(0);
        let report = serde_json::from_value(value).expect("read-only timing fixture");
        let html = production_page(&report, "read-only-zero-ms");
        let entry = typed_entry(&html, "audit-question-0");
        assert!(entry.contains(
            "Write / read latency (ms)</dt><dd>Unavailable (read-only run skipped writes) / 0</dd>"
        ));
        let metrics = typed_entry(&html, "audit-metrics");
        assert!(html
            .contains("Conversation write records: Unavailable (read-only run skipped writes)."));
        assert!(metrics.contains(
            "Write latency p50 / p95 (ms)</dt><dd>Unavailable (read-only run skipped writes)</dd>"
        ));
        assert!(metrics.contains("Read latency p50 / p95 (ms)</dt><dd>0 / 0</dd>"));
        assert!(metrics.contains(
            "Latency percentile coverage</dt><dd>Write: all samples are skipped-write placeholders (sample count unavailable). Read: all 1 samples were measured.</dd>"
        ));
        assert_raw_round_trip(&report, &html);
    }

    #[test]
    fn write_timing_uses_recorded_evidence_for_questions_and_conversations() {
        use serde_json::json;

        for (label, mode, latency, attempts, ingest_failed, recall_failed, expected_write) in [
            (
                "empty-ingest",
                "ingest",
                0,
                0,
                false,
                false,
                "Unavailable (zero duration or write timing unconfirmed)",
            ),
            (
                "no-successful-session",
                "ingest",
                0,
                0,
                true,
                false,
                "Unavailable (no successful session confirmed)",
            ),
            ("measured-zero", "ingest", 0, 1, false, false, "0"),
            (
                "timed-before-failed-recall",
                "ingest",
                17,
                0,
                false,
                true,
                "17",
            ),
            (
                "partial-zero-attempt-ingest",
                "ingest",
                17,
                0,
                true,
                false,
                "17 (partial: successful-session timings only)",
            ),
            (
                "read-only",
                "read_only",
                0,
                0,
                false,
                false,
                "Unavailable (read-only run skipped writes)",
            ),
        ] {
            let mut value = serde_json::to_value(captured_report()).expect("captured fixture");
            value["run"]["mode"] = json!(mode);
            let question = &mut value["read"]["per_question"][0];
            question["write_latency_ms"] = json!(latency);
            question["write_attempted"] = json!(attempts);
            question["write_stored"] = json!(attempts);
            question["ingestion_failed"] = json!(ingest_failed);
            question["retrieval_failed"] = json!(recall_failed);
            question["read_latency_ms"] = json!(if recall_failed { 0 } else { 3 });
            if recall_failed {
                question["answer_kind"] = json!("error");
                question["system_answer"] = json!("");
                question["verdict"] = json!("incorrect");
                question["score"] = json!(0.0);
                question["memories_retrieved"] = json!(0);
                question["retrieved_memory_contents"] = json!([]);
                question["retrieved"] = json!([]);
                question["synth_tokens"] = json!(null);
                question["plan_trace"] = json!(null);
            }
            let conversation = &mut value["write"]["conversations"][0];
            conversation["write_latency_ms"] = json!(latency);
            conversation["attempted"] = json!(attempts);
            conversation["stored"] = json!(attempts);
            conversation["ingest_failed"] = json!(ingest_failed);
            if attempts == 0 {
                conversation["stored_memory_ids"] = json!([]);
                conversation["memory_lifecycles"] = json!([]);
            }
            value["metrics"]["latency"]["write_p50_ms"] = json!(latency);
            value["metrics"]["latency"]["write_p95_ms"] = json!(latency);

            let report = serde_json::from_value(value).expect("write timing fixture");
            let html = production_page(&report, label);
            let expected_read = if recall_failed {
                "Unavailable (read failed or was skipped)"
            } else {
                "3"
            };
            assert!(
                typed_entry(&html, "audit-question-0").contains(&format!(
                    "Write / read latency (ms)</dt><dd>{expected_write} / {expected_read}</dd>"
                )),
                "{label}"
            );
            assert!(
                typed_entry(&html, "audit-conversation-0")
                    .contains(&format!("Write latency (ms)</dt><dd>{expected_write}</dd>")),
                "{label}"
            );
            let metrics = typed_entry(&html, "audit-metrics");
            let expected_percentiles = if mode == "read_only" {
                expected_write.to_owned()
            } else {
                format!("{latency} / {latency}")
            };
            assert!(
                metrics.contains(&format!(
                    "Write latency p50 / p95 (ms)</dt><dd>{expected_percentiles}</dd>"
                )),
                "{label}"
            );
            let write_coverage = match label {
                "measured-zero" | "timed-before-failed-recall" => "all 1 samples were measured",
                _ => "1 of 1 samples are placeholders",
            };
            let read_coverage = if recall_failed {
                "1 of 1 samples are placeholders"
            } else {
                "all 1 samples were measured"
            };
            assert!(metrics.contains(&format!(
                "Latency percentile coverage</dt><dd>Write: {write_coverage}. Read: {read_coverage}.</dd>"
            )), "{label}");
            assert_raw_round_trip(&report, &html);
        }
    }

    #[test]
    fn write_percentiles_qualify_a_sample_missing_from_the_ledger() {
        use serde_json::json;

        let mut value = serde_json::to_value(captured_report()).expect("captured fixture");
        value["run"]["instance_count"] = json!(2);
        value["write"]["conversations"][0]["write_latency_ms"] = json!(17);
        let questions = value["read"]["per_question"].as_array_mut().unwrap();
        questions[0]["write_latency_ms"] = json!(17);
        let mut skipped = questions[0].clone();
        for (key, field) in [
            ("question_id", json!("skipped")),
            ("system_answer", json!("")),
            ("answer_kind", json!("error")),
            ("verdict", json!("incorrect")),
            ("score", json!(0.0)),
            ("write_latency_ms", json!(0)),
            ("read_latency_ms", json!(0)),
            ("write_attempted", json!(0)),
            ("write_stored", json!(0)),
            ("write_deduplicated", json!(0)),
            ("memories_retrieved", json!(0)),
            ("retrieved_memory_contents", json!([])),
            ("retrieved", json!([])),
            ("retrieval_failed", json!(true)),
            ("ingestion_failed", json!(false)),
            ("context_supported", json!(null)),
            ("context_support_reasoning", json!("")),
            ("judge_reasoning", json!("Read skipped")),
            ("synth_tokens", json!(null)),
            ("fail_stage", json!(null)),
            ("plan_trace", json!(null)),
        ] {
            skipped[key] = field;
        }
        questions.push(skipped);
        let mut report: RunReport = serde_json::from_value(value).expect("omitted write fixture");
        let results = report
            .read
            .per_question
            .iter()
            .map(|row| row.result.clone())
            .collect::<Vec<_>>();
        report.metrics = compute_full_metrics(
            &results,
            &[
                ConversationWriteCounts {
                    latency_ms: 17,
                    attempted: 1,
                    stored: 1,
                    ..Default::default()
                },
                ConversationWriteCounts::default(),
            ],
        );
        let html = production_page(&report, "write-sample-missing-from-ledger");
        assert_eq!(report.write.conversations.len(), 1);
        assert!(typed_entry(&html, "audit-conversation-0")
            .contains("Write latency (ms)</dt><dd>17</dd>"));
        let metrics = typed_entry(&html, "audit-metrics");
        assert!(metrics.contains("Write latency p50 / p95 (ms)</dt><dd>17 / 17</dd>"));
        assert!(metrics.contains(
            "Latency percentile coverage</dt><dd>Write: 0 of 1 recorded conversation samples are placeholders (full percentile coverage unavailable). Read: 1 of 2 samples are placeholders.</dd>"
        ));
        assert_raw_round_trip(&report, &html);
    }

    #[test]
    fn lifecycle_timing_reports_only_captured_stage_sums() {
        use serde_json::json;

        for (label, stages, async_latency_us, synchronous, asynchronous) in [
            (
                "no-stage-timings",
                json!([]),
                0,
                "Unavailable (no stage timing records captured)",
                "Unavailable (no stage timing records captured)",
            ),
            (
                "only-timeouts",
                json!([
                    {"name": "persist", "status": "timeout", "latency_us": 0},
                    {"name": "extract", "status": "timeout", "latency_us": 0}
                ]),
                0,
                "Unavailable (1 stage timing record(s) timed out)",
                "Unavailable (1 stage timing record(s) timed out)",
            ),
            (
                "synchronous-only",
                json!([{"name": "persist", "status": "ok", "latency_us": 0}]),
                0,
                "0 (sum of 1 captured stage timing record(s))",
                "Unavailable (no stage timing records captured)",
            ),
            (
                "synchronous-and-asynchronous",
                json!([
                    {"name": "persist", "status": "ok", "latency_us": 0},
                    {"name": "extract", "status": "ok", "latency_us": 4}
                ]),
                4,
                "0 (sum of 1 captured stage timing record(s))",
                "4 (sum of 1 captured stage timing record(s))",
            ),
        ] {
            let mut value = serde_json::to_value(captured_report()).expect("captured fixture");
            let conversation = &mut value["write"]["conversations"][0];
            conversation["ingest_failed"] = json!(true);
            let lifecycle = &mut conversation["memory_lifecycles"][0];
            lifecycle["synchronous_latency_us"] = json!(0);
            lifecycle["async_latency_us"] = json!(async_latency_us);
            lifecycle["total_latency_us"] = json!(null);
            lifecycle["stages"] = stages;
            let report = serde_json::from_value(value).expect("lifecycle timing fixture");
            let html = production_page(&report, label);
            let entry = typed_entry(&html, "audit-conversation-0");
            assert!(entry.contains(
                "Write latency (ms)</dt><dd>25 (partial: successful-session timings only)</dd>"
            ));
            assert!(
                entry.contains(&format!(
                    "Synchronous latency (us)</dt><dd>{synchronous}</dd>"
                )),
                "{label}"
            );
            assert!(
                entry.contains(&format!(
                    "Asynchronous latency (us)</dt><dd>{asynchronous}</dd>"
                )),
                "{label}"
            );
            assert_eq!(
                entry.contains("<tr><td>persist</td><td>ok</td><td>0</td></tr>"),
                matches!(label, "synchronous-only" | "synchronous-and-asynchronous")
            );
            assert_raw_round_trip(&report, &html);
        }
    }

    #[test]
    fn lifecycle_and_stage_percentiles_qualify_timeout_samples() {
        use serde_json::json;

        let mut value = serde_json::to_value(captured_report()).expect("captured fixture");
        let lifecycle = &mut value["write"]["conversations"][0]["memory_lifecycles"][0];
        lifecycle["synchronous_latency_us"] = json!(7);
        lifecycle["async_latency_us"] = json!(0);
        lifecycle["stages"] = json!([
            {"name": "validate", "status": "ok", "latency_us": 0},
            {"name": "embed", "status": "failed", "latency_us": 7},
            {"name": "reserve", "status": "timeout", "latency_us": 0},
            {"name": "persist", "status": "ok", "latency_us": 0},
            {"name": "extract", "status": "timeout", "latency_us": 0}
        ]);
        value["write"]["stage_latency"] = json!([
            {"stage": "embed", "samples": 3, "p50_us": 7, "p95_us": 10,
             "failure_count": 1, "timeout_count": 1},
            {"stage": "extract", "samples": 2, "p50_us": 0, "p95_us": 0,
             "failure_count": 0, "timeout_count": 2},
            {"stage": "persist", "samples": 1, "p50_us": 0, "p95_us": 0,
             "failure_count": 0, "timeout_count": 0}
        ]);
        let report = serde_json::from_value(value).expect("timeout timing fixture");
        let html = production_page(&report, "timeout-stage-timings");
        let entry = typed_entry(&html, "audit-conversation-0");
        for expected in [
            "Synchronous latency (us)</dt><dd>7 (sum of 3 captured stage timing record(s); 1 timed out)</dd>",
            "Asynchronous latency (us)</dt><dd>Unavailable (1 stage timing record(s) timed out)</dd>",
            "<tr><td>embed</td><td>failed</td><td>7</td></tr>",
            "<tr><td>validate</td><td>ok</td><td>0</td></tr>",
            "<tr><td>reserve</td><td>timeout</td><td>Unavailable (not recorded)</td></tr>",
            "<tr><td>extract</td><td>timeout</td><td>Unavailable (not recorded)</td></tr>",
        ] {
            assert!(entry.contains(expected), "{expected}");
        }
        for expected in [
            "<tr><td>embed</td><td>3</td><td>7 (includes timeout placeholders)</td><td>10 (includes timeout placeholders)</td><td>1</td><td>1</td></tr>",
            "<tr><td>extract</td><td>2</td><td>Unavailable (all samples timed out)</td><td>Unavailable (all samples timed out)</td><td>0</td><td>2</td></tr>",
            "<tr><td>persist</td><td>1</td><td>0</td><td>0</td><td>0</td><td>0</td></tr>",
        ] {
            assert!(html.contains(expected), "{expected}");
        }
        assert_raw_round_trip(&report, &html);
    }

    #[test]
    fn populated_evidence_labels_observed_zeros_and_renders_nested_records() {
        let report = captured_report();
        let html = production_page(&report, "captured");
        assert!(html.contains("0 (observed)"));
        let entry = typed_entry(&html, "audit-conversation-0");
        assert!(entry.contains("Conversation graph export</dt><dd>Complete</dd>"));
        assert!(entry.contains("Conversation-wide graph evidence</summary><p>Complete</p>"));
        assert!(entry.contains("Conversation graph export conversation:c0 · Observed rows: 1 entities, 0 statements, 0 relations"));
        assert!(html.contains("Captured graph · 1 entities"));
        assert!(html.contains("Captured query trace"));
        assert!(html.contains("Memory &lt;img src=x onerror=alert(1)&gt; &amp; details"));
        assert!(html.contains("&lt;script&gt;Entity&lt;/script&gt;"));
        assert!(html.contains("href=\"https://example.test/benchmark\""));
        assert!(!html.contains("<script>alert(1)</script>"));
        assert!(!html.contains("<img src=x"));
        assert!(!html.contains("src=\""));
        assert_raw_round_trip(&report, &html);
    }

    #[test]
    fn partial_capture_and_failed_extraction_are_not_rendered_as_success() {
        let report = partial_report();
        let html = production_page(&report, "partial");
        assert!(html.contains("Pipeline settled</dt><dd>false</dd>"));
        assert!(html.contains("0 (observed)"));
        assert!(html.contains("at least 2 (partial: 1/3 drop families observed)"));
        let entry = typed_entry(&html, "audit-conversation-0");
        assert!(entry.contains(
            "Conversation graph export</dt><dd>Incomplete (partial graph rows observed)</dd>"
        ));
        assert!(entry.contains("Conversation-wide graph evidence</summary><p>Incomplete (partial graph rows observed)</p>"));
        assert!(entry.contains("Conversation graph export conversation:c0 · Observed rows: 1 entities, 0 statements, 0 relations"));
        assert!(entry.contains(
            "Recorded graph export error</dt><dd>&lt;script&gt;capture failed&lt;/script&gt;</dd>"
        ));
        assert!(!html.contains("<script>capture failed</script>"));
        assert!(
            html.contains("Incomplete; the stream ended or could not reconcile all pending stages")
        );
        assert!(html.contains("<td>failed</td>"));
        assert_raw_round_trip(&report, &html);
    }

    #[test]
    fn conversation_export_distinguishes_absent_failed_and_completed_empty_capture() {
        use serde_json::json;

        let base = serde_json::to_value(captured_report()).expect("conversation fixture");
        let empty_rows = "Observed rows: 0 entities, 0 statements, 0 relations";
        for (label, attempted, complete, error, expected) in [
            (
                "absent-export",
                false,
                false,
                None,
                "Unavailable (no export evidence recorded)",
            ),
            (
                "failed-first-page",
                true,
                false,
                Some("<script>first page failed</script>"),
                "Incomplete (no graph rows observed)",
            ),
            ("complete-empty-export", true, true, None, "Complete"),
        ] {
            let mut value = base.clone();
            let conversation = &mut value["write"]["conversations"][0];
            conversation["extraction_capture_complete"] = json!(complete);
            conversation["extraction_capture_error"] = json!(error);
            if attempted {
                conversation["memory_extractions"][0]["graph"]["entities"] = json!([]);
            } else {
                conversation["memory_extractions"] = json!([]);
            }
            let report = serde_json::from_value(value).expect("export fixture");
            let html = production_page(&report, label);
            let entry = typed_entry(&html, "audit-conversation-0");
            assert!(entry.contains(&format!(
                "Conversation graph export</dt><dd>{expected}</dd>"
            )));
            assert!(entry.contains(&format!(
                "Conversation-wide graph evidence</summary><p>{expected}</p>"
            )));
            assert_eq!(entry.contains(empty_rows), complete, "{label}");
            assert_eq!(
                entry.contains("Conversation graph export conversation:c0"),
                complete,
                "{label}"
            );
            assert!(!entry.contains("Graph captured; it contains zero"));
            if error.is_some() {
                assert!(entry.contains("Recorded graph export error</dt><dd>&lt;script&gt;first page failed&lt;/script&gt;</dd>"));
                assert!(!html.contains("<script>first page failed</script>"));
            }
            assert_raw_round_trip(&report, &html);
        }
    }

    #[test]
    fn escaping_writer_preserves_utf8_split_across_calls_and_escapes_markup() {
        let input = "é😀&<>'\"";
        let bytes = input.as_bytes();
        let mut output = Vec::new();
        {
            let mut escaped = HtmlEscapingWriter::new(&mut output);
            escaped.write_all(&bytes[..1]).expect("first UTF-8 byte");
            escaped
                .write_all(&bytes[1..])
                .expect("remaining UTF-8 bytes");
            escaped.flush().expect("flush");
        }
        assert_eq!(
            String::from_utf8(output).expect("valid UTF-8"),
            "é😀&amp;&lt;&gt;&#39;&quot;"
        );
    }

    enum Failure {
        EarlyWrite,
        EscapedRawWrite,
        FinalFlush,
    }

    struct FailingWriter {
        failure: Failure,
        written: Vec<u8>,
    }

    impl FailingWriter {
        fn new(failure: Failure) -> Self {
            Self {
                failure,
                written: Vec::new(),
            }
        }
    }

    impl Write for FailingWriter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if matches!(self.failure, Failure::EarlyWrite) {
                return Err(io::Error::other("early write failure"));
            }
            if matches!(self.failure, Failure::EscapedRawWrite) && bytes == b"&quot;" {
                let raw_open = b"<code id=\"audit-raw-json\">";
                if let Some(start) = self
                    .written
                    .windows(raw_open.len())
                    .position(|w| w == raw_open)
                {
                    assert!(self.written[start + raw_open.len()..].starts_with(b"{"));
                    return Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "escaped raw write failure",
                    ));
                }
            }
            self.written.write(bytes)
        }

        fn flush(&mut self) -> io::Result<()> {
            assert!(matches!(self.failure, Failure::FinalFlush));
            assert!(self
                .written
                .ends_with(format!("{REPORT_FOOTER}{REPORT_CLOSE}").as_bytes()));
            Err(io::Error::other("final flush failure"))
        }
    }

    #[test]
    fn audit_writer_propagates_destination_write_errors() {
        let mut destination = FailingWriter::new(Failure::EarlyWrite);
        let error = write(&report(), &mut destination).expect_err("early write must fail");
        assert_eq!(error.to_string(), "early write failure");
        assert!(destination.written.is_empty());
    }

    #[test]
    fn complete_page_propagates_escaped_raw_write_errors() {
        let report = report();
        let mut destination = FailingWriter::new(Failure::EscapedRawWrite);
        let error = write_complete_page(&summary(&report), &report, &mut destination)
            .expect_err("escaped raw write must fail");
        assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
        assert_eq!(error.to_string(), "escaped raw write failure");
    }

    #[test]
    fn complete_page_propagates_final_buffered_flush_errors() {
        let report = report();
        let mut destination = BufWriter::new(FailingWriter::new(Failure::FinalFlush));
        let error = write_complete_page(&summary(&report), &report, &mut destination)
            .expect_err("final flush must fail");
        assert_eq!(error.to_string(), "final flush failure");
        assert!(destination.buffer().is_empty());
    }
}
