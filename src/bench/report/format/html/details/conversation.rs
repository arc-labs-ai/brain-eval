//! One conversation's write record, its graph export and per-memory lifecycles.

use std::io::{self, Write};

use super::graph::write_graph_rows;
use super::markup::{field, field_with, optional, text, write_list};
use super::timing::ingest_latency;
use crate::bench::report::run_report::{
    ConversationWrite, MemoryLifecycle, MemoryLifecycleStage, RunMode,
};

pub fn write_conversation<W: Write>(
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
