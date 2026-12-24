//! The WRITE half of the probe: one controlled ENCODE checked stage by stage.

use brain_db_sdk::wire::types::{StageKind, WaitMode};

use crate::client::harness::StageOutcome;

use crate::client::harness::{BrainEvalHarness, MemoryWriteLifecycle};
use crate::client::turn::TurnRecord;
use crate::engine::capture_conversation_graph;
use crate::report::run_report::MemoryGraph;

use super::render::{contains_token, plural, render_rows, token_in, StageRow};
use super::{
    ProbeError, EXPECT_EMPLOYER, EXPECT_SUBJECT_TOKEN, EXTRACTION_POLL_ATTEMPTS,
    EXTRACTION_POLL_INTERVAL, WRITE_SUBJECT, WRITE_TEXT,
};

pub async fn probe_write(harness: &BrainEvalHarness) -> Result<bool, ProbeError> {
    println!("═══════════════════ WRITE ═══════════════════");
    println!("  text : \"{WRITE_TEXT}\"");
    println!();

    // Ack mode with the stage-completion stream open across the write: the
    // model-backed stages run *after* the ack, so their outcomes exist
    // nowhere else on the wire. `ingest_with_wait` opens the subscription,
    // issues the ENCODE and blocks until every stage the write declared has
    // reported.
    let outcome = harness
        .ingest_with_wait(
            &[TurnRecord {
                session_id: 0,
                role: "user".to_string(),
                content: WRITE_TEXT.to_string(),
                source_context: None,
            }],
            WaitMode::Ack,
        )
        .await?;
    let life = outcome
        .memory_lifecycles
        .first()
        .expect("invariant: one user turn yields one write lifecycle");
    let memory_id = life.memory_id;
    println!("  memory_id = {memory_id}   (grep the stage journal by this id)");
    println!();

    let mut rows: Vec<StageRow> = Vec::new();

    // S1–S3b are confirmed by the synchronous encode ack: the write path
    // does not return until the WAL record is fsynced (WAL-before-ack) and
    // the memory row / arena slot / HNSW point are live.
    rows.push(StageRow::pass(
        "S1 embed",
        "text → embedding vector",
        "vector produced (ack returned)",
    ));
    rows.push(StageRow::check(
        "S2 WAL",
        "record fsynced before ack",
        format!("lsn = {} (ack ⇒ durable)", life.lsn),
        life.lsn > 0,
    ));
    let was_deduplicated = outcome.deduplicated > 0;
    rows.push(StageRow::check(
        "S3 persist",
        "arena + redb + memory HNSW live, fresh write (not dedup)",
        format!("memory_id = {memory_id}, was_deduplicated = {was_deduplicated}"),
        memory_id != 0 && !was_deduplicated,
    ));
    rows.push(StageRow::check(
        "S3b enqueue",
        "extractor stage queued for async processing",
        format!("pending_stages = {:?}", life.pending_stages),
        !life.pending_stages.is_empty(),
    ));

    // S4–S9 are asynchronous. Poll the space's typed graph.
    println!("  waiting for the extractor stage (S4–S9) to settle …");
    let graph = poll_graph(harness).await?;
    println!();

    let entity_names: Vec<&str> = graph.entities.iter().map(|e| e.name.as_str()).collect();
    let has_subject = contains_token(&entity_names, EXPECT_SUBJECT_TOKEN);
    let has_employer = contains_token(&entity_names, EXPECT_EMPLOYER);

    let (extractor_got, extractor_ok) = stage_completion(life, StageKind::Extractor);
    rows.push(StageRow::check(
        "S4b extractor",
        "the extractor stage runs and reports Ok (see journal stage=S5_extract)",
        extractor_got,
        extractor_ok,
    ));
    rows.push(StageRow::check(
        "S5–S7 extract",
        format!("entities include \"{WRITE_SUBJECT}\" and \"Acme Corporation\""),
        if entity_names.is_empty() {
            "no entities extracted".to_string()
        } else {
            format!("entities = {entity_names:?}")
        },
        has_subject && has_employer,
    ));
    rows.push(StageRow::check(
        "S8 resolve",
        "each surface resolved/created to an entity (tier in journal stage=S8_resolve)",
        format!(
            "{} entit{} resolved",
            graph.entities.len(),
            plural(graph.entities.len())
        ),
        !graph.entities.is_empty(),
    ));

    // S9 apply — the relation/statement that links subject → employer.
    let link = employment_link(&graph);
    rows.push(StageRow::check(
        "S9 apply",
        format!("a statement/relation links \"{WRITE_SUBJECT}\" → \"Acme Corporation\""),
        describe_graph_facts(&graph),
        link,
    ));

    render_rows(&rows);

    // A successful write is durable, completed extraction, and applied the fact.
    let write_ok =
        life.lsn > 0 && memory_id != 0 && extractor_ok && has_subject && has_employer && link;
    Ok(write_ok)
}

/// What the completion stream said about one stage of this write.
///
/// Three outcomes an operator must be able to tell apart. A stage the write
/// never declared is the dangerous one: nothing is outstanding and nothing
/// failed, so it reads as success unless it is named — which is how the old
/// hardcoded `S4 HyPE` pass reported a HyPE stage that had not run. A stage
/// declared whose completion never arrived is a stall. A stage that reported
/// anything but `Ok` ran and did not succeed.
pub fn stage_completion(life: &MemoryWriteLifecycle, stage: StageKind) -> (String, bool) {
    if !life.pending_stages.contains(&stage) {
        return (
            format!(
                "the write declared no {stage:?} stage (declared {:?}) — \
                 a namespace with no registered LLM credential enqueues neither",
                life.pending_stages
            ),
            false,
        );
    }
    match life
        .observed_completions
        .iter()
        .find(|completion| completion.stage_kind == stage)
    {
        None => (
            format!("{stage:?} was declared but no completion arrived"),
            false,
        ),
        Some(completion) => (
            format!("outcome = {:?}", completion.outcome),
            matches!(completion.outcome, StageOutcome::Ok),
        ),
    }
}

/// Export the typed graph of the harness's exact space.
pub async fn export_graph(harness: &BrainEvalHarness) -> Result<MemoryGraph, ProbeError> {
    let capture = capture_conversation_graph(harness).await;
    let complete = capture.is_complete();
    let (graph, error) = capture.into_graph_and_error();
    if !complete {
        return Err(ProbeError::GraphCapture(error.unwrap_or_else(|| {
            "space export ended before cursor exhaustion".to_owned()
        })));
    }
    Ok(graph)
}

/// Poll until the space publishes a statement or relation, or the budget ends.
async fn poll_graph(harness: &BrainEvalHarness) -> Result<MemoryGraph, ProbeError> {
    for attempt in 1..EXTRACTION_POLL_ATTEMPTS {
        let graph = export_graph(harness).await?;
        if !graph.statements.is_empty() || !graph.relations.is_empty() {
            println!("  extraction visible after poll {attempt}");
            return Ok(graph);
        }
        tokio::time::sleep(EXTRACTION_POLL_INTERVAL).await;
    }
    export_graph(harness).await
}

/// True iff some statement or relation joins the subject to the employer.
pub fn employment_link(graph: &MemoryGraph) -> bool {
    let stmt_link = graph.statements.iter().any(|s| {
        let subject = s.subject.as_str();
        let object = s.object.as_str();
        token_in(subject, EXPECT_SUBJECT_TOKEN) && token_in(object, EXPECT_EMPLOYER)
    });
    let rel_link = graph.relations.iter().any(|r| {
        let from = r.subject.as_str();
        let to = r.object.as_str();
        (token_in(from, EXPECT_SUBJECT_TOKEN) && token_in(to, EXPECT_EMPLOYER))
            || (token_in(from, EXPECT_EMPLOYER) && token_in(to, EXPECT_SUBJECT_TOKEN))
    });
    stmt_link || rel_link
}

/// Render the extracted statements + relations as a compact "got" string.
pub fn describe_graph_facts(graph: &MemoryGraph) -> String {
    if graph.statements.is_empty() && graph.relations.is_empty() {
        return "no statements or relations".to_string();
    }
    let mut parts: Vec<String> = Vec::new();
    for s in &graph.statements {
        let subject = s.subject.as_str();
        let confidence = s
            .confidence
            .map(|confidence| format!(" (conf {confidence:.2})"))
            .unwrap_or_default();
        parts.push(format!(
            "stmt[{subject}]: {subject} --{}--> {}{confidence}",
            s.predicate,
            s.object.as_str(),
        ));
    }
    for r in &graph.relations {
        parts.push(format!(
            "rel: {} --{}--> {}",
            r.subject.as_str(),
            r.predicate,
            r.object.as_str()
        ));
    }
    parts.join("; ")
}
