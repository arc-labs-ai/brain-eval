//! `brain-eval diag probe` — one write, one read, every stage.
//!
//! This is the diagnostic sibling of the dataset benchmarks. Instead of
//! grading hundreds of questions, it drives a **single controlled ENCODE
//! and a single controlled RECALL/QUERY** and prints, stage by stage,
//! *what we wanted* versus *what we got*. It exists to answer one
//! question before a full eval run: is the pipeline behaving correctly,
//! end to end, with the operator's real LLM key?
//!
//! ## What it observes, and from where
//!
//! The probe is a wire client, so it sees the wire-observable half of
//! each stage directly (Option A). The deep per-stage internals are
//! emitted by the server as a **stage journal** on the `brain_debug::stage`
//! tracing target, keyed by `memory_id`. Brain does NOT consult `RUST_LOG`
//! — the one log knob is the config `[monitoring.logging] level`, overridden
//! at runtime by the `BRAIN_LOG` env var. Boot the server with
//! `BRAIN_LOG=info,brain_debug=debug,brain_ops::write_trace=debug,brain_planner::executor=debug`
//! and the two views line up: the probe prints the wire "got"; the server
//! log carries the intermediate detail (embed dims,
//! per-tier extraction proposals, resolver verdict+tier, rerank reordering).
//!
//! The probe prints the `memory_id` so you can `grep` the journal:
//! `docker logs <container> 2>&1 | grep brain_debug::stage | grep <memory_id>`.
//!
//! ## The controlled pair
//!
//! A single relational fact whose entities and relation are unambiguous,
//! so every extraction/resolution stage has a known-correct target — and
//! a question answerable only from that fact.

use std::net::SocketAddr;
use std::time::Duration;

use brain_db_sdk::wire::types::{
    MemoryResult, RecallTrace, RecallTraceLaneBudget, StageKind, StageOutcome, WaitMode,
};
use brain_db_sdk::CallOptions;
use brain_db_sdk::RecallBuilder;

use crate::bench::core::outcome::AnswerKind;
use crate::bench::report::run_report::MemoryGraph;
use crate::bench::runner::capture_conversation_graph;
use crate::client::auth::KeyMinter;
use crate::client::harness::{answer_kind, BrainEvalHarness, HarnessError, MemoryWriteLifecycle};
use crate::client::turn::TurnRecord;

pub mod staged;

/// The controlled write. One relational fact: two entities (`Alice
/// Johnson`, `Acme Corporation`) joined by an employment relation, plus a
/// role attribute. Every extraction/resolution stage has a known target.
const WRITE_TEXT: &str = "Alice Johnson works at Acme Corporation as a staff software engineer.";

/// The subject we pin read-back and recall on.
const WRITE_SUBJECT: &str = "Alice Johnson";

/// The employer name — the token that proves both the write's relation
/// landed and the read surfaced it.
const EXPECT_EMPLOYER: &str = "acme";

/// The person name — proves the subject entity was extracted.
const EXPECT_SUBJECT_TOKEN: &str = "alice";

/// The controlled read. Answerable only from `WRITE_TEXT`.
const READ_QUESTION: &str = "Where does Alice Johnson work?";

/// How long to wait for the asynchronous extractor stage to settle before
/// giving up on read-back. Extraction is LLM-bound on a CPU-only dev box,
/// so this is generous.
const EXTRACTION_POLL_ATTEMPTS: u32 = 40;
const EXTRACTION_POLL_INTERVAL: Duration = Duration::from_secs(3);

/// Errors surfaced by the probe.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ProbeError {
    /// Conversation graph export did not complete.
    #[error("graph export: {0}")]
    GraphCapture(String),
    /// Connecting / minting a key / closing failed.
    #[error("harness: {0}")]
    Harness(#[from] HarnessError),
    /// An op over the wire failed.
    #[error("sdk: {0}")]
    Sdk(#[from] brain_db_sdk::BrainError),
    /// The staged probe could not configure its judge before starting benchmark work.
    #[error("judge configuration: {0}")]
    JudgeConfiguration(#[source] crate::llm::LlmClientConfigError),
    /// Loading the benchmark's instances failed (staged runs only).
    #[error("load: {0}")]
    Load(String),
    /// The pre-read write-drain barrier gave up without the pipeline
    /// settling (staged runs only).
    ///
    /// A probe's whole output is a per-stage "want vs got", and a read taken
    /// past a still-draining pipeline produces one that looks identical to a
    /// real one. So this is an error rather than a line in the report.
    #[error("write drain: {0}")]
    Drain(#[from] crate::client::drain::DrainNotSettled),
}

/// Run the probe against a live server. Returns `true` iff both the write
/// and the read succeeded. Auth is minted from the environment exactly
/// like the dataset benchmarks (`BRAIN_EVAL_ADMIN_SECRET` / `_ADMIN_PORT`
/// / `_NAMESPACE`).
pub async fn run_probe(minter: &KeyMinter, endpoint: SocketAddr) -> Result<bool, ProbeError> {
    println!("brain-eval :: probe — one write, one read, every stage");
    println!("  endpoint : {endpoint}");
    println!("  journal  : boot the server with BRAIN_LOG=info,brain_debug=debug,\\");
    println!("             brain_ops::write_trace=debug,brain_planner::executor=debug");
    println!("             then grep 'brain_debug::stage' in the server log for per-stage detail.");
    println!();

    let harness =
        BrainEvalHarness::connect_minted(minter, endpoint, *uuid::Uuid::new_v4().as_bytes())
            .await?;
    harness.create_space().await?;
    let write_ok = probe_write(&harness).await?;
    let read_ok = probe_read(&harness).await?;
    harness.close().await?;

    println!();
    println!(
        "probe verdict :: WRITE {}   READ {}",
        verdict_word(write_ok),
        verdict_word(read_ok),
    );
    Ok(write_ok && read_ok)
}

// ===========================================================================
// WRITE
// ===========================================================================

async fn probe_write(harness: &BrainEvalHarness) -> Result<bool, ProbeError> {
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
fn stage_completion(life: &MemoryWriteLifecycle, stage: StageKind) -> (String, bool) {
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
async fn export_graph(harness: &BrainEvalHarness) -> Result<MemoryGraph, ProbeError> {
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
fn employment_link(graph: &MemoryGraph) -> bool {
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
fn describe_graph_facts(graph: &MemoryGraph) -> String {
    if graph.statements.is_empty() && graph.relations.is_empty() {
        return "no statements or relations".to_string();
    }
    let mut parts: Vec<String> = Vec::new();
    for s in &graph.statements {
        let subject = s.subject.as_str();
        parts.push(format!(
            "stmt[{subject}]: {subject} --{}--> {} (conf {:.2})",
            s.predicate,
            s.object.as_str(),
            s.confidence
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

// ===========================================================================
// READ
// ===========================================================================

async fn probe_read(harness: &BrainEvalHarness) -> Result<bool, ProbeError> {
    println!();
    println!("═══════════════════ READ ═══════════════════");
    println!("  question : \"{READ_QUESTION}\"");
    println!();

    let mut rows: Vec<StageRow> = Vec::new();

    let request = RecallBuilder::new(READ_QUESTION)
        .subject(WRITE_SUBJECT)
        .include_text(true)
        .max_results(10)
        .trace(true)
        .build();
    let frames = harness
        .client()
        .recall_frames(&request, &CallOptions::default())
        .await?
        .value;
    let final_frame = frames
        .last()
        .ok_or_else(|| brain_db_sdk::BrainError::Protocol("RECALL returned no frames".into()))?;
    render_recall_trace(final_frame.trace.as_deref());
    for memory in frames.iter().flat_map(|frame| &frame.memories) {
        render_memory_times(memory);
    }
    let memory_count = frames.iter().map(|frame| frame.memories.len()).sum();
    let shape = final_frame.shape;
    let found = frames
        .iter()
        .flat_map(|frame| &frame.memories)
        .any(|memory| {
            token_in(&memory.text, EXPECT_EMPLOYER)
                || memory
                    .matched_statements
                    .iter()
                    .any(|statement| token_in(&statement.text, EXPECT_EMPLOYER))
        });
    rows.push(StageRow::check(
        "R8 shape",
        format!("router surfaces the employer (\"{EXPECT_EMPLOYER}\")"),
        format!(
            "answer_kind = {}, {} memor{} returned, employer_present = {found}",
            answer_kind_name(answer_kind(shape, memory_count)),
            memory_count,
            plural(memory_count),
        ),
        found,
    ));

    render_rows(&rows);

    println!();
    Ok(found)
}

fn render_memory_times(memory: &MemoryResult) {
    #[derive(serde::Serialize)]
    struct Times<'a, CreatedAt, PromotedAssertion> {
        created_at: Option<&'a CreatedAt>,
        ingested_at: u64,
        promoted_assertion: Option<&'a PromotedAssertion>,
    }

    let times = Times {
        created_at: memory.created_at.as_ref(),
        ingested_at: memory.ingested_at,
        promoted_assertion: memory.promoted_assertion.as_ref(),
    };
    match serde_json::to_string(&times) {
        Ok(times) => println!("  memory_id = {}  {times}", memory.memory_id),
        Err(error) => println!("  memory_id = {}  time display: {error}", memory.memory_id),
    }
}

fn render_recall_trace(trace: Option<&RecallTrace>) {
    let Some(trace) = trace else {
        println!("  structured RECALL trace unavailable");
        return;
    };
    println!(
        "  RECALL trace: {:.2} ms, {} statement-sourced promotions",
        trace.total_latency_ms,
        trace.assembly.statement_sourced.len()
    );
    for retriever in &trace.retrievers {
        println!(
            "    {:?}: {} candidates",
            retriever.name, retriever.candidate_count
        );
    }
    if let Some(lanes) = trace
        .diagnostics
        .multihop
        .as_ref()
        .and_then(|multihop| multihop.lanes.as_ref())
    {
        for line in lane_budget_lines(&lanes.rows) {
            println!("    {line}");
        }
    }
    println!(
        "    filter survivors: {} → {}",
        trace.filter_chain.before, trace.filter_chain.after_limit
    );
}

/// One line per multihop lane budget row, named by the lane's wire name
/// (`hype` is the answered-question lane) and its statement bucket.
fn lane_budget_lines(rows: &[RecallTraceLaneBudget]) -> Vec<String> {
    rows.iter()
        .map(|row| {
            let mut line = format!("lane {}", wire_name(&row.lane));
            if let Some(bucket) = &row.statement_bucket {
                line.push_str(&format!(" [{}]", wire_name(bucket)));
            }
            line.push_str(&format!(
                ": {} {}/{}",
                wire_name(&row.work),
                row.consumed,
                row.ceiling
            ));
            if let Some(stop) = &row.first_stop {
                line.push_str(&format!(", stopped by {}", wire_name(stop)));
            }
            line
        })
        .collect()
}

/// The snake_case wire name of a unit trace enum value.
fn wire_name(value: &impl serde::Serialize) -> String {
    match serde_json::to_value(value) {
        Ok(serde_json::Value::String(name)) => name,
        Ok(other) => other.to_string(),
        Err(error) => format!("<{error}>"),
    }
}

// ===========================================================================
// Rendering + small helpers
// ===========================================================================

/// One checked stage and its observed outcome.
struct StageRow {
    stage: String,
    want: String,
    got: String,
    verdict: bool,
}

impl StageRow {
    fn check(stage: impl Into<String>, want: impl Into<String>, got: String, ok: bool) -> Self {
        Self {
            stage: stage.into(),
            want: want.into(),
            got,
            verdict: ok,
        }
    }

    fn pass(stage: impl Into<String>, want: impl Into<String>, got: impl Into<String>) -> Self {
        Self {
            stage: stage.into(),
            want: want.into(),
            got: got.into(),
            verdict: true,
        }
    }
}

fn render_rows(rows: &[StageRow]) {
    for r in rows {
        let mark = if r.verdict { "✓" } else { "✗" };
        println!("  [{mark}] {:<14} want: {}", r.stage, r.want);
        println!("               got : {}", r.got);
    }
}

/// Case-insensitive substring test.
fn token_in(haystack: &str, token: &str) -> bool {
    haystack.to_ascii_lowercase().contains(token)
}

/// True iff any string in `names` contains `token` (case-insensitive).
fn contains_token(names: &[&str], token: &str) -> bool {
    names.iter().any(|n| token_in(n, token))
}

fn answer_kind_name(kind: AnswerKind) -> &'static str {
    match kind {
        AnswerKind::Single => "Single",
        AnswerKind::Many => "Many",
        AnswerKind::None => "None",
        AnswerKind::Error => "Error",
    }
}

fn verdict_word(ok: bool) -> &'static str {
    if ok {
        "PASS"
    } else {
        "FAIL"
    }
}

fn plural(n: usize) -> &'static str {
    if n == 1 {
        "y"
    } else {
        "ies"
    }
}

#[cfg(test)]
mod stage_completion_tests {
    use super::{stage_completion, StageKind, StageOutcome};
    use crate::client::harness::{MemoryStageCompletion, MemoryWriteLifecycle};

    fn write(
        declared: &[StageKind],
        observed: &[(StageKind, StageOutcome)],
    ) -> MemoryWriteLifecycle {
        MemoryWriteLifecycle {
            memory_id: 0xa1,
            lsn: 1,
            text_sha256: String::new(),
            issued_at_unix_nanos: 0,
            returned_at_unix_nanos: 0,
            pending_stages: declared.to_vec(),
            total_latency_us: None,
            stages: Vec::new(),
            journal: Vec::new(),
            observed_completions: observed
                .iter()
                .map(|(stage_kind, outcome)| MemoryStageCompletion {
                    stage_kind: *stage_kind,
                    outcome: *outcome,
                    observed_at_unix_nanos: 1,
                })
                .collect(),
        }
    }

    #[test]
    fn a_stage_that_reported_ok_passes() {
        let life = write(
            &[StageKind::Extractor],
            &[(StageKind::Extractor, StageOutcome::Ok)],
        );
        let (got, ok) = stage_completion(&life, StageKind::Extractor);
        assert!(ok, "{got}");
        assert!(got.contains("Ok"), "{got}");
    }

    /// An undeclared extraction stage fails the probe.
    #[test]
    fn a_stage_the_write_never_declared_fails_and_names_the_credential() {
        let life = write(
            &[StageKind::AutoEdge],
            &[(StageKind::AutoEdge, StageOutcome::Ok)],
        );
        let (got, ok) = stage_completion(&life, StageKind::Extractor);
        assert!(!ok, "an undeclared extractor passed: {got}");
        assert!(got.contains("declared no"), "{got}");
        assert!(got.contains("LLM credential"), "{got}");
    }

    /// A stall and a failure are different diagnoses and must read
    /// differently.
    #[test]
    fn a_declared_stage_with_no_completion_is_distinct_from_one_that_failed() {
        let stalled = write(&[StageKind::Extractor], &[]);
        let (got, ok) = stage_completion(&stalled, StageKind::Extractor);
        assert!(!ok, "{got}");
        assert!(got.contains("no completion arrived"), "{got}");

        let failed = write(
            &[StageKind::Extractor],
            &[(StageKind::Extractor, StageOutcome::Failed)],
        );
        let (got, ok) = stage_completion(&failed, StageKind::Extractor);
        assert!(!ok, "{got}");
        assert!(got.contains("Failed"), "{got}");
    }

    /// `Empty` is the server saying the stage ran and produced nothing. It
    /// fails the probe when the extractor proposed nothing.
    #[test]
    fn an_empty_outcome_is_not_a_pass() {
        let life = write(
            &[StageKind::Extractor],
            &[(StageKind::Extractor, StageOutcome::Empty)],
        );
        let (got, ok) = stage_completion(&life, StageKind::Extractor);
        assert!(!ok, "an Empty outcome passed: {got}");
        assert!(got.contains("Empty"), "{got}");
    }
}

#[cfg(test)]
mod tests {
    use brain_db_sdk::wire::types::{
        AnswerShapeWire, EnrichedEntity, EnrichedRelation, EnrichedStatement, RecallTraceLane,
        RecallTraceStatementBucket, RecallTraceStop, RecallTraceWork, TraceModality, TracePolarity,
    };

    use super::*;
    use crate::client::harness::RecallOutcome;

    fn graph(from: Option<&str>, to: Option<&str>) -> MemoryGraph {
        MemoryGraph::from_wire(&brain_db_sdk::wire::types::GraphEnrichment {
            entities: vec![EnrichedEntity {
                id: [1; 16],
                name: from.map(str::to_owned),
                type_qname: "brain:Person".to_owned(),
            }],
            statements: vec![EnrichedStatement {
                id: [2; 16],
                subject_name: from.map(str::to_owned),
                predicate: "worksAt".to_owned(),
                object_label: to.map(str::to_owned),
                object_entity_id: Some([3; 16]),
                confidence: 0.5,
                event_at_unix_nanos: None,
                polarity: brain_db_sdk::wire::types::Polarity::Positive,
            }],
            relations: vec![EnrichedRelation {
                from_name: from.map(str::to_owned),
                predicate: "employedBy".to_owned(),
                to_name: to.map(str::to_owned),
                polarity: TracePolarity::Affirmed,
                modality: TraceModality::Actual,
            }],
        })
    }

    #[test]
    fn sdk_optional_graph_absent_labels_render_without_inventing_an_employment_link() {
        for (from, to) in [(None, None), (Some("Alice"), None), (None, Some("Acme"))] {
            let graph = graph(from, to);
            assert!(!employment_link(&graph));
            let rendered = describe_graph_facts(&graph);
            assert!(rendered.contains("worksAt"));
            assert!(rendered.contains("employedBy"));
            assert!(!rendered.contains("None"));
            assert!(!rendered.contains("Some("));
        }
    }

    #[test]
    fn sdk_optional_graph_readable_labels_still_prove_the_employment_link() {
        let graph = graph(Some("Alice Johnson"), Some("Acme Corporation"));
        assert!(employment_link(&graph));
        let rendered = describe_graph_facts(&graph);
        assert!(rendered.contains("Alice Johnson --worksAt--> Acme Corporation"));
        assert!(rendered.contains("Alice Johnson --employedBy--> Acme Corporation"));
    }

    #[test]
    fn the_answered_question_lane_is_reported_under_its_own_name() {
        let row = |lane, bucket, consumed, first_stop| RecallTraceLaneBudget {
            lane,
            statement_bucket: bucket,
            backend: None,
            lexical_fallback: None,
            work: RecallTraceWork::Candidates,
            ceiling: 250,
            consumed,
            first_stop,
        };
        let lines = lane_budget_lines(&[
            row(
                RecallTraceLane::StatementVector,
                Some(RecallTraceStatementBucket::Facts),
                3,
                None,
            ),
            row(
                RecallTraceLane::Hype,
                Some(RecallTraceStatementBucket::GeneratedQuestions),
                250,
                Some(RecallTraceStop::CandidateLimit),
            ),
        ]);
        assert_eq!(
            lines,
            [
                "lane statement_vector [facts]: candidates 3/250",
                "lane hype [generated_questions]: candidates 250/250, stopped by candidate_limit",
            ]
        );
    }

    #[test]
    fn sdk_optional_graph_answer_display_uses_the_harness_shape_owner() {
        for (shape, expected) in [
            (AnswerShapeWire::Singular, "Single"),
            (AnswerShapeWire::Scalar, "Single"),
            (AnswerShapeWire::Set, "Many"),
            (AnswerShapeWire::Contested, "Many"),
            (AnswerShapeWire::Empty, "None"),
            (AnswerShapeWire::Passages, "None"),
        ] {
            let outcome = RecallOutcome {
                shape,
                memories: Vec::new(),
                premise: None,
                latency_ms: 0,
            };
            assert_eq!(answer_kind_name(outcome.answer_kind()), expected);
            assert_eq!(answer_kind_name(answer_kind(shape, 0)), expected);
        }
        assert_eq!(
            answer_kind_name(answer_kind(AnswerShapeWire::Passages, 1)),
            "Single"
        );
        assert_eq!(
            answer_kind_name(answer_kind(AnswerShapeWire::Passages, 2)),
            "Many"
        );
        assert_eq!(
            answer_kind_name(answer_kind(AnswerShapeWire::Empty, 2)),
            "None"
        );
    }
}
