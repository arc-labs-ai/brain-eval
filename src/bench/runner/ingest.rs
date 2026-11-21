//! Phase 1: writing one conversation's sessions, and the result a question
//! carries when that write never happened.

use tracing::warn;

use super::progress::IncrementalTracker;
use super::provision::is_missing_llm_credential;
use crate::bench::core::instance::EvalInstance;
use crate::bench::core::outcome::{AnswerKind, QuestionResult, Verdict};
use crate::bench::report::run_report::QuestionRecord;
use crate::client::harness::BrainEvalHarness;
use brain_db_sdk::wire::types::{WaitMode, WireMemoryId};

/// The aggregate outcome of ingesting one conversation's sessions.
pub(super) struct IngestAggregate {
    latency_ms: u64,
    attempted: u64,
    deduplicated: u64,
    failed: bool,
    /// Ids of the fresh memories the substrate accepted — previously
    /// discarded after counting, now retained for the run report.
    stored_ids: Vec<WireMemoryId>,
    memory_lifecycles: Vec<crate::client::harness::MemoryWriteLifecycle>,
    completion_observation_incomplete: bool,
    /// Brain refuses all writes in this namespace until its LLM credential is
    /// registered, so the benchmark cannot produce a meaningful result.
    pub(super) missing_llm_credential: bool,
}

pub(super) async fn ingest_sessions(
    harness: &BrainEvalHarness,
    inst: &EvalInstance,
    wait: WaitMode,
) -> IngestAggregate {
    let mut total_latency_ms = 0u64;
    let mut attempted = 0u64;
    let mut deduplicated = 0u64;
    let mut failed = false;
    let mut stored_ids: Vec<WireMemoryId> = Vec::new();
    let mut memory_lifecycles = Vec::new();
    let mut completion_observation_incomplete = false;
    let mut missing_llm_credential = false;

    for session in &inst.sessions {
        match harness.ingest_with_wait(&session.turns, wait).await {
            Ok(out) => {
                total_latency_ms = total_latency_ms.saturating_add(out.latency_ms);
                attempted = attempted.saturating_add(out.attempted);
                stored_ids.extend(out.stored_ids);
                memory_lifecycles.extend(out.memory_lifecycles);
                completion_observation_incomplete |= out.completion_incomplete;
                deduplicated = deduplicated.saturating_add(out.deduplicated);
            }
            Err(e) => {
                warn!(
                    session = %session.session_id,
                    error = %e,
                    "session ingest failed",
                );
                failed = true;
                if is_missing_llm_credential(&e) {
                    missing_llm_credential = true;
                    break;
                }
            }
        }
    }

    IngestAggregate {
        latency_ms: total_latency_ms,
        attempted,
        deduplicated,
        failed,
        stored_ids,
        memory_lifecycles,
        completion_observation_incomplete,
        missing_llm_credential,
    }
}

/// Per-conversation write state threaded from ingest through to the
/// conversation ledger.
#[derive(Clone)]
pub(super) struct ConvWrite {
    pub(super) latency_ms: u64,
    pub(super) attempted: u64,
    pub(super) stored: u64,
    pub(super) deduplicated: u64,
    pub(super) ingest_failed: bool,
    pub(super) stored_ids: Vec<WireMemoryId>,
    pub(super) memory_lifecycles: Vec<crate::client::harness::MemoryWriteLifecycle>,
    pub(super) completion_observation_incomplete: bool,
}

impl ConvWrite {
    /// A read-only reconnect performed no write.
    pub(super) fn skipped() -> Self {
        Self {
            latency_ms: 0,
            attempted: 0,
            stored: 0,
            deduplicated: 0,
            ingest_failed: false,
            stored_ids: Vec::new(),
            memory_lifecycles: Vec::new(),
            completion_observation_incomplete: false,
        }
    }

    /// Build from an ingest aggregate.
    ///
    /// No drain field: the barrier used to run per conversation and its
    /// result was carried here, but it reads a SERVER-WIDE gauge, so the
    /// run now waits once after every ingest and records that single
    /// result directly on the report.
    pub(super) fn from_ingest(ingest: IngestAggregate) -> Self {
        #[allow(clippy::cast_possible_truncation)]
        let stored = ingest.stored_ids.len() as u64;
        Self {
            latency_ms: ingest.latency_ms,
            attempted: ingest.attempted,
            stored,
            deduplicated: ingest.deduplicated,
            ingest_failed: ingest.failed,
            stored_ids: ingest.stored_ids,
            memory_lifecycles: ingest.memory_lifecycles,
            completion_observation_incomplete: ingest.completion_observation_incomplete,
        }
    }
}

pub(super) fn failed_question_result(
    inst: &EvalInstance,
    reason: String,
    ingest_failed: bool,
) -> QuestionResult {
    QuestionResult {
        question_id: inst.question_id.clone(),
        question_type: inst.question_type,
        dataset_category: inst.dataset_category.clone(),
        question: inst.question.clone(),
        ground_truth: inst.answer.clone(),
        system_answer: String::new(),
        answer_kind: AnswerKind::Error,
        verdict: Verdict::Incorrect,
        score: 0.0,
        write_latency_ms: 0,
        read_latency_ms: 0,
        tokens_write: 0,
        tokens_read: 0,
        // This question failed before any answer was composed, so there is
        // nothing to have spent — but nothing measured either.
        synth_tokens: None,
        memories_retrieved: 0,
        retrieved_memory_contents: Vec::new(),
        judge_reasoning: reason,
        context_supported: None,
        context_support_reasoning: String::new(),
        ingestion_failed: ingest_failed,
        retrieval_failed: !ingest_failed,
        write_attempted: 0,
        write_stored: 0,
        write_deduplicated: 0,
    }
}

/// The record shape for a question that never produced a reading — the
/// same empty-trace form `record_failed` writes, hoisted so the concurrent
/// read-back phase can build one without touching shared accumulators.
pub(super) fn failed_record(r: QuestionResult) -> QuestionRecord {
    QuestionRecord {
        result: r,
        retrieved: Vec::new(),
        fail_stage: None,
        plan_trace: None,
    }
}

pub(super) fn record_failed(
    tracker: &mut IncrementalTracker,
    results: &mut Vec<QuestionResult>,
    records: &mut Vec<QuestionRecord>,
    r: QuestionResult,
) {
    tracker.record(&r);
    records.push(QuestionRecord {
        result: r.clone(),
        retrieved: Vec::new(),
        fail_stage: None,
        plan_trace: None,
    });
    results.push(r);
}
