//! Phase 1: writing one conversation's sessions, and the result a question
//! carries when that write never happened.

use tracing::warn;

use super::provision::is_missing_llm_credential;
use crate::bench::core::instance::EvalInstance;
use crate::bench::core::outcome::{AnswerKind, QuestionResult, Verdict};
use crate::bench::report::run_report::QuestionRecord;
use crate::client::drain::{merge_declared_stages, DeclaredStageLedger};
use crate::client::harness::BrainEvalHarness;
use brain_db_sdk::wire::types::{WaitMode, WireMemoryId};

/// The aggregate outcome of ingesting one conversation's sessions.
pub struct IngestAggregate {
    latency_ms: u64,
    attempted: u64,
    deduplicated: u64,
    failed: bool,
    /// Ids of the fresh memories the substrate accepted — previously
    /// discarded after counting, now retained for the run report.
    stored_ids: Vec<WireMemoryId>,
    memory_lifecycles: Vec<crate::client::harness::MemoryWriteLifecycle>,
    completion_observation_incomplete: bool,
    /// What this conversation's writes declared outstanding and how much of
    /// it the completion stream reported. `None` when any session wrote with
    /// no subscription open, which is an absence of evidence rather than
    /// evidence of outstanding work.
    declared_stages: Option<DeclaredStageLedger>,
    /// Brain refuses all writes in this namespace until its LLM credential is
    /// registered, so the benchmark cannot produce a meaningful result.
    missing_llm_credential: bool,
}

impl IngestAggregate {
    /// Whether the namespace credential refusal prevented a meaningful run.
    pub fn missing_llm_credential(&self) -> bool {
        self.missing_llm_credential
    }
}

pub async fn ingest_sessions(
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
    let mut declared_stages = Some(DeclaredStageLedger::default());
    let mut missing_llm_credential = false;

    for session in inst.sessions.iter() {
        match harness.ingest_with_wait(&session.turns, wait).await {
            Ok(out) => {
                total_latency_ms = total_latency_ms.saturating_add(out.latency_ms);
                attempted = attempted.saturating_add(out.attempted);
                declared_stages =
                    merge_declared_stages(declared_stages, out.declared_stage_ledger());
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
        declared_stages,
        missing_llm_credential,
    }
}

/// Per-conversation write state threaded from ingest through to the
/// conversation ledger.
#[derive(Clone)]
pub struct ConvWrite {
    latency_ms: u64,
    attempted: u64,
    stored: u64,
    deduplicated: u64,
    ingest_failed: bool,
    stored_ids: Vec<WireMemoryId>,
    memory_lifecycles: Vec<crate::client::harness::MemoryWriteLifecycle>,
    completion_observation_incomplete: bool,
    /// Declared-stage evidence for the write-drain barrier, or `None` when a
    /// session wrote with no subscription open.
    declared_stages: Option<DeclaredStageLedger>,
}

impl ConvWrite {
    /// Total elapsed write time for this conversation.
    pub fn latency_ms(&self) -> u64 {
        self.latency_ms
    }
    /// Number of writes attempted.
    pub fn attempted(&self) -> u64 {
        self.attempted
    }
    /// Number of freshly stored memory IDs.
    pub fn stored(&self) -> u64 {
        self.stored
    }
    /// Number of duplicate writes acknowledged by the server.
    pub fn deduplicated(&self) -> u64 {
        self.deduplicated
    }
    /// Whether any session failed to ingest.
    pub fn ingest_failed(&self) -> bool {
        self.ingest_failed
    }
    /// Fresh IDs accepted by this conversation, without copying them.
    pub fn stored_ids(&self) -> &[WireMemoryId] {
        &self.stored_ids
    }
    /// Per-memory write evidence, without copying it.
    pub fn memory_lifecycles(&self) -> &[crate::client::harness::MemoryWriteLifecycle] {
        &self.memory_lifecycles
    }
    /// Whether any session lacked complete stage observation.
    pub fn completion_observation_incomplete(&self) -> bool {
        self.completion_observation_incomplete
    }
    /// Transfer the optional stage knowledge once to the report barrier.
    pub fn take_declared_stages(&mut self) -> Option<DeclaredStageLedger> {
        self.declared_stages.take()
    }

    /// Replay into the lifecycle evidence used by the report and rebuild its ledger.
    pub async fn record_stage_replay(
        &mut self,
        harness: &BrainEvalHarness,
        previous: DeclaredStageLedger,
        deadline: tokio::time::Instant,
    ) -> DeclaredStageLedger {
        if previous.unreported == 0 {
            return previous;
        }
        let replay = harness
            .replay_stage_completions(&mut self.memory_lifecycles, deadline)
            .await;
        let ledger = replay.reconcile(
            &self.memory_lifecycles,
            self.completion_observation_incomplete,
        );
        self.completion_observation_incomplete = ledger.observation_incomplete;
        ledger
    }

    /// A read-only reconnect performed no write.
    ///
    /// Its ledger is empty rather than absent: a conversation that wrote
    /// nothing declared nothing and missed nothing, so it must not erase
    /// the event evidence the conversations that did write produced.
    pub fn skipped() -> Self {
        Self {
            latency_ms: 0,
            attempted: 0,
            stored: 0,
            deduplicated: 0,
            ingest_failed: false,
            stored_ids: Vec::new(),
            memory_lifecycles: Vec::new(),
            completion_observation_incomplete: false,
            declared_stages: Some(DeclaredStageLedger::default()),
        }
    }

    /// Build from an ingest aggregate.
    ///
    /// No drain field: the barrier used to run per conversation and its
    /// result was carried here, but it reads a SERVER-WIDE gauge, so the
    /// run now waits once after every ingest and records that single
    /// result directly on the report.
    pub fn from_ingest(ingest: IngestAggregate) -> Self {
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
            declared_stages: ingest.declared_stages,
        }
    }
}

pub fn failed_question_result(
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

/// Evidence for a question that failed before retrieval.
pub fn failed_record(r: QuestionResult) -> QuestionRecord {
    QuestionRecord {
        result: r,
        retrieved: Vec::new(),
        fail_stage: None,
        plan_trace: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::harness::MemoryWriteLifecycle;

    fn aggregate(declared_stages: Option<DeclaredStageLedger>) -> IngestAggregate {
        IngestAggregate {
            latency_ms: 17,
            attempted: 4,
            deduplicated: 2,
            failed: true,
            stored_ids: vec![42, 43],
            memory_lifecycles: vec![MemoryWriteLifecycle {
                memory_id: 42,
                lsn: 7,
                text_sha256: "digest".into(),
                issued_at_unix_nanos: 1,
                returned_at_unix_nanos: 2,
                pending_stages: Vec::new(),
                total_latency_us: None,
                stages: Vec::new(),
                observed_completions: Vec::new(),
            }],
            completion_observation_incomplete: true,
            declared_stages,
            missing_llm_credential: true,
        }
    }

    #[test]
    fn conversation_write_skipped_retains_known_empty_knowledge_once() {
        let mut write = ConvWrite::skipped();
        assert_eq!(
            (
                write.latency_ms(),
                write.attempted(),
                write.stored(),
                write.deduplicated()
            ),
            (0, 0, 0, 0)
        );
        assert!(!write.ingest_failed());
        assert!(!write.completion_observation_incomplete());
        assert!(write.stored_ids().is_empty());
        assert!(write.memory_lifecycles().is_empty());
        assert_eq!(
            write.take_declared_stages(),
            Some(DeclaredStageLedger::default())
        );
        assert_eq!(write.take_declared_stages(), None);
    }

    #[test]
    fn conversation_write_ingest_moves_evidence_and_preserves_unknown() {
        let input = aggregate(None);
        assert!(input.missing_llm_credential());
        let ids = input.stored_ids.as_ptr();
        let lifecycles = input.memory_lifecycles.as_ptr();
        let mut write = ConvWrite::from_ingest(input);
        assert_eq!(
            (
                write.latency_ms(),
                write.attempted(),
                write.stored(),
                write.deduplicated()
            ),
            (17, 4, 2, 2)
        );
        assert!(write.ingest_failed());
        assert!(write.completion_observation_incomplete());
        assert_eq!(write.stored_ids(), &[42, 43]);
        assert_eq!(write.memory_lifecycles()[0].memory_id, 42);
        assert_eq!(write.stored_ids().as_ptr(), ids);
        assert_eq!(write.memory_lifecycles().as_ptr(), lifecycles);
        assert_eq!(write.take_declared_stages(), None);
    }

    #[test]
    fn conversation_write_declared_evidence_transfers_without_resetting_to_zero() {
        let mut ledger = DeclaredStageLedger::default();
        ledger.record_write(3, 1);
        let mut write = ConvWrite::from_ingest(aggregate(Some(ledger)));
        assert_eq!(write.take_declared_stages(), Some(ledger));
        assert_eq!(write.take_declared_stages(), None);
    }
}
