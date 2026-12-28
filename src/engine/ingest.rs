//! Phase 1: writing one conversation's sessions, and the result a question
//! carries when that write never happened.

use tracing::warn;

use super::observed::ConversationObserver;
use super::provision::is_missing_llm_credential;
use crate::bench::core::instance::{EvalInstance, Session};
use crate::bench::core::outcome::{AnswerKind, QuestionResult, Verdict};
use crate::bench::datasets::TurnRef;
use crate::bench::score::TurnMemories;
use crate::client::drain::DeclaredStageLedger;
use crate::client::harness::{AcknowledgedTurn, BrainEvalHarness, SettlementStall};
use crate::client::turn::TurnRecord;
use crate::domain::TurnCap;
use crate::report::run_report::QuestionRecord;
use crate::run::SpaceJournal;
use brain_db_sdk::wire::types::{WaitMode, WireMemoryId};

/// The aggregate outcome of ingesting one conversation's sessions.
pub struct IngestAggregate {
    latency_ms: u64,
    attempted: u64,
    deduplicated: u64,
    overloaded_retries: u64,
    failed: bool,
    /// Ids of the fresh memories the substrate accepted — previously
    /// discarded after counting, now retained for the run report.
    stored_ids: Vec<WireMemoryId>,
    memory_lifecycles: Vec<crate::client::harness::MemoryWriteLifecycle>,
    /// The memory each dataset-identified turn was acknowledged as.
    turn_memories: TurnMemories,
    completion_observation_incomplete: bool,
    /// What this conversation's writes declared outstanding and how much of
    /// it the completion stream reported.
    declared_stages: Option<DeclaredStageLedger>,
    /// Brain refuses all writes in this namespace until its LLM credential is
    /// registered, so the benchmark cannot produce a meaningful result.
    missing_llm_credential: bool,
    stage_events_subscribed: bool,
    /// Why waiting for this conversation's writes stopped, when the run
    /// stopped progressing.
    stall: Option<SettlementStall>,
}

impl IngestAggregate {
    /// Whether the namespace credential refusal prevented a meaningful run.
    pub fn missing_llm_credential(&self) -> bool {
        self.missing_llm_credential
    }
}

/// The turns of `sessions` a cap ingests, session by session in ingest
/// order: every turn through the Nth encode-eligible one under
/// `TurnCap::First(N)`, every turn under `TurnCap::All`. Turns that are not
/// encode-eligible are never written, so the cap counts only eligible ones.
pub fn capped_sessions(sessions: &[Session], cap: TurnCap) -> Vec<&[TurnRecord]> {
    let TurnCap::First(limit) = cap else {
        return sessions
            .iter()
            .map(|session| session.turns.as_slice())
            .collect();
    };
    let mut left = limit.get();
    let mut capped = Vec::with_capacity(sessions.len());
    for session in sessions {
        if left == 0 {
            break;
        }
        let mut end = session.turns.len();
        for (at, turn) in session.turns.iter().enumerate() {
            if turn.is_encode_eligible() {
                left -= 1;
                if left == 0 {
                    end = at + 1;
                    break;
                }
            }
        }
        capped.push(&session.turns[..end]);
    }
    capped
}

/// The encode-eligible turns a cap ingests from `sessions`.
pub fn capped_writes(sessions: &[Session], cap: TurnCap) -> usize {
    capped_sessions(sessions, cap)
        .into_iter()
        .flatten()
        .filter(|turn| turn.is_encode_eligible())
        .count()
}

/// Write one conversation's sessions in order, up to the turn cap.
pub async fn ingest_sessions(
    harness: &BrainEvalHarness,
    inst: &EvalInstance,
    (wait, cap): (WaitMode, TurnCap),
    journal: Option<&SpaceJournal>,
    first_ack: Option<&tokio::sync::Semaphore>,
    slots: &super::scheduler::ConversationSlots<'_>,
) -> IngestAggregate {
    let sessions = capped_sessions(&inst.sessions, cap);
    let (out, errors) = match harness
        .replay_conversation(
            sessions.iter().copied(),
            wait,
            &ConversationObserver::new(
                journal,
                sessions.iter().map(|turns| turns.len()).sum(),
                first_ack,
                slots,
            ),
        )
        .await
    {
        Ok(result) => result,
        Err(error) => {
            warn!(%error, "conversation ingest failed");
            return IngestAggregate {
                latency_ms: 0,
                attempted: 0,
                deduplicated: 0,
                overloaded_retries: 0,
                failed: true,
                stored_ids: Vec::new(),
                memory_lifecycles: Vec::new(),
                turn_memories: TurnMemories::new(),
                completion_observation_incomplete: true,
                declared_stages: None,
                missing_llm_credential: is_missing_llm_credential(&error),
                stage_events_subscribed: false,
                stall: None,
            };
        }
    };
    let mut missing_llm_credential = false;
    for (session, error) in &errors {
        warn!(session = %inst.sessions[*session].session_id, %error, "session ingest failed");
        missing_llm_credential |= is_missing_llm_credential(error);
    }
    let declared_stages = Some(out.declared_stage_ledger());
    let turn_memories = turn_memories(&sessions, &out.acknowledged);

    IngestAggregate {
        latency_ms: out.latency_ms,
        attempted: out.attempted,
        deduplicated: out.deduplicated,
        overloaded_retries: out.overloaded_retries,
        failed: !errors.is_empty(),
        stored_ids: out.stored_ids,
        memory_lifecycles: out.memory_lifecycles,
        turn_memories,
        completion_observation_incomplete: out.completion_incomplete,
        declared_stages,
        missing_llm_credential,
        stage_events_subscribed: out.stage_events_subscribed,
        stall: out.stall,
    }
}

/// The memory each acknowledged turn that carries a dataset turn id became.
fn turn_memories(sessions: &[&[TurnRecord]], acknowledged: &[AcknowledgedTurn]) -> TurnMemories {
    let mut memories = TurnMemories::new();
    for ack in acknowledged {
        let turn = sessions
            .get(ack.session)
            .and_then(|turns| turns.get(ack.turn))
            .and_then(TurnRecord::source_turn_id)
            .and_then(TurnRef::parse);
        if let Some(turn) = turn {
            memories.record(turn, ack.memory_id);
        }
    }
    memories
}

/// Per-conversation write state threaded from ingest through to the
/// conversation ledger.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct ConvWrite {
    latency_ms: u64,
    attempted: u64,
    stored: u64,
    deduplicated: u64,
    /// ENCODEs re-sent after Brain refused them as overloaded.
    overloaded_retries: u64,
    ingest_failed: bool,
    stage_events_subscribed: bool,
    stored_ids: Vec<WireMemoryId>,
    memory_lifecycles: Vec<crate::client::harness::MemoryWriteLifecycle>,
    /// The memory each dataset-identified turn was acknowledged as.
    turn_memories: TurnMemories,
    completion_observation_incomplete: bool,
    /// Declared-stage evidence for the write-drain barrier, or `None` when a
    /// session wrote with no subscription open.
    declared_stages: Option<DeclaredStageLedger>,
    /// Why waiting for the writes stopped; never journaled, because a
    /// stalled ingest is never complete.
    #[serde(skip)]
    stall: Option<SettlementStall>,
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
    /// ENCODEs re-sent after Brain refused them as overloaded.
    pub fn overloaded_retries(&self) -> u64 {
        self.overloaded_retries
    }
    pub fn stage_events_subscribed(&self) -> bool {
        self.stage_events_subscribed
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
    /// The memory each dataset-identified turn was acknowledged as.
    pub fn turn_memories(&self) -> &TurnMemories {
        &self.turn_memories
    }
    /// Whether any session lacked complete stage observation.
    pub fn completion_observation_incomplete(&self) -> bool {
        self.completion_observation_incomplete
    }
    /// Why waiting for the writes stopped, when the run stopped progressing.
    pub fn stall(&self) -> Option<&SettlementStall> {
        self.stall.as_ref()
    }
    /// Transfer the optional stage knowledge once to the report barrier.
    pub fn take_declared_stages(&mut self) -> Option<DeclaredStageLedger> {
        self.declared_stages.take()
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
            overloaded_retries: 0,
            ingest_failed: false,
            stage_events_subscribed: false,
            stored_ids: Vec::new(),
            memory_lifecycles: Vec::new(),
            turn_memories: TurnMemories::new(),
            completion_observation_incomplete: false,
            declared_stages: Some(DeclaredStageLedger::default()),
            stall: None,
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
            overloaded_retries: ingest.overloaded_retries,
            ingest_failed: ingest.failed,
            stage_events_subscribed: ingest.stage_events_subscribed,
            stored_ids: ingest.stored_ids,
            memory_lifecycles: ingest.memory_lifecycles,
            turn_memories: ingest.turn_memories,
            completion_observation_incomplete: ingest.completion_observation_incomplete,
            declared_stages: ingest.declared_stages,
            stall: ingest.stall,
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
        recall_degraded: None,
        evidence_ranks: None,
    }
}

/// Evidence for a question that failed before retrieval.
pub fn failed_record(r: QuestionResult) -> QuestionRecord {
    QuestionRecord {
        result: r,
        reader_context_tokens: 0,
        retrieved: Vec::new(),
        sets: Default::default(),
        paths: Default::default(),
        checked_answer: None,
        fail_stage: None,
        recall_trace: None,
        premise: None,
        write_settlement: None,
        plan_trace: None,
    }
}

#[cfg(test)]
mod evidence_attribution_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::harness::MemoryWriteLifecycle;

    fn aggregate(declared_stages: Option<DeclaredStageLedger>) -> IngestAggregate {
        IngestAggregate {
            latency_ms: 17,
            attempted: 4,
            deduplicated: 2,
            overloaded_retries: 3,
            failed: true,
            stage_events_subscribed: declared_stages.is_some(),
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
                journal: Vec::new(),
            }],
            turn_memories: TurnMemories::new(),
            completion_observation_incomplete: true,
            declared_stages,
            missing_llm_credential: true,
            stall: None,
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

    fn turn(role: &str, content: &str) -> TurnRecord {
        TurnRecord {
            session_id: 0,
            role: role.to_owned(),
            content: content.to_owned(),
            source_context: None,
        }
    }

    fn session(turns: Vec<TurnRecord>) -> Session {
        Session {
            session_id: "s".to_owned(),
            turns,
        }
    }

    /// The cap counts the turns that are written: assistant and blank turns
    /// pass through but never use up the cap, and the cut falls right after
    /// the Nth written turn, even across sessions.
    #[test]
    fn a_turn_cap_ingests_exactly_the_first_n_written_turns_in_order() {
        let sessions = vec![
            session(vec![
                turn("user", "a"),
                turn("assistant", "b"),
                turn("user", " "),
            ]),
            session(vec![
                turn("user", "c"),
                turn("user", "d"),
                turn("user", "e"),
            ]),
            session(vec![turn("user", "f")]),
        ];
        let first = |n: usize| TurnCap::First(std::num::NonZeroUsize::new(n).unwrap());
        let texts = |cap| {
            capped_sessions(&sessions, cap)
                .into_iter()
                .map(|turns| turns.iter().map(|t| t.content.as_str()).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        assert_eq!(texts(first(1)), vec![vec!["a"]]);
        assert_eq!(texts(first(2)), vec![vec!["a", "b", " "], vec!["c"]]);
        assert_eq!(texts(first(3)), vec![vec!["a", "b", " "], vec!["c", "d"]]);
        assert_eq!(capped_writes(&sessions, first(3)), 3);
        assert_eq!(capped_writes(&sessions, first(99)), 5);
        assert_eq!(capped_writes(&sessions, TurnCap::All), 5);
        assert_eq!(texts(TurnCap::All).len(), 3);
    }

    fn identified(id: &str) -> TurnRecord {
        TurnRecord {
            source_context: Some(brain_db_sdk::wire::types::SourceContext {
                source: Some(brain_db_sdk::wire::types::Source {
                    id: Some(id.into()),
                    title: None,
                    part_of: None,
                }),
                ..Default::default()
            }),
            ..turn("user", id)
        }
    }

    /// Each acknowledged turn that carries a dataset turn id resolves to the
    /// memory it was acknowledged as; unidentified turns and ordinals the
    /// sessions do not hold resolve to nothing.
    #[test]
    fn acknowledged_turns_resolve_their_dataset_turn_ids_to_memories() {
        let first = [identified("D1:1"), turn("user", "plain")];
        let second = [identified("D2:3")];
        let sessions: Vec<&[TurnRecord]> = vec![&first, &second];
        let ack = |session, turn, memory_id| AcknowledgedTurn {
            session,
            turn,
            memory_id,
        };
        let memories = turn_memories(
            &sessions,
            &[ack(0, 0, 11), ack(0, 1, 12), ack(1, 0, 13), ack(4, 0, 14)],
        );
        assert_eq!(
            memories.holding(&[TurnRef::new(1, 1), TurnRef::new(2, 3)]),
            std::collections::BTreeSet::from([11, 13])
        );
        assert!(memories.holding(&[TurnRef::new(1, 2)]).is_empty());
    }
}
