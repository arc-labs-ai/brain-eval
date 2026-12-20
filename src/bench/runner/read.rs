//! Phase 2: one question's retrieval, synthesis and judging, and what grading
//! it billed.

use std::collections::HashSet;

use tracing::warn;

use super::EvalRunner;
use crate::bench::config::EvalArm;
use crate::bench::core::benchmark::EvalError;
use crate::bench::core::instance::EvalInstance;
use crate::bench::core::outcome::{AnswerKind, JudgeResult, QuestionResult, SupportGrade, Verdict};
use crate::bench::report::run_report::{FailStage, PlanTrace, QuestionRecord, RetrievedMemory};
use crate::bench::synthesize::prompt::support_judge_context;
use crate::bench::synthesize::SynthOutput;
use crate::client::harness::{BrainEvalHarness, Premise, RecallOutcome};
use crate::config::Redactor;
use crate::run::{Event, Failure, SpaceJournal, Unit};
use brain_db_sdk::wire::types::{
    permissions, AnswerShapeWire, MemoryKindWire, MemoryListDirWire, MemoryListRequest,
    MemoryListSortWire, MemoryListStateWire, RecallTrace, WireMemoryId,
};
use brain_db_sdk::CallOptions;

#[allow(clippy::too_many_arguments)]
pub async fn run_question(
    runner: &EvalRunner,
    space: &super::scheduler::SettledSpace<'_>,
    scheduler: &super::scheduler::Scheduler,
    instance: &EvalInstance,
    arm: EvalArm,
    shuffled_instance: Option<&EvalInstance>,
    write_latency_ms: u64,
    write_attempted: u64,
    write_stored: u64,
    write_deduplicated: u64,
    ingestion_failed: bool,
    full_trace: bool,
    evidence: Option<(&SpaceJournal, usize)>,
    observe: bool,
) -> Result<QuestionRun, EvalError> {
    let observed = evidence.filter(|_| observe);
    let harness = space.harness();
    let checkpoint = |stage: &str, question: usize| format!("{stage}-{}-{question}.json", arm.id());
    if let Some((journal, question)) = evidence {
        if let Some(run) = journal.find(checkpoint("question", question)).await? {
            return Ok(run);
        }
    }
    let recovered = match evidence {
        Some((journal, question)) => journal.find(checkpoint("recall", question)).await?,
        None => None,
    };
    let recall = if let Some(recalled) = recovered {
        Ok(recalled)
    } else {
        if let Some((journal, question)) = observed {
            journal
                .record(|space| Event::UnitStarted {
                    space,
                    unit: Unit::Read(question),
                })
                .await?;
        }
        let slot = scheduler.read().await;
        let recall = match arm {
            EvalArm::None => Ok((
                RecallOutcome {
                    shape: AnswerShapeWire::Empty,
                    memories: Vec::new(),
                    premise: None,
                    latency_ms: 0,
                },
                None,
            )),
            EvalArm::Measured => {
                harness
                    .recall_with_trace(&instance.question, runner.config.max_results, full_trace)
                    .await
            }
            EvalArm::Oracle => harness
                .recall(oracle_cue(instance), runner.config.max_results)
                .await
                .map(|outcome| (outcome, None)),
            EvalArm::Shuffled => harness
                .recall(
                    shuffled_instance.map_or(instance.question.as_str(), oracle_cue),
                    runner.config.max_results,
                )
                .await
                .map(|outcome| (outcome, None)),
        };

        drop(slot);
        let recall = match (recall, evidence) {
            (Ok(recall), Some((journal, question))) => Ok(journal
                .save_evidence(checkpoint("recall", question), recall)
                .await?),
            (recall, _) => recall,
        };
        recall
    };
    if let Some((journal, question)) = observed {
        match &recall {
            Ok((outcome, _)) => {
                journal
                    .record(|space| Event::RecallDone {
                        space,
                        question,
                        latency_ms: outcome.latency_ms,
                    })
                    .await?;
            }
            Err(_) => journal.fail(Unit::Read(question), Failure::Recall).await?,
        }
    }

    // Keep the FULL retrieved memories, not just their text — the run
    // report captures every scored field the SDK returned.
    let (
        answer_kind,
        retrieved,
        read_latency_ms,
        retrieval_failed,
        system_answer,
        synth_tokens,
        reader_context_tokens,
        reader_context,
        recall_trace,
        premise,
    ) = match recall {
        Ok((outcome, trace)) => {
            let answer_kind = outcome.answer_kind();
            let premise = outcome.premise;
            let retrieved: Vec<RetrievedMemory> = outcome
                .memories
                .iter()
                .map(RetrievedMemory::from_wire)
                .collect();
            let latency = outcome.latency_ms;
            // Retrieval-only: the ranked list is already captured
            // above, and every retrieval metric is computed from it
            // plus the ground truth. Synthesis is pure downstream
            // cost here, so it does not run.
            let synth = if runner.config.retrieval_only {
                SynthOutput {
                    answer: String::new(),
                    tokens: None,
                    reader_context_tokens: 0,
                }
            } else {
                if let Some((journal, question)) = evidence {
                    let name = checkpoint("answer", question);
                    let output = if let Some(answer) = journal.find(name.clone()).await? {
                        answer
                    } else {
                        let output = runner.synth_answer(instance, &outcome).await;
                        journal.save_evidence(name, output).await?
                    };
                    if observe {
                        journal
                            .record(|space| Event::UnitDone {
                                space,
                                unit: Unit::Answer(question),
                            })
                            .await?;
                    }
                    output
                } else {
                    runner.synth_answer(instance, &outcome).await
                }
            };
            let reader_context = support_judge_context(
                &outcome.memories,
                runner.config.max_results as usize,
                runner.config.retrieval_only,
            );
            (
                answer_kind,
                retrieved,
                latency,
                false,
                synth.answer,
                synth.tokens,
                synth.reader_context_tokens,
                reader_context,
                trace,
                premise,
            )
        }
        Err(e) => {
            warn!(
                question_id = %instance.question_id,
                error = %e,
                "recall failed; recording as retrieval_failed",
            );
            (
                AnswerKind::Error,
                Vec::new(),
                0,
                true,
                String::new(),
                None,
                0,
                None,
                None,
                None,
            )
        }
    };

    // The summary result carries texts only (metrics read them); the
    // run-report record carries the full `retrieved` alongside.
    let retrieved_memory_contents: Vec<String> = retrieved.iter().map(|m| m.text.clone()).collect();
    let memories_retrieved = retrieved_memory_contents.len();
    // Both judges are LLM calls scoring an ANSWER. In retrieval-only mode
    // there is no answer, so there is nothing to grade — and a fabricated
    // verdict would be worse than none: `Incorrect` would read as "the
    // system got it wrong" in every report that aggregates accuracy.
    // `NotJudged` keeps that population out of the accuracy denominator.
    let answer_judge = async {
        Ok::<_, EvalError>(if runner.config.retrieval_only || retrieval_failed {
            let verdict = if runner.config.retrieval_only {
                Verdict::NotJudged
            } else {
                Verdict::Incorrect
            };
            (
                JudgeResult {
                    question_id: instance.question_id.clone(),
                    verdict,
                    score: verdict.score(),
                    reasoning: if retrieval_failed {
                        "recall failed before answer grading"
                    } else {
                        "retrieval-only run: no answer synthesised, nothing judged"
                    }
                    .to_owned(),
                    // No judge ran, so grading cost a known nothing — not an
                    // unmeasured amount. A retrieval-only run's grading total is
                    // legitimately zero.
                    grading_tokens: Some(0),
                },
                false,
            )
        } else {
            if let Some((journal, question)) = observed.filter(|_| !retrieval_failed) {
                journal
                    .record(|space| Event::UnitStarted {
                        space,
                        unit: Unit::Judge(question),
                    })
                    .await?;
            }
            if let Some((journal, question)) = evidence.filter(|_| !retrieval_failed) {
                let name = checkpoint("verdict", question);
                if let Some(verdict) = journal.find(name.clone()).await? {
                    verdict
                } else {
                    let verdict = runner.judge_answer(instance, &system_answer).await;
                    journal.save_evidence(name, verdict).await?
                }
            } else {
                runner.judge_answer(instance, &system_answer).await
            }
        })
    };
    // Grade whether the reader's evidence supports the gold answer.
    let context_judge = async {
        Ok::<_, EvalError>(if retrieval_failed || runner.config.retrieval_only {
            SupportGrade::not_graded()
        } else {
            if let Some((journal, question)) = evidence {
                let name = checkpoint("support", question);
                if let Some(grade) = journal.find(name.clone()).await? {
                    grade
                } else {
                    let grade = runner
                        .judge_support(instance, reader_context.as_slice())
                        .await;
                    journal.save_evidence(name, grade).await?
                }
            } else {
                runner
                    .judge_support(instance, reader_context.as_slice())
                    .await
            }
        })
    };
    let ((judged, heuristic_fallback), support) = tokio::try_join!(answer_judge, context_judge)?;
    let context_supported = support.supported;
    // What this question cost to grade: both judge calls, since both are
    // LLM calls made for this question alone.
    let judge_tokens = add_grading_tokens(judged.grading_tokens, support.grading_tokens);

    // Attribute a non-correct answer to the stage that lost it. Skip
    // attribution on an infrastructure retrieval failure — that is not a
    // model/retrieval quality signal.
    // Attribution asks "which stage lost this answer?", which presumes an
    // answer was graded. Without a verdict it cannot be computed, so it is
    // absent rather than guessed.
    let fail_stage = if retrieval_failed || runner.config.retrieval_only {
        None
    } else {
        FailStage::attribute(
            matches!(judged.verdict, Verdict::Correct),
            memories_retrieved,
            context_supported,
        )
    };

    let result = QuestionResult {
        question_id: instance.question_id.clone(),
        question_type: instance.question_type,
        dataset_category: instance.dataset_category.clone(),
        question: instance.question.clone(),
        ground_truth: instance.answer.clone(),
        system_answer,
        answer_kind,
        verdict: judged.verdict,
        score: judged.score,
        write_latency_ms,
        read_latency_ms,
        // Still `0`: the SDK reports no server-side token counts. The
        // harness's own synthesis spend is a separate category and goes
        // in `synth_tokens`, not here.
        tokens_write: 0,
        tokens_read: 0,
        synth_tokens,
        memories_retrieved,
        retrieved_memory_contents,
        judge_reasoning: judged.reasoning,
        context_supported,
        context_support_reasoning: support.reasoning,
        ingestion_failed,
        retrieval_failed,
        write_attempted,
        write_stored,
        write_deduplicated,
    };
    let run = QuestionRun {
        result,
        retrieved,
        fail_stage,
        plan_trace: None,
        recall_trace,
        premise,
        judge_tokens,
        heuristic_fallback,
        reader_context_tokens,
    };
    match evidence {
        Some((journal, question)) if !retrieval_failed => journal
            .save_evidence(checkpoint("question", question), run)
            .await
            .map_err(Into::into),
        _ => Ok(run),
    }
}

/// The full output of [`run_question`]: the summary result plus
/// the run-report extras (full retrieved memories + attributed fail stage).
#[derive(serde::Serialize, serde::Deserialize)]
pub struct QuestionRun {
    result: QuestionResult,
    retrieved: Vec<RetrievedMemory>,
    fail_stage: Option<FailStage>,
    plan_trace: Option<PlanTrace>,
    recall_trace: Option<Box<RecallTrace>>,
    /// The recall's premise check, when it ran.
    premise: Option<Premise>,
    /// Harness-side LLM tokens grading this question cost — the verdict call
    /// and the support call added.
    ///
    /// Not on [`QuestionResult`], so it does not reach the report's
    /// `per_question` array: the figure is summed into
    /// `BenchmarkMeta::judge_token_total` and that is the only place it
    /// currently surfaces. Publishing it per question needs a field on
    /// `QuestionResult`, whose construction sites span ten files.
    judge_tokens: Option<u64>,
    heuristic_fallback: bool,
    reader_context_tokens: u64,
}

impl QuestionRun {
    /// Move the summary into the control arm ledger.
    pub fn into_result(self) -> QuestionResult {
        self.result
    }

    /// Measured grading spend, or None when either call was unmeasured.
    pub fn judge_tokens(&self) -> Option<u64> {
        self.judge_tokens
    }

    /// Move read evidence into its report record and retain the result summary.
    pub fn into_record_and_result(self) -> (QuestionRecord, QuestionResult) {
        let Self {
            result,
            retrieved,
            fail_stage,
            plan_trace,
            recall_trace,
            premise,
            judge_tokens: _,
            heuristic_fallback: _,
            reader_context_tokens,
        } = self;
        let record = QuestionRecord {
            result: result.clone(),
            reader_context_tokens,
            retrieved,
            fail_stage,
            plan_trace,
            recall_trace,
            premise,
            write_settlement: None,
        };
        (record, result)
    }
}

/// Add two grading-cost figures under the convention on
/// [`JudgeResult::grading_tokens`]: `None` absorbs, because a sum that includes
/// one unknowable call is a floor and not the bill.
fn add_grading_tokens(verdict: Option<u64>, support: Option<u64>) -> Option<u64> {
    Some(verdict?.saturating_add(support?))
}

/// Grading spend for one report, accumulated from the per-question figures.
///
/// The authority for `BenchmarkMeta::judge_token_total`. It is built from the
/// questions rather than read off `LlmJudge::judge_token_total` because one
/// grader is shared across every pass of a repeated run, making the grader's
/// own accumulator a lifetime total while this is per report — see that
/// method's reconciliation note. Within one pass the two agree.
#[derive(Clone, Copy, Default)]
pub struct GradingSpend {
    tokens: u64,
    /// Set once any question's cost could not be established. While it is set
    /// the sum is a floor, so [`Self::total`] withholds a number rather than
    /// publishing the floor as one — the rule `UsageTally::total` applies one
    /// level down.
    unmeasured: bool,
    heuristic_fallbacks: usize,
}

impl GradingSpend {
    /// Fold one question's grading cost in.
    pub fn question(&mut self, question: &QuestionRun) {
        self.heuristic_fallbacks += usize::from(question.heuristic_fallback);
        self.push(question.judge_tokens());
    }

    pub fn push(&mut self, question: Option<u64>) {
        match question {
            Some(n) => self.tokens = self.tokens.saturating_add(n),
            None => self.unmeasured = true,
        }
    }

    /// Fold in the spend accumulated by one conversation's task.
    pub fn merge(&mut self, other: Self) {
        self.tokens = self.tokens.saturating_add(other.tokens);
        self.unmeasured |= other.unmeasured;
        self.heuristic_fallbacks += other.heuristic_fallbacks;
    }

    pub fn heuristic_fallbacks(self) -> usize {
        self.heuristic_fallbacks
    }

    /// Tokens this report's grading billed, or `None` when the figure would be
    /// a floor. `Some(0)` is a real answer: a heuristic or retrieval-only run
    /// grades without a model and genuinely spends nothing.
    pub fn total(self) -> Option<u64> {
        (!self.unmeasured).then_some(self.tokens)
    }
}

/// Select the benchmark-provided evidence text when the normalized gold
/// answer identifies it; the answer itself is the fallback for datasets whose
/// evidence is paraphrased rather than quoted.
fn oracle_cue(instance: &EvalInstance) -> &str {
    let answer = instance.answer.to_ascii_lowercase();
    instance
        .sessions
        .iter()
        .flat_map(|s| s.turns.iter())
        .find(|turn| turn.role == "user" && turn.content.to_ascii_lowercase().contains(&answer))
        .map_or(instance.answer.as_str(), |turn| turn.content.as_str())
}

/// Pair each question with the next instance, wrapping at the run boundary.
/// This makes the mutation arm reproducible and ensures a non-self memory
/// source whenever the run has more than one instance.
#[must_use]
pub fn shuffled_index(index: usize, instance_count: usize) -> Option<usize> {
    if instance_count < 2 {
        None
    } else {
        Some((index + 1) % instance_count)
    }
}

/// Enumerate the calling space's memories via MEMORY_LIST, paginating with
/// the opaque keyset cursor until exhausted, and print a verification
/// summary. Best-effort: a failed page is logged and stops the walk, never
/// aborts the run. Delegated ingest checks the exact acknowledged source IDs.
pub async fn verify_memory_list(
    harness: &BrainEvalHarness,
    conv_key: &str,
    stored: u64,
    expected_ids: Option<&[WireMemoryId]>,
    redactor: &Redactor,
) {
    const PAGE: u32 = 100;
    let mut cursor: Vec<u8> = Vec::new();
    let mut texts: Vec<String> = Vec::new();
    let mut listed: u64 = 0;
    let mut remaining = expected_ids.map(|ids| ids.iter().copied().collect::<HashSet<_>>());
    let mut unexpected = false;
    loop {
        let request = MemoryListRequest {
            sort: MemoryListSortWire::Created,
            dir: MemoryListDirWire::Asc,
            limit: PAGE,
            cursor: cursor.clone(),
            kinds: if expected_ids.is_some() {
                vec![MemoryKindWire::Episodic, MemoryKindWire::Semantic]
            } else {
                Vec::new()
            },
            q: None,
            state: MemoryListStateWire::Current,
            pipeline: None,
            speaker: None,
            entity: None,
            session: None,
            ids: Vec::new(),
            ingested_from: None,
            ingested_to: None,
            act_as: harness.act_as(permissions::RECALL),
        };
        let page = match harness
            .client()
            .memory_list(&request, &CallOptions::default())
            .await
        {
            Ok(page) => page.value,
            Err(e) => {
                warn!(
                    conversation = %conv_key,
                    error = %e,
                    "MEMORY_LIST verify :: page request failed; stopping walk",
                );
                return;
            }
        };
        #[allow(clippy::cast_possible_truncation)]
        {
            listed = listed.saturating_add(page.items.len() as u64);
        }
        for item in page.items {
            if let Some(remaining) = &mut remaining {
                unexpected |= (item.kind != MemoryKindWire::Episodic as u8
                    && item.kind != MemoryKindWire::Semantic as u8)
                    || !remaining.remove(&item.memory_id);
            }
            if texts.len() < 5 {
                texts.push(redactor.text(&item.text));
            }
        }
        if page.next_cursor.is_empty() {
            break;
        }
        cursor = page.next_cursor;
    }

    let conv_key = redactor.text(conv_key);
    println!("MEMORY_LIST verify :: conversation {conv_key}: {listed} memories listed");
    for (i, t) in texts.iter().enumerate() {
        let trimmed: String = t.chars().take(80).collect();
        let ellipsis = if t.chars().count() > 80 { "…" } else { "" };
        println!("MEMORY_LIST verify ::   [{i}] {trimmed}{ellipsis}");
    }
    if stored > 0 {
        let verdict =
            if listed == stored && !unexpected && remaining.is_none_or(|ids| ids.is_empty()) {
                "MATCH"
            } else {
                "MISMATCH"
            };
        println!("MEMORY_LIST verify :: listed {listed} vs ingest-stored {stored} => {verdict}");
    }
    assert!(
        listed > 0,
        "MEMORY_LIST verify :: conversation {conv_key} listed 0 memories after drain"
    );
}

/// Grading cost: per question, and what a report's total is allowed to say
/// about a run whose cost is partly unknowable.
#[cfg(test)]
mod grading_spend_tests {
    use super::{add_grading_tokens, GradingSpend};

    /// A question's grading cost is BOTH judge calls. The support judge is
    /// roughly half of grading spend, and it used to be dropped on the floor
    /// by the time the runner saw it.
    #[test]
    fn a_questions_cost_includes_the_support_judges_share() {
        assert_eq!(add_grading_tokens(Some(900), Some(600)), Some(1500));
        // A heuristic grade beside a real support call, and the reverse.
        assert_eq!(add_grading_tokens(Some(0), Some(600)), Some(600));
        assert_eq!(add_grading_tokens(Some(900), Some(0)), Some(900));
    }

    /// Either call being unknowable makes the question's cost unknowable: a
    /// sum missing one of its terms is a floor, and publishing a floor as a
    /// bill is the under-report this convention exists to prevent.
    #[test]
    fn an_unknowable_call_absorbs_the_questions_cost() {
        assert_eq!(add_grading_tokens(None, Some(600)), None);
        assert_eq!(add_grading_tokens(Some(900), None), None);
        assert_eq!(add_grading_tokens(None, None), None);
    }

    /// The reconciliation the report depends on: `judge_token_total` is the
    /// arithmetic sum of the per-question figures, across concurrent groups.
    #[test]
    fn the_run_total_is_the_sum_of_the_per_question_costs() {
        let questions = [
            add_grading_tokens(Some(900), Some(600)),
            add_grading_tokens(Some(100), Some(50)),
            add_grading_tokens(Some(0), Some(0)),
        ];
        let mut group_a = GradingSpend::default();
        group_a.push(questions[0]);
        let mut group_b = GradingSpend::default();
        group_b.push(questions[1]);
        group_b.push(questions[2]);

        let mut run = GradingSpend::default();
        run.merge(group_a);
        run.merge(group_b);

        let expected: u64 = questions.iter().map(|q| q.expect("all metered")).sum();
        assert_eq!(run.total(), Some(expected));
        assert_eq!(expected, 1650);
    }

    /// One unmeasured question bounds the whole report, and the bound survives
    /// the merge from the group that observed it.
    #[test]
    fn one_unknowable_question_withholds_the_run_total() {
        let mut metered = GradingSpend::default();
        metered.push(Some(900));
        let mut unknown = GradingSpend::default();
        unknown.push(None);

        let mut run = GradingSpend::default();
        run.merge(metered);
        run.merge(unknown);
        assert_eq!(run.total(), None);
    }

    /// A heuristic or retrieval-only run grades without a model, so its total
    /// is a measured zero. `None` here would report a genuinely free run as
    /// unmeasured — see [`crate::bench::core::outcome::JudgeResult::grading_tokens`].
    #[test]
    fn a_run_that_graded_without_a_model_totals_a_measured_zero() {
        let mut run = GradingSpend::default();
        for _ in 0..5 {
            run.push(add_grading_tokens(Some(0), Some(0)));
        }
        assert_eq!(run.total(), Some(0));
    }

    /// A report whose questions were never graded at all (none collected) is
    /// zero rather than unavailable: nothing was spent, and nothing is unknown.
    #[test]
    fn a_report_with_no_graded_questions_totals_zero() {
        assert_eq!(GradingSpend::default().total(), Some(0));
    }
}

#[cfg(test)]
mod question_run_tests {
    use super::*;
    use crate::bench::runner::ingest::failed_question_result;
    use crate::domain::QuestionType;

    fn outcome(judge_tokens: Option<u64>) -> QuestionRun {
        let instance = EvalInstance {
            evidence: crate::bench::datasets::Evidence::Unknown,
            question_id: "q1".into(),
            question: "Where?".into(),
            answer: "Acme".into(),
            question_type: QuestionType::SingleHop,
            dataset_category: None,
            conversation_id: None,
            sessions: Vec::new().into(),
        };
        QuestionRun {
            result: failed_question_result(&instance, "read refused".into(), false),
            retrieved: vec![RetrievedMemory {
                matched_statements: Vec::new(),
                exchange: Vec::new(),
                memory_id: "42".into(),
                text: "evidence".into(),
                created_at: None,
                ingested_at: 1,
                assertion: None,
                similarity_score: 0.5,
                fused_score: 0.25,
                rerank_score: None,
                confidence: 0.75,
                contributing_retrievers: vec!["semantic".into()],
                graph: None,
            }],
            fail_stage: Some(FailStage::WrongAnswerSupportUnknown),
            recall_trace: None,
            premise: Some(Premise::Contradicted),
            plan_trace: Some(PlanTrace {
                trace_text: "trace evidence".into(),
                total_latency_ms: 1.5,
            }),
            judge_tokens,
            heuristic_fallback: false,
            reader_context_tokens: 0,
        }
    }

    #[test]
    fn question_run_transfer_preserves_error_and_evidence_without_copying_memories() {
        let run = outcome(None);
        let memories = run.retrieved.as_ptr();
        let mut spend = GradingSpend::default();
        spend.push(run.judge_tokens());
        let (record, result) = run.into_record_and_result();
        assert_eq!(spend.total(), None);
        assert_eq!(record.retrieved.as_ptr(), memories);
        assert_eq!(record.retrieved[0].memory_id, "42");
        assert!(matches!(
            record.fail_stage,
            Some(FailStage::WrongAnswerSupportUnknown)
        ));
        assert_eq!(record.premise, Some(Premise::Contradicted));
        let json = serde_json::to_value(&record).expect("serialize question record");
        assert_eq!(json["premise"], "contradicted");
        assert_eq!(record.plan_trace.unwrap().trace_text, "trace evidence");
        assert_eq!(result.question_id, "q1");
        assert_eq!(record.result.question_id, result.question_id);
        assert_eq!(record.result.judge_reasoning, "read refused");
        assert!(result.retrieval_failed);
    }

    #[test]
    fn question_run_transfer_keeps_measured_zero_distinct_from_unknown() {
        for expected in [Some(0), Some(9), None] {
            let run = outcome(expected);
            let mut spend = GradingSpend::default();
            spend.push(run.judge_tokens());
            let (_record, result) = run.into_record_and_result();
            assert_eq!(spend.total(), expected);
            assert_eq!(result.answer_kind, AnswerKind::Error);
        }
    }
}
