//! One question through recall, synthesis and both judges.

use tracing::warn;

use super::{add_grading_tokens, oracle_cue, QuestionRun};
use crate::bench::config::EvalArm;
use crate::bench::core::benchmark::EvalError;
use crate::bench::core::instance::EvalInstance;
use crate::bench::core::outcome::{AnswerKind, JudgeResult, QuestionResult, SupportGrade, Verdict};
use crate::bench::score::{EvidenceRanks, TurnMemories};
use crate::bench::synthesize::prompt::support_judge_context;
use crate::bench::synthesize::SynthOutput;
use crate::client::harness::RecallOutcome;
use crate::engine::EvalRunner;
use crate::report::run_report::{FailStage, RetrievedMemory};
use crate::run::{Event, Failure, SpaceJournal, Unit};
use brain_db_sdk::wire::types::{AnswerShapeWire, Sets};

#[allow(clippy::too_many_arguments)]
pub async fn run_question(
    runner: &EvalRunner,
    space: &crate::engine::scheduler::SettledSpace<'_>,
    scheduler: &crate::engine::scheduler::Scheduler,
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
    turn_memories: &TurnMemories,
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
        let window = runner.config.question_window(instance);
        let recall = match arm {
            EvalArm::None => Ok((
                RecallOutcome {
                    shape: AnswerShapeWire::Empty,
                    memories: Vec::new(),
                    sets: Default::default(),
                    premise: None,
                    denial: None,
                    degraded: None,
                    latency_ms: 0,
                },
                None,
            )),
            EvalArm::Measured => {
                harness
                    .recall_with_trace(
                        &instance.question,
                        runner.config.top_k(),
                        full_trace,
                        window,
                    )
                    .await
            }
            EvalArm::Oracle => harness
                .recall_with_trace(oracle_cue(instance), runner.config.top_k(), false, window)
                .await
                .map(|(outcome, _)| (outcome, None)),
            EvalArm::Shuffled => harness
                .recall_with_trace(
                    shuffled_instance.map_or(instance.question.as_str(), oracle_cue),
                    runner.config.top_k(),
                    false,
                    window,
                )
                .await
                .map(|(outcome, _)| (outcome, None)),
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
        sets,
        read_latency_ms,
        retrieval_failed,
        system_answer,
        synth_tokens,
        reader_context_tokens,
        reader_context,
        recall_trace,
        premise,
        recall_degraded,
        evidence_ranks,
    ) = match recall {
        Ok((outcome, trace)) => {
            let answer_kind = outcome.answer_kind();
            let evidence_ranks = EvidenceRanks::rank(
                &turn_memories.holding(instance.evidence.turn_refs()),
                outcome.memories.iter().map(|memory| memory.memory_id),
            );
            let premise = outcome.premise;
            let recall_degraded = outcome.degraded;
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
            let synth = if runner.config.retrieval_only() {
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
                &outcome.sets,
                runner.config.top_k() as usize,
                runner.config.retrieval_only(),
            );
            (
                answer_kind,
                retrieved,
                outcome.sets,
                latency,
                false,
                synth.answer,
                synth.tokens,
                synth.reader_context_tokens,
                reader_context,
                trace,
                premise,
                recall_degraded,
                evidence_ranks,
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
                Sets::default(),
                0,
                true,
                String::new(),
                None,
                0,
                None,
                None,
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
        Ok::<_, EvalError>(if runner.config.retrieval_only() || retrieval_failed {
            let verdict = if runner.config.retrieval_only() {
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
        Ok::<_, EvalError>(if retrieval_failed || runner.config.retrieval_only() {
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
    let fail_stage = if retrieval_failed || runner.config.retrieval_only() {
        None
    } else {
        FailStage::attribute(
            matches!(judged.verdict, Verdict::Correct),
            memories_retrieved,
            evidence_ranks.as_ref(),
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
        recall_degraded,
        evidence_ranks,
    };
    let run = QuestionRun {
        result,
        retrieved,
        sets,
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
