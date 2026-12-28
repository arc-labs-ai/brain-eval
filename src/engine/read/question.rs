//! One question through recall, synthesis and both judges.

use std::io;

use tracing::warn;

use super::{add_grading_tokens, oracle_cue, QuestionRun};
use crate::bench::config::EvalArm;
use crate::bench::core::benchmark::EvalError;
use crate::bench::core::instance::EvalInstance;
use crate::bench::core::outcome::{AnswerKind, JudgeResult, QuestionResult, SupportGrade, Verdict};
use crate::bench::score::{EvidenceRanks, TurnMemories};
use crate::bench::synthesize::prompt::support_judge_context;
use crate::bench::synthesize::{checked_support_context, SynthOutput};
use crate::client::harness::{HarnessError, RecallOutcome};
use crate::engine::EvalRunner;
use crate::report::run_report::{FailStage, RetrievedMemory};
use crate::report::shape::top_k_violation;
use crate::run::{Event, Failure, SpaceJournal, Unit};
use brain_db_sdk::wire::types::{AnswerShapeWire, Paths, RecallTrace, Sets};

#[derive(Debug, thiserror::Error)]
enum RecallFailure {
    #[error(transparent)]
    Native(#[from] HarnessError),
    #[error("recall returned {delivered} passages for a grant of {granted}")]
    PageOverGrant { delivered: usize, granted: u32 },
}

fn reader_page_grant(delivered: usize, granted: u32) -> Result<(), RecallFailure> {
    if top_k_violation(delivered, granted) {
        return Err(RecallFailure::PageOverGrant { delivered, granted });
    }
    Ok(())
}

fn restored_page_grant(
    delivered: usize,
    granted: u32,
    checkpoint: impl FnOnce() -> String,
) -> io::Result<()> {
    reader_page_grant(delivered, granted).map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("incompatible checkpoint {}: {error}", checkpoint()),
        )
    })
}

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
    let grant = runner.config.top_k();
    let recovered = match evidence {
        Some((journal, question)) => {
            let completed = || checkpoint("question", question);
            if let Some(run) = journal.find::<QuestionRun>(completed()).await? {
                let delivered = run
                    .retrieved
                    .len()
                    .max(run.result.memories_retrieved)
                    .max(run.result.retrieved_memory_contents.len());
                restored_page_grant(delivered, grant, completed)?;
                return Ok(run);
            }
            let recalled = || checkpoint("recall", question);
            let page = journal
                .find::<(RecallOutcome, Option<Box<RecallTrace>>)>(recalled())
                .await?;
            if let Some((outcome, _)) = &page {
                restored_page_grant(outcome.memories.len(), grant, recalled)?;
            }
            page
        }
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
                    paths: Default::default(),
                    checked_answer: None,
                    premise: None,
                    denial: None,
                    degraded: None,
                    latency_ms: 0,
                },
                None,
            )),
            EvalArm::Measured => {
                harness
                    .recall_measured(
                        &instance.question,
                        grant,
                        full_trace,
                        window,
                        runner.config.measured_recall_want(),
                    )
                    .await
            }
            EvalArm::Oracle => harness
                .recall_with_trace(oracle_cue(instance), grant, false, window)
                .await
                .map(|(outcome, _)| (outcome, None)),
            EvalArm::Shuffled => harness
                .recall_with_trace(
                    shuffled_instance.map_or(instance.question.as_str(), oracle_cue),
                    grant,
                    false,
                    window,
                )
                .await
                .map(|(outcome, _)| (outcome, None)),
        };

        drop(slot);
        let recall = recall
            .map_err(RecallFailure::from)
            .and_then(|(outcome, trace)| {
                reader_page_grant(outcome.memories.len(), grant)?;
                Ok((outcome, trace))
            });
        match (recall, evidence) {
            (Ok(page), Some((journal, question))) => Ok(journal
                .save_evidence(checkpoint("recall", question), page)
                .await?),
            (recall, _) => recall,
        }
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
        memories_retrieved,
        sets,
        paths,
        checked_answer,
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
            let retrieval_only = runner.config.retrieval_only();
            let reader_context = checked_support_context(&outcome, retrieval_only).or_else(|| {
                support_judge_context(
                    &outcome.memories,
                    &outcome.sets,
                    if outcome.denial.is_some() {
                        &[]
                    } else {
                        &outcome.paths
                    },
                    outcome.memories.len(),
                    retrieval_only,
                )
            });
            (
                answer_kind,
                retrieved,
                outcome.memories.len(),
                outcome.sets,
                outcome.paths,
                outcome.checked_answer,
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
            // Keep the returned count for contract reporting even when the page is rejected.
            let memories_retrieved = match e {
                RecallFailure::PageOverGrant { delivered, .. } => delivered,
                RecallFailure::Native(_) => 0,
            };
            (
                AnswerKind::Error,
                Vec::new(),
                memories_retrieved,
                Sets::default(),
                Paths::default(),
                None,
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
        paths,
        checked_answer,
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

#[cfg(test)]
mod tests {
    use super::{restored_page_grant, RecallFailure};

    #[test]
    fn reader_page_grant() {
        for delivered in [0, 4, 10] {
            assert!(super::reader_page_grant(delivered, 10).is_ok());
        }
        assert!(matches!(
            super::reader_page_grant(11, 10),
            Err(RecallFailure::PageOverGrant {
                delivered: 11,
                granted: 10,
            })
        ));
    }

    #[test]
    fn reader_page_grant_on_restore() {
        for name in ["question-measured-0.json", "recall-measured-0.json"] {
            assert!(restored_page_grant(10, 10, || name.to_owned()).is_ok());
            let error = restored_page_grant(11, 10, || name.to_owned()).unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
            assert_eq!(
                error.to_string(),
                format!(
                    "incompatible checkpoint {name}: recall returned 11 passages for a grant of 10"
                )
            );
        }
    }
}
