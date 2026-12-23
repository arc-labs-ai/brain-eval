//! One read's per-stage record, the focused tracer and the graded read.

use brain_db_sdk::{CallOptions, RecallBuilder};

use crate::bench::core::instance::EvalInstance;
use crate::bench::core::outcome::Verdict;
use crate::bench::core::AskedAt;
use crate::bench::probe::{answer_kind_name, render_recall_trace};
use crate::bench::synthesize::evidence::{claim_line, facet_block};
use crate::bench::synthesize::synthesize_answer;
use crate::client::harness::BrainEvalHarness;

use super::{ProbeError, EPISODIC_CAP};

/// One read's per-stage record.
pub struct ReadRecord {
    pub r8_answered: bool,
    pub verdict: Verdict,
    pub fail_stage: Option<&'static str>,
}

impl ReadRecord {
    pub fn render(&self, inst: &EvalInstance) -> String {
        let mark = |b: bool| if b { "✓" } else { "✗" };
        let outcome = match self.verdict {
            Verdict::Correct => "PASS".to_string(),
            other => {
                let stage = self.fail_stage.unwrap_or("?");
                let gold = truncate(&inst.answer, 40);
                format!(
                    "{} ← {stage} (gold=\"{gold}\")",
                    if matches!(other, Verdict::Partial) {
                        "PARTIAL"
                    } else {
                        "FAIL"
                    }
                )
            }
        };
        format!(
            "read {:<14} [{:<14}] R8{}  {outcome}",
            truncate(&inst.question_id, 14),
            inst.question_type.tag(),
            mark(self.r8_answered),
        )
    }
}

/// Trace one read through every stage, printing "what we got" at each so a
/// single failure can be diagnosed end to end: the server's own per-stage
/// trace includes the retrievers, fusion and filter chain (R7), the router's shaped answer + returned memory texts (R8),
/// and finally the grade + support verdict. A gold-retrievability probe
/// re-recalls with the gold phrase to test whether the supporting memory is
/// retrievable *at all* — separating "the gold isn't stored/indexed" from
/// "the question just doesn't match it".
pub async fn focus_read(
    harness: &BrainEvalHarness,
    judge: &crate::bench::Judge,
    inst: &EvalInstance,
) -> Result<(), ProbeError> {
    let client = harness.client();
    println!(
        "═══════════════ FOCUS READ: {} ═══════════════",
        inst.question_id
    );
    println!("  question : {}", inst.question);
    println!("  gold     : {}", inst.answer);
    println!("  type     : {}", inst.question_type.tag());
    println!();

    let (recall, trace) = harness
        .recall_with_trace(
            &inst.question,
            EPISODIC_CAP as u32,
            true,
            inst.asked_at.map(AskedAt::time_window),
        )
        .await?;
    render_recall_trace(trace.as_deref());
    println!(
        "  R8 recall: shape={}, {} memories returned:",
        answer_kind_name(recall.answer_kind()),
        recall.memories.len()
    );
    for m in recall.memories.iter().take(8) {
        println!("    · {}", truncate(&m.text, 130));
    }

    // Gold-retrievability probe: can the supporting memory be surfaced by a
    // gold-flavored cue at all? If yes here but no above, it's a
    // question↔memory mismatch, not a storage/index gap.
    let subject = subject_hint(&inst.question);
    let cue = format!("{subject} {}", inst.answer);
    let probe = harness.recall(&cue, 5).await?;
    println!(
        "  gold-retrievability (cue = \"{cue}\"): {} hits",
        probe.memories.len()
    );
    for m in probe.memories.iter().take(3) {
        println!("    · {}", truncate(&m.text, 130));
    }

    let mut hinted = RecallBuilder::new(&inst.question)
        .subject(subject)
        .max_results(EPISODIC_CAP as u32)
        .include_text(true)
        .trace(true);
    if let Some(window) = inst.asked_at.map(AskedAt::time_window) {
        hinted = hinted.time_window(window);
    }
    let frames = client
        .recall_frames(&hinted.build(), &CallOptions::default())
        .await?
        .value;
    println!("  ── subject-hinted RECALL ──");
    if let Some(trace) = frames.last().and_then(|frame| frame.trace.as_ref()) {
        println!(
            "    statement-sourced promotions: {}",
            trace.assembly.statement_sourced.len()
        );
    }
    for memory in frames.iter().flat_map(|frame| &frame.memories).take(6) {
        for claim in &memory.claims {
            println!("    {}", claim_line(claim));
        }
    }
    if let Some(last) = frames.last() {
        print!("{}", facet_block(&last.facets, "    "));
    }

    // Verdict + support attribution.
    let answer = synthesize_answer(&inst.question, &recall, inst.question_type, EPISODIC_CAP);
    let judged = judge
        .grade(
            &inst.question_id,
            inst.question_type,
            &inst.question,
            &inst.answer,
            &answer,
        )
        .await;
    let retrieved: Vec<String> = recall.memories.iter().map(|m| m.text.clone()).collect();
    let supported = judge
        .grade_support(&inst.question, &inst.answer, &retrieved)
        .await
        .supported;
    println!();
    println!(
        "  verdict  : {:?} | gold-in-retrieved(support-judge) = {:?}",
        judged.verdict, supported
    );
    println!("  synth answer: {}", truncate(&answer, 200));
    Ok(())
}

/// First few capitalized words of the question — a cheap subject cue for the
/// gold-retrievability probe (e.g. "What is Caroline's …" → "Caroline").
fn subject_hint(question: &str) -> String {
    question
        .split_whitespace()
        .filter(|w| w.chars().next().is_some_and(char::is_uppercase))
        .take(2)
        .collect::<Vec<_>>()
        .join(" ")
}

pub async fn staged_read(
    harness: &BrainEvalHarness,
    judge: &crate::bench::Judge,
    inst: &EvalInstance,
) -> Result<ReadRecord, ProbeError> {
    let recall = harness
        .recall_with_trace(
            &inst.question,
            EPISODIC_CAP as u32,
            false,
            inst.asked_at.map(AskedAt::time_window),
        )
        .await?
        .0;
    let r8_answered = !recall.memories.is_empty();

    let answer = synthesize_answer(&inst.question, &recall, inst.question_type, EPISODIC_CAP);
    let judged = judge
        .grade(
            &inst.question_id,
            inst.question_type,
            &inst.question,
            &inst.answer,
            &answer,
        )
        .await;

    // Attribute a non-correct verdict to the stage that lost it. For the
    // hardest case — candidates retrieved and the router answered, but the
    // answer is wrong — ask the support-judge whether the gold was actually
    // in the retrieved context. That splits "retrieval never surfaced the
    // gold" from "context had it but the answer dropped it" — the difference
    // between a retrieval problem and a synthesis problem.
    let fail_stage: Option<&'static str> = match judged.verdict {
        Verdict::Correct => None,
        _ if !r8_answered => Some("abstention (router returned nothing)"),
        _ => {
            let retrieved: Vec<String> = recall.memories.iter().map(|m| m.text.clone()).collect();
            match judge
                .grade_support(&inst.question, &inst.answer, &retrieved)
                .await
                .supported
            {
                Some(true) => Some("answer dropped it (gold WAS retrieved)"),
                Some(false) => Some("retrieval missed the gold"),
                None => Some("wrong answer (support unknown; heuristic judge)"),
            }
        }
    };

    Ok(ReadRecord {
        r8_answered,
        verdict: judged.verdict,
        fail_stage,
    })
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let head: String = s.chars().take(n.saturating_sub(1)).collect();
        format!("{head}…")
    }
}
