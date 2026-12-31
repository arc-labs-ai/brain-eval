//! The READ half of the probe: one controlled RECALL and its trace.

use brain_db_sdk::wire::types::{MemoryResult, RecallTrace, RecallTraceLaneBudget};
use brain_db_sdk::{CallOptions, RecallBuilder};

use crate::bench::synthesize::evidence::claim_line;
use crate::client::harness::{answer_kind, BrainEvalHarness};

use super::render::{answer_kind_name, plural, render_rows, token_in, StageRow};
use super::{ProbeError, EXPECT_EMPLOYER, READ_QUESTION, WRITE_SUBJECT};

pub async fn probe_read(harness: &BrainEvalHarness) -> Result<bool, ProbeError> {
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
                    .claims
                    .iter()
                    .any(|claim| token_in(&claim_line(claim), EXPECT_EMPLOYER))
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

pub fn render_recall_trace(trace: Option<&RecallTrace>) {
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
    for part in &trace.diagnostics.omitted_evidence {
        println!("    evidence omitted by a read fault: {part:?}");
    }
}

/// One line per multihop lane budget row, named by the lane's wire name
/// (`hype` is the answered-question lane) and its statement bucket.
pub fn lane_budget_lines(rows: &[RecallTraceLaneBudget]) -> Vec<String> {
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
