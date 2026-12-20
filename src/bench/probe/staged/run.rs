//! The staged run loop: ingest, drain, count and grade each conversation.

use std::collections::BTreeMap;

use brain_db_sdk::{CallOptions, EncodeBuilder};

use crate::bench::core::benchmark::Benchmark;
use crate::bench::core::instance::EvalInstance;
use crate::client::auth::KeyMinter;
use crate::client::harness::BrainEvalHarness;

use super::extraction::{count_graph, extraction_health};
use super::read::{focus_read, staged_read};
use super::rollup::ReadRollup;
use super::{PreparedStagedProbe, ProbeError};

/// Run staged analysis with the judge resolved during preflight.
pub async fn run_prepared_staged(
    prepared: PreparedStagedProbe,
    minter: &KeyMinter,
    endpoint: std::net::SocketAddr,
    metrics_addr: Option<std::net::SocketAddr>,
    reuse_space: Option<[u8; 16]>,
    benchmark: &dyn Benchmark,
    max_questions: Option<usize>,
) -> Result<bool, ProbeError> {
    let PreparedStagedProbe {
        judge,
        focus_qid,
        output_dir,
        env,
    } = prepared;
    println!(
        "brain-eval :: staged probe — per-stage want-vs-got over `{}`",
        benchmark.id()
    );
    println!("  endpoint : {endpoint}");
    // The judge grades read answers: the LLM judge when a `live-llm` build
    // has a provider key, else the heuristic substring grader. LoCoMo's
    // temporal/derived golds need the LLM judge to be scored fairly.
    println!("  judge    : {}", judge.describe());
    if reuse_space.is_some() {
        println!("  mode     : reads-only (reusing a prior ingest; no write)");
    }
    // Compiled-in benchmarks (smoke) ignore the datasets dir; file-backed
    // ones resolve it exactly as a benchmark run does, so a probe and a run
    // read the same corpus.
    let datasets_dir = if benchmark.requires_datasets_dir() {
        let resolved =
            crate::config::datasets_dir(&env).map_err(|e| ProbeError::Load(e.to_string()))?;
        println!("  datasets : {resolved}");
        resolved.path().to_path_buf()
    } else {
        std::path::PathBuf::from(".")
    };
    println!();

    let instances = benchmark
        .load(&datasets_dir)
        .map_err(|e| ProbeError::Load(e.to_string()))?;

    let groups = group_by_conversation(instances);

    let mut report = String::new();
    let mut asked = 0usize;
    let mut agg = ReadRollup::default();
    let mut total_durable = 0usize;
    let mut total_turns = 0usize;

    for (conv, insts) in &groups {
        if max_questions.is_some_and(|m| asked >= m) {
            break;
        }
        // Reuse the given space id (reads-only against a prior ingest) or a
        // fresh one (normal write+read). Data is scoped per (namespace,
        // space), so the reuse id must match the run that wrote the data.
        let space_id = reuse_space.unwrap_or_else(|| *uuid::Uuid::new_v4().as_bytes());
        // Print the space id so a write-then-keep run surfaces the id needed
        // for a later reads-only reuse (`diag probe --reuse-space <id>`).
        println!(
            "  space    : {}",
            uuid::Uuid::from_bytes(space_id).hyphenated()
        );
        let harness = BrainEvalHarness::connect_minted(minter, endpoint, space_id).await?;
        if reuse_space.is_none() {
            harness.create_space().await?;
        }

        // Focused tracer: dump every read stage for one question, then stop.
        // Skips the yield count + the rest of the reads.
        if let Some(fq) = &focus_qid {
            match insts.iter().find(|i| &i.question_id == fq) {
                Some(inst) => focus_read(&harness, &judge, inst).await?,
                None => println!("focus question '{fq}' not found in conversation {conv}"),
            }
            harness.close().await?;
            break;
        }

        // Collect the conversation's user turns — needed for the extraction
        // read-back count whether or not we ingest.
        let sessions = insts.first().map(|i| i.sessions.as_ref()).unwrap_or(&[]);
        let turn_texts: Vec<String> = sessions
            .iter()
            .flat_map(|s| s.turns.iter())
            .filter(|t| t.role == "user" && !t.content.trim().is_empty())
            .map(|t| t.content.clone())
            .collect();
        let turns = turn_texts.len();

        let write_line = if reuse_space.is_some() {
            // ---- reads-only: the write happened in a prior run; skip ingest
            // + drain and just count the graph that is already there. ----
            let yld = count_graph(&harness).await?;
            format!(
                "WRITE [{conv}] REUSED prior ingest ({turns} turns) | extraction: {} entities, {} statements, {} relations",
                yld.entities, yld.statements, yld.relations,
            )
        } else {
            // ---- WRITE: ingest, drain the heavy async pipeline, then count. ----
            let mut durable = 0usize;
            for text in &turn_texts {
                let resp = harness
                    .client()
                    .encode(
                        &EncodeBuilder::new(text.as_str()).build(),
                        &CallOptions::default(),
                    )
                    .await?
                    .value;
                if resp.lsn > 0 && resp.memory_id != 0 && !resp.was_deduplicated {
                    durable += 1;
                }
            }
            total_durable += durable;
            total_turns += turns;

            // Barrier: block until the extraction + statement-embedding
            // metrics plateau, so we count and read a *fully* built graph for
            // every write, not a half-extracted one — the difference between
            // measuring the system and measuring a race.
            // The verdict is not advisory here: everything below this line
            // READS. A read issued past an unsettled pipeline measures a
            // race, and its per-stage report is indistinguishable from one
            // taken off a fully built graph — so stop instead of publishing
            // it.
            if let Some(addr) = metrics_addr {
                println!("  draining write pipeline (waiting for all stages to settle)…");
                crate::client::drain::drain_write_path(addr, conv.as_str())
                    .await
                    .require_settled()?;
            }

            let yld = count_graph(&harness).await?;
            // Per-tier success + drop counts from the server's own metrics —
            // a low yield is attributable to a failed/dropped stage.
            let health = match metrics_addr {
                Some(addr) => extraction_health(addr).await,
                None => String::new(),
            };
            format!(
                "WRITE [{conv}] durable {durable}/{turns} turns | extraction: {} entities, {} statements, {} relations{health}",
                yld.entities, yld.statements, yld.relations,
            )
        };
        println!("{write_line}");
        report.push_str(&write_line);
        report.push('\n');

        // ---- READ: per-question staged analysis + judge. ----
        for inst in insts {
            if max_questions.is_some_and(|m| asked >= m) {
                break;
            }
            asked += 1;
            let rec = staged_read(&harness, &judge, inst).await?;
            agg.record(&rec);
            let line = rec.render(inst);
            println!("  {line}");
            report.push_str("  ");
            report.push_str(&line);
            report.push('\n');
        }

        harness.close().await?;
        println!();
        report.push('\n');

        // Reads-only reuse targets ONE conversation (the space that was
        // ingested). Later groups would reuse the same space, which holds no
        // data for them — so stop after the reused conversation rather than
        // reporting spurious misses.
        if reuse_space.is_some() {
            break;
        }
    }

    // ---- Rollup. ----
    let rollup = format!(
        "rollup: reads {}/{} correct (score {:.3}) | writes {total_durable}/{total_turns} durable\n  read failures by stage: retrieval-missed-gold={}, answer-dropped-it={}, abstention={}, unattributed={}",
        agg.correct,
        agg.total,
        agg.score(),
        agg.fail_retrieval,
        agg.fail_answer_drop,
        agg.fail_abstention,
        agg.fail_wrong,
    );
    println!("{rollup}");
    report.push_str(&rollup);
    report.push('\n');

    write_report(&output_dir, benchmark.id(), &report);

    Ok(agg.correct == agg.total && agg.total > 0)
}

/// Group instances by conversation, preserving encounter order. Instances
/// with no `conversation_id` key on their own `question_id` so each is its
/// own isolated session.
pub fn group_by_conversation(instances: Vec<EvalInstance>) -> BTreeMap<String, Vec<EvalInstance>> {
    let mut groups: BTreeMap<String, Vec<EvalInstance>> = BTreeMap::new();
    for inst in instances {
        let key = inst
            .conversation_id
            .clone()
            .unwrap_or_else(|| inst.question_id.clone());
        groups.entry(key).or_default().push(inst);
    }
    groups
}

/// Write the report text under `dir`. Best-effort — a write failure is
/// logged, not fatal, so the run's stdout still stands.
fn write_report(dir: &str, bench_id: &str, body: &str) {
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let path = format!("{dir}/{bench_id}-staged.txt");
    match std::fs::write(&path, body) {
        Ok(()) => println!("\nreport written: {path}"),
        Err(e) => eprintln!("warning: could not write report to {path}: {e}"),
    }
}
