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

use crate::client::auth::KeyMinter;
use crate::client::harness::{BrainEvalHarness, HarnessError};

mod read;
mod render;
#[cfg(test)]
mod stage_completion_tests;
pub mod staged;
#[cfg(test)]
mod tests;
mod write;

use read::{probe_read, render_recall_trace};
use render::{answer_kind_name, verdict_word};
use write::{export_graph, probe_write};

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
