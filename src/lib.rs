//! # brain-eval
//!
//! Evaluation and benchmarking for the Brain cognitive substrate.
//!
//! ## What this is
//!
//! A client-side test rig that talks to a running `brain-server` over
//! the wire via [`brain_db_sdk::BrainClient`]. Drives a benchmark dataset
//! through the cognitive ops loop (ENCODE → RECALL), judges answers
//! against ground truth, and produces a `BenchmarkReport` in JSON / text
//! form.
//!
//! ## Layout — surface first
//!
//! One shared adapter layer, and two independent surfaces built on top of
//! it:
//!
//! | Module        | What it is                                        |
//! |---------------|----------------------------------------------------|
//! | [`client`]    | Shared adapter layer: connects to and drives a `brain-server` (auth, harness, metrics, the Docker-managed server handle). Used by both surfaces below. |
//! | [`mod@bench`] | Surface (A): per-question dataset benchmarking — datasets, scoring, reporting, run orchestration. |
//! | [`blackbox`]  | Surface (B): whole-server black-box suites — scale/load, durability + chaos scenarios, the v1.0 acceptance gate, long-running soak. |
//! | [`llm`]      | Shared LLM HTTP client, compiled unconditionally: the runner and the server lifecycle resolve the configured model and its provider whether or not the `live-llm` feature is on. The feature gates the judge and answer synthesis. |
//!
//! ## Quick start
//!
//! ```no_run
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! use brain_eval::bench::datasets::smoke::SmokeBenchmark;
//! use brain_eval::client::ServerHandle;
//! use brain_eval::config::{process_environment, RunConfig};
//! use brain_eval::engine::{checked_service, EvalRunner, RunInputs};
//!
//! let server = ServerHandle::external("127.0.0.1:9090".parse()?, &process_environment());
//! let config = RunConfig::for_server(&server.service_binding().await?)
//!     .set("select.limit", "all")
//!     .build()?;
//! let (service, pools) = checked_service(&config).await?;
//! let runner = EvalRunner::new(&RunInputs::from_config(&config)?, service)?.with_pools(pools);
//! let report = runner.run(&SmokeBenchmark).await?;
//! match report.metrics.accuracy {
//!     Some(accuracy) => println!("accuracy: {accuracy:.3}"),
//!     None => println!("accuracy: not measured"),
//! }
//! # Ok(()) }
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]
// docs.rs is where a reader meets this crate, and nothing was checking it:
// eight warnings had accumulated — four links to private items (which rustdoc
// renders as no link at all), two real links missing their path, and two names
// that are ambiguous because a module and a macro share them. Denying the whole
// group is affordable because the group is clean, measured with
// `-W rustdoc::all` rather than assumed. Declared here beside the other lint
// attributes rather than as a `[lints]` table, to keep one mechanism in this
// crate; CI supplies the `cargo doc` invocation, without which these levels
// cannot fire at all.
#![deny(rustdoc::all)]
#![allow(clippy::module_name_repetitions)]

pub mod bench;
pub mod blackbox;
pub mod client;
/// Shared LLM configuration and HTTP client backing credential provisioning,
/// the `live-llm` judge, and answer synthesis paths.
pub mod llm;

/// One use case per verb: plan, run, resume and the run inspections.
pub mod app;
/// The command line: verbs and their flags.
pub mod cli;
/// Layered configuration for the evaluator CLI.
pub mod config;
/// Run domain values: target, selection, scoring, repetition, trace and
/// methodology.
pub mod domain;
/// Run-time sizing decisions that need I/O.
pub mod engine;
pub mod report;
/// Durable evaluation run identity, journal, and snapshots.
pub mod run;
