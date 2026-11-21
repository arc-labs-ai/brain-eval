//! Shared adapter layer — talks to a `brain-server`, either process
//! (Docker-managed) or connection (SDK client + admin key minting).
//!
//! Used by both surfaces: [`crate::bench`] (per-question benchmarks) and
//! [`crate::blackbox`] (whole-server suites).
//!
//! - [`auth`]    — admin-plane data key minting (`KeyMinter`) + the
//!   redacting [`auth::Secret`] newtype.
//! - [`admin`]   — a bare-HTTP client for the operator admin plane
//!   (audit / rebuild routes the SDK does not surface).
//! - [`harness`] — a connected client + convenience ENCODE/RECALL helpers.
//! - [`limits`]  — wire ceilings the server imposes, chiefly the RECALL
//!   `max_results` cap it clamps to silently.
//! - [`metrics`] — Prometheus `/metrics` scraping.
//! - [`server`]  — Docker-managed `brain-server` lifecycle.
//! - [`turn`]    — [`turn::TurnRecord`], the one conversation turn every
//!   surface writes into the harness.

pub mod admin;
pub mod auth;
pub mod drain;
pub mod harness;
pub mod limits;
pub mod metrics;
pub mod server;
pub mod turn;

pub use admin::{AdminClient, AdminError, AdminResponse};
pub use auth::{KeyMinter, MintError, Secret};
pub use harness::{BrainEvalHarness, HarnessError, IngestOutcome, RecallOutcome};
pub use metrics::{PrometheusMetrics, DEFAULT_METRICS_PORT, ENV_METRICS_PORT};
pub use server::{remove_volume, DockerServerOpts, ServerError, ServerHandle};
pub use turn::TurnRecord;
