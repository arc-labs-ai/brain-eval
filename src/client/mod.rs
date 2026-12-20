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
//! - [`clamp_top_k`] and [`MAX_RECALL_RESULTS`] — the server's RECALL cap,
//!   applied before recording the configured request depth.
//! - [`metrics`] — Prometheus `/metrics` scraping.
//! - [`server`]  — Docker-managed `brain-server` lifecycle.
//! - [`gateway`] — the hosted gateway: dashboard provisioning and space-key
//!   verification.
//! - [`turn`]    — [`turn::TurnRecord`], the one conversation turn every
//!   surface writes into the harness.

pub mod admin;
pub mod auth;
pub mod drain;
mod environment;
pub mod gateway;
pub mod harness;
mod limits;
mod llm_credential;
pub mod metrics;
pub mod server;
pub mod turn;

pub use admin::{AdminClient, AdminError, AdminResponse};
pub use auth::{KeyMinter, MintError, Secret};
pub use environment::Environment;
pub use harness::{BrainEvalHarness, HarnessError, IngestOutcome, RecallOutcome};
pub use limits::{clamp_top_k, MAX_RECALL_RESULTS};
pub use llm_credential::{
    CredentialError, CredentialRegistrar, NamespaceLlmCredential, ProviderDialect,
};
pub use metrics::{PrometheusMetrics, DEFAULT_METRICS_PORT, ENV_METRICS_PORT};
pub use server::{remove_volume, DockerServerOpts, ServerError, ServerHandle, ServiceBinding};
pub use turn::TurnRecord;
