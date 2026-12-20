//! Deferred §19/06 scenario scaffolds — compiling, wired, and runnable, but
//! **observe-only** for the parts whose exact server behaviour isn't yet a
//! gated contract.
//!
//! These cover the items Wave 3/4 deferred because gating them without a live
//! run would bake in an unverified assumption. Each scaffold:
//!
//! - hard-asserts the *safe* invariants it is confident about (lossless
//!   storage, well-formed responses, the spec-grounded direction of a
//!   transition), and
//! - records the *flagged*, behaviour-dependent observation via
//!   `ScenarioOutcome::advisory`, which prints but never fails the acceptance
//!   gate.
//!
//! Run them live to turn each advisory observation into a real gate:
//!
//! ```bash
//! BRAIN_EVAL_ENDPOINT=127.0.0.1:9090 BRAIN_EVAL_ADMIN_SECRET=... \
//!   cargo test --test typed_graph_scaffolds -- --ignored --nocapture
//! ```
//!
//! Kept out of [`super::run_typed_graph_scenarios`] on purpose: the acceptance
//! gate stays composed only of confident scenarios. See
//! [`run_typed_graph_scaffolds`].
//!
//! ## Flagged assumptions (confirm on a live run)
//! - **#7 schema transition**: an explicit `STATEMENT_CREATE` on an *undeclared*
//!   predicate is rejected (CLAUDE.md: explicit typed-graph creates on an
//!   undeclared type are rejected loudly). The exact error is observed, not
//!   asserted. Also assumes a user predicate is referenced as `<ns>:<name>`.
//! - **#10 contradiction**: two opposing Facts on a non-stateful predicate both
//!   persist (lossless); whether the server *detects/flags* the contradiction
//!   is observed.
//! - **#11 fuzzy/embedding tiers**: a near-miss name resolves via some tier;
//!   the tier/outcome is observed, not gated (thresholds aren't a client
//!   contract).
//! - **#8 confidence/schema-version**: the stored confidence and stamped
//!   schema_version are observed; the aggregation formula and stale-schema
//!   flagging are not gated.
//! - **#12 extraction tiers / #13 guardrails**: extraction is async and its
//!   cache/budget/queue metrics need a metrics scrape; the graph output is
//!   observed for presence and schema-shape, not gated.

use crate::blackbox::system::ScenarioOutcome;
use crate::client::server::ServerHandle;

mod confidence;
mod contradiction;
mod extraction;
mod fuzzy;
mod schema;
#[cfg(test)]
mod tests;

pub use confidence::confidence_and_schema_version;
pub use contradiction::statement_contradiction;
pub use extraction::{extraction_guardrails_observe, extraction_tier_observe};
pub use fuzzy::resolution_fuzzy_tiers;
pub use schema::schema_transition;

/// Run every deferred scaffold against `server`. Sibling of
/// [`super::run_typed_graph_scenarios`], but its outcomes are advisory: a live
/// run prints them for confirmation and they never fail the acceptance gate.
pub async fn run_typed_graph_scaffolds(server: &ServerHandle) -> Vec<ScenarioOutcome> {
    vec![
        schema_transition(server).await,
        statement_contradiction(server).await,
        resolution_fuzzy_tiers(server).await,
        confidence_and_schema_version(server).await,
        extraction_tier_observe(server).await,
        extraction_guardrails_observe(server).await,
    ]
}
