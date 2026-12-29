//! Surface (B): whole-server black-box suites.
//!
//! Drives a real `brain-server` (via [`crate::client`]) through scale,
//! durability, chaos, and long-soak scenarios that don't fit the
//! per-question [`crate::bench`] pipeline shape.
//!
//! - [`scale`]      — latency + sustained-throughput load generation.
//! - [`system`]     — behavioural scenarios (isolation, encode/recall/forget,
//!   durability, chaos, typed-graph) asserting end-to-end substrate contracts.
//! - [`acceptance`] — composes `scale` + `system` + [`crate::bench`] into the
//!   v1.0 acceptance gate — one pass/fail report.
//! - [`soak`]       — sustained mixed workload over a long window, sampling
//!   for error/recall/latency drift.
//!
//! Every suite here returns its report and gates nothing itself: the exit
//! code is the caller's decision, which for all of them is the `brain-eval`
//! binary.

mod latency;
mod marker;

pub mod acceptance;
pub mod scale;
pub mod soak;
pub mod system;

/// Store a durable memory in the client's space before creating graph evidence.
async fn seed_evidence(
    client: &brain_db_sdk::BrainClient,
    text: &str,
) -> Result<[u8; 16], brain_db_sdk::BrainError> {
    let request = brain_db_sdk::EncodeBuilder::new(text).build();
    let response = client
        .encode(&request, &brain_db_sdk::CallOptions::default())
        .await?;
    Ok(response.value.memory_id.to_be_bytes())
}

#[cfg(test)]
mod tests {
    /// Every suite this surface exports must be named in the module doc. A
    /// suite missing from it is invisible to a reader choosing which to run.
    #[test]
    fn the_module_doc_names_every_exported_suite() {
        let source = include_str!("mod.rs");
        let doc = source
            .lines()
            .filter_map(|line| line.trim_start().strip_prefix("//!"))
            .collect::<Vec<_>>()
            .join("\n");
        let declared: Vec<&str> = source
            .lines()
            .filter_map(|line| line.trim().strip_prefix("pub mod "))
            .filter_map(|rest| rest.strip_suffix(';'))
            .collect();

        // The scan itself has to see the declarations, or the rule is
        // enforced over an empty set.
        assert!(declared.contains(&"system"), "the scan found {declared:?}");

        for name in declared {
            assert!(
                doc.contains(&format!("[`{name}`]")),
                "suite `{name}` is exported but not named in the module doc"
            );
        }
    }
}
