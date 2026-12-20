use super::confidence::T_CONF;
use super::contradiction::T_CONTRA;
use super::extraction::{T_EXTRACT, T_GUARD};
use super::fuzzy::T_FUZZY;
use super::schema::T_SCHEMA;
/// Each scaffold is identified in a report by its name alone, and a live
/// run prints all six together: two sharing a name would be
/// indistinguishable in the output the observation is read from.
#[test]
fn scaffold_names_are_distinct() {
    let names = [T_SCHEMA, T_CONTRA, T_FUZZY, T_CONF, T_EXTRACT, T_GUARD];
    let mut sorted: Vec<&str> = names.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), names.len());
}

/// The `tg_scaffold_` prefix is what separates an advisory observation
/// from a gated typed-graph scenario in a report line.
#[test]
fn every_scaffold_name_carries_the_scaffold_prefix() {
    for name in [T_SCHEMA, T_CONTRA, T_FUZZY, T_CONF, T_EXTRACT, T_GUARD] {
        assert!(
            name.starts_with("tg_scaffold_"),
            "{name} is not marked as a scaffold"
        );
    }
}
