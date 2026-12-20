//! Every integration suite, as one module each.
//!
//! Fixtures resolve through `CARGO_MANIFEST_DIR`, so this nesting does not
//! affect their paths. The `*_live` suites are `#[ignore]`d and each boots its
//! own container, so they run only under `--run-ignored ignored-only` on the
//! single-threaded `live` profile.

mod basic_e2e;
mod benchmark_surface;
mod cli_help;
mod config_characterisation;
mod config_refusals;
mod durability;
mod layering;
mod longmemeval_loader;
mod membership_invariants;
mod run_contract;
mod runner_e2e;
mod scale_smoke;
mod server_boot;
mod system_scenarios;
mod typed_graph_external;
mod typed_graph_scaffolds;

// Container-booting suites: `#[ignore]`d, single-threaded, `--profile live`.
mod admin_live;
mod chaos_live;
mod eval_guards_live;
mod invariants_live;
mod regression_live;
mod soak_live;
mod storage_live;
mod throughput_live;
mod typed_graph_live;
