//! The crate's single integration-test binary.
//!
//! Cargo compiles every `.rs` directly under `tests/` as its own test binary,
//! each linking the whole crate again. One root keeps that to a single link and
//! leaves `tests/` with one file. nextest still isolates every test in its own
//! process, so neither parallelism nor the `live` profile's `test-threads = 1`
//! changes, and nothing selects a test binary by name.
//!
//! The suites live under `tests/suites/` because `mod x;` in a crate root
//! resolves against the root's own directory, not against a folder named after
//! the root — so a nested module is what keeps this file alone at the top.

mod suites;
