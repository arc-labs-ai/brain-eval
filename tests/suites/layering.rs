//! The crate's layering rule, enforced instead of described.
//!
//! `client` is the base layer: both surfaces are built on top of it, so it
//! may not reach up into `bench`. `drain`, `server`, `metrics`, `auth` and
//! `admin` all honour that; `harness` did not, which is how the one
//! conversation-turn type the harness encodes came to live in
//! `bench::core::instance`.
//!
//! Nothing in the compiler can state the rule — `bench` and `client` are
//! modules of one crate, and a module may name any other. So the test reads
//! the crate's own source under `CARGO_MANIFEST_DIR` and looks for the paths
//! themselves. Line comments are stripped first: a module doc may name
//! `crate::bench` to say who the layer serves, and that is prose, not a
//! dependency. Block comments are not stripped — this crate's source does
//! not use them.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Files under `src/client/` permitted to name `crate::bench`, by path
/// relative to `src/client/`.
///
/// Empty, and it stays empty: `client` is the base layer, so an entry here is
/// a layer violation someone has decided to tolerate. Adding one needs the
/// same argument as deleting the rule.
const PERMITTED: &[&str] = &[];

fn client_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/client")
}

/// Every `.rs` file under `root`, as a path relative to `root`.
fn rust_sources(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("read {dir:?}: {e}"));
        for entry in entries {
            let path = entry.expect("readable dir entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                let rel = path
                    .strip_prefix(root)
                    .expect("walked path is under root")
                    .to_path_buf();
                found.push(rel);
            }
        }
    }
    found.sort();
    found
}

/// The file's code with every line comment removed.
fn code_only(source: &str) -> String {
    source
        .lines()
        .map(|line| match line.find("//") {
            Some(at) => &line[..at],
            None => line,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Walking must actually reach the nested modules, or the rule is enforced
/// over an empty set and the test is decoration. `harness/stages.rs` is the
/// deepest file the rule currently concerns.
#[test]
fn the_walk_reaches_nested_client_modules() {
    let files = rust_sources(&client_dir());
    assert!(
        files.len() > 10,
        "expected the whole client layer, found {} files: {files:?}",
        files.len()
    );
    for expected in ["mod.rs", "turn.rs", "harness/mod.rs", "harness/stages.rs"] {
        assert!(
            files.iter().any(|f| f == Path::new(expected)),
            "{expected} missing from the walk: {files:?}"
        );
    }
}

#[test]
fn client_does_not_reach_up_into_bench() {
    let root = client_dir();
    let mut offenders = BTreeSet::new();
    for rel in rust_sources(&root) {
        let source = std::fs::read_to_string(root.join(&rel)).expect("readable source file");
        if code_only(&source).contains("crate::bench") {
            offenders.insert(rel.to_string_lossy().replace('\\', "/"));
        }
    }
    let permitted: BTreeSet<String> = PERMITTED.iter().map(|p| (*p).to_owned()).collect();
    let unexpected: Vec<&String> = offenders.difference(&permitted).collect();
    assert!(
        unexpected.is_empty(),
        "client is the base layer and may not name crate::bench; \
         these files do: {unexpected:?}"
    );
}

/// The turn record the harness encodes is a `client` type. A `bench` path to
/// it would not compile, which is the point of naming it here.
#[test]
fn the_turn_record_lives_in_client() {
    let turn = brain_eval::client::turn::TurnRecord {
        speaker: None,
        session_id: 0,
        role: "user".to_owned(),
        content: "i moved to berlin".to_owned(),
        occurred_at_unix_nanos: None,
    };
    assert_eq!(turn.role, "user");
}
