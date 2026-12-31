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
        session_id: 0,
        role: "user".to_owned(),
        content: "i moved to berlin".to_owned(),
        source_context: None,
    };
    assert_eq!(turn.role, "user");
}

fn src_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

/// The production code of a file: line comments removed, and nothing from
/// the first inline `#[cfg(test)]` module on, which by convention closes the
/// file.
fn production_code(source: &str) -> String {
    let code = code_only(source);
    let lines: Vec<&str> = code.lines().collect();
    let tests_at = lines.iter().enumerate().position(|(at, line)| {
        let line = line.trim();
        (line.starts_with("#[cfg(test)]") || line.starts_with("#[cfg(all(test"))
            && lines[at + 1..]
                .iter()
                .map(|next| next.trim())
                .find(|next| !next.starts_with("#["))
                .is_some_and(|next| next.starts_with("mod ") && next.ends_with('{'))
    });
    lines[..tests_at.unwrap_or(lines.len())].join("\n")
}

/// A file holding only tests: `tests.rs`, `*_tests.rs` or under a `tests/`
/// directory.
fn is_test_file(rel: &Path) -> bool {
    rel.components().any(|part| part.as_os_str() == "tests")
        || rel
            .file_stem()
            .and_then(|stem| stem.to_str())
            .is_some_and(|stem| stem == "tests" || stem.ends_with("_tests"))
}

/// The domain is pure values: it names no other module of the crate, so
/// it cannot reach a client, a model provider, the engine or the
/// configuration, and it never reads the process environment.
#[test]
fn the_domain_names_no_other_layer_and_reads_no_environment() {
    let root = src_dir().join("domain");
    let files = rust_sources(&root);
    assert!(
        files.iter().any(|f| f == Path::new("target.rs")),
        "the walk missed the domain: {files:?}"
    );
    let mut offenders = BTreeSet::new();
    for rel in files {
        let source = std::fs::read_to_string(root.join(&rel)).expect("readable source file");
        let code = code_only(&source);
        let other_layer = code
            .match_indices("crate::")
            .any(|(at, _)| !code[at..].starts_with("crate::domain"));
        if other_layer || code.contains("std::env") || code.contains("env::var") {
            offenders.insert(rel.to_string_lossy().replace('\\', "/"));
        }
    }
    assert!(
        offenders.is_empty(),
        "the domain may name only itself and never the environment; these files do not: {offenders:?}"
    );
}

/// Files whose production code may read an environment variable: the
/// configuration's environment layer (settings and secrets by name), the
/// run folder's build identity, and the black-box server harness.
const ENVIRONMENT_READERS: &[&str] = &["config/layers/env.rs", "run/folder.rs", "blackbox/"];

/// Every other module takes its environment as a value built once by the
/// configuration, so a run's inputs are the ones its plan shows.
#[test]
fn only_the_configuration_reads_environment_variables() {
    let root = src_dir();
    let files = rust_sources(&root);
    assert!(
        files.iter().any(|f| f == Path::new("config/layers/env.rs")),
        "the walk missed the environment layer: {files:?}"
    );
    let mut offenders = BTreeSet::new();
    for rel in files {
        let name = rel.to_string_lossy().replace('\\', "/");
        if is_test_file(&rel) || ENVIRONMENT_READERS.iter().any(|ok| name.starts_with(ok)) {
            continue;
        }
        let source = std::fs::read_to_string(root.join(&rel)).expect("readable source file");
        let code = production_code(&source);
        if ["env::var", "env::home_dir", "use std::env"]
            .iter()
            .any(|read| code.contains(read))
        {
            offenders.insert(name);
        }
    }
    assert!(
        offenders.is_empty(),
        "these files read the environment outside the configuration: {offenders:?}"
    );
}

/// The test-code filter must not hide production reads: a read placed
/// before a file's test module is still found.
#[test]
fn a_read_before_the_test_module_is_production_code() {
    let source = "fn f() { std::env::var(\"X\"); }\n#[cfg(test)]\nmod tests {\n    fn g() { std::env::var(\"Y\"); }\n}\n";
    let code = production_code(source);
    assert!(code.contains("env::var(\"X\")"));
    assert!(!code.contains("env::var(\"Y\")"));
}
