//! The `Benchmark` trait's surface, enforced instead of described.
//!
//! Every dataset implements this trait, so a method on it that nothing
//! outside the trait reads is a declaration twelve modules pay for and no
//! report can show. `requires_synthesis()` was exactly that for nine
//! datasets: a per-benchmark flag the runner never consulted, because which
//! synthesizer runs is a property of the process (`live-llm` plus a provider
//! key), never of the benchmark.
//!
//! Nothing in the compiler can state the rule — an unused trait method with a
//! default body is legal and silent. So the test reads the crate's own source
//! under `CARGO_MANIFEST_DIR` and looks for a call.
//!
//! WHAT COUNTS AS A READ. A call under `src/`, outside the file that declares
//! the trait and outside every file that implements it. The dataset modules
//! override these methods and test their own overrides; a declaration only
//! they touch is still one the product never reads. Product code that lives
//! beside them, such as the answerability survey in `bench/datasets/`, does
//! count. `tests/` does not count, for the same reason as the implementors.
//!
//! The match is textual, on `.<name>(`, so a method named like an unrelated
//! one elsewhere can be satisfied by that other call. What the rule catches
//! is the failure that actually happened: a name with no call site at all.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The file that declares the trait. Its own text is never a read.
const TRAIT_FILE: &str = "bench/core/benchmark.rs";

/// The text that marks an implementor. Its overrides and its own unit tests
/// are never a read either.
const IMPL_MARKER: &str = "impl Benchmark for";

fn src_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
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

/// The method names declared in `pub trait Benchmark { .. }`.
///
/// Line-based rather than parsed: the trait's items are one `fn` per line at
/// one indent, and the trait ends at the first `}` in column zero.
fn declared_methods(source: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    let mut inside = false;
    for line in source.lines() {
        if line.starts_with("pub trait Benchmark") {
            inside = true;
            continue;
        }
        if !inside {
            continue;
        }
        if line == "}" {
            break;
        }
        if let Some(rest) = line.trim_start().strip_prefix("fn ") {
            if let Some(name) = rest.split('(').next() {
                names.insert(name.to_owned());
            }
        }
    }
    names
}

/// The extraction must actually find the trait's methods, or the rule below
/// is enforced over an empty set and the test is decoration.
#[test]
fn the_declared_method_names_are_found() {
    let source = std::fs::read_to_string(src_dir().join(TRAIT_FILE)).expect("read the trait");
    let methods = declared_methods(&source);
    for expected in [
        "id",
        "display_name",
        "url",
        "signal_metric",
        "load",
        "dataset_files",
        "category_counts",
        "requires_datasets_dir",
    ] {
        assert!(
            methods.contains(expected),
            "expected Benchmark::{expected} among the declared methods, found {methods:?}"
        );
    }
}

/// The walk must reach the nested modules, or a method read only from a
/// subdirectory looks unread.
#[test]
fn the_walk_reaches_the_nested_modules() {
    let files = rust_sources(&src_dir());
    assert!(
        files.len() > 50,
        "expected the whole crate, found {} files",
        files.len()
    );
    for expected in [
        "engine/pass/mod.rs",
        "engine/read/question.rs",
        "bench/probe/staged.rs",
        "bin/brain-eval/main.rs",
    ] {
        assert!(
            files.iter().any(|f| f == Path::new(expected)),
            "walk missed {expected}: {files:?}"
        );
    }
}

/// A `Benchmark` method the product never calls is dead weight every dataset
/// carries, and deleting it is the only honest repair.
#[test]
fn every_benchmark_method_is_read_outside_its_implementors() {
    let root = src_dir();
    let trait_source = std::fs::read_to_string(root.join(TRAIT_FILE)).expect("read the trait");
    let methods = declared_methods(&trait_source);

    let readers: Vec<(PathBuf, String)> = rust_sources(&root)
        .into_iter()
        .filter(|rel| rel != Path::new(TRAIT_FILE))
        .map(|rel| {
            let text = std::fs::read_to_string(root.join(&rel))
                .unwrap_or_else(|e| panic!("read {rel:?}: {e}"));
            (rel, text)
        })
        .filter(|(_, text)| !text.contains(IMPL_MARKER))
        .collect();

    for name in &methods {
        let needle = format!(".{name}(");
        assert!(
            readers.iter().any(|(_, text)| text.contains(&needle)),
            "Benchmark::{name} is declared but nothing under src/ calls it outside \
             {TRAIT_FILE} and the implementors — a declaration every dataset carries and no \
             report can show. Read it or delete it."
        );
    }
}
