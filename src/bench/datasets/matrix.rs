//! Offline inventory of every benchmark dataset.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::bench::capability::Capability;
use crate::bench::core::benchmark::{Benchmark, EvalError};

/// One benchmark row in the offline dataset matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatrixRow {
    /// Stable benchmark identifier.
    pub id: String,
    /// Human-readable benchmark name.
    pub name: String,
    /// Whether the loader found and parsed the dataset.
    pub available: bool,
    /// Number of instances available to the runner.
    pub instance_count: Option<usize>,
    /// Question types present in the loaded instances.
    pub question_types: BTreeMap<String, usize>,
    /// Capability axes reached by the loaded instances.
    pub capabilities: BTreeSet<String>,
    /// Short reason for an unavailable dataset.
    pub reason: Option<String>,
    /// Exact path the loader expected when the dataset was unavailable.
    pub expected_path: Option<String>,
}

/// The capability axes reached by at least one available dataset.
#[must_use]
pub fn reachable_capabilities(rows: &[MatrixRow]) -> BTreeSet<String> {
    rows.iter()
        .flat_map(|row| row.capabilities.iter().cloned())
        .collect()
}

/// Every benchmark this crate ships, in matrix order.
///
/// The one registry of them. A dataset absent from here is absent from the
/// offline matrix and from the cross-dataset declaration checks in
/// [`crate::bench::datasets`], so it ships without either.
pub(super) fn all_benchmarks() -> [Box<dyn Benchmark>; 9] {
    [
        Box::new(crate::bench::datasets::smoke::SmokeBenchmark),
        Box::new(crate::bench::datasets::lexical_stress::LexicalStressBenchmark),
        Box::new(crate::bench::datasets::paraphrase_stress::ParaphraseStressBenchmark),
        Box::new(crate::bench::datasets::supersession_stress::SupersessionStressBenchmark),
        Box::new(crate::bench::datasets::rule_execution::RuleExecutionBenchmark),
        Box::new(crate::bench::datasets::dmr::DmrBenchmark),
        Box::new(crate::bench::datasets::longmemeval::LongMemEvalS),
        Box::new(crate::bench::datasets::locomo::LocomoBenchmark),
        Box::new(crate::bench::datasets::beam::BeamBenchmark),
    ]
}

/// Load and inspect every benchmark without contacting a server or ingesting data.
pub fn inspect(datasets_dir: &Path) -> Result<Vec<MatrixRow>, EvalError> {
    let benchmarks = all_benchmarks();

    let mut rows = Vec::with_capacity(benchmarks.len());
    for benchmark in benchmarks {
        match benchmark.load(datasets_dir) {
            Ok(instances) => rows.push(available_row(benchmark.as_ref(), &instances)),
            Err(EvalError::DatasetNotFound { path }) => rows.push(MatrixRow {
                id: benchmark.id().to_owned(),
                name: benchmark.display_name().to_owned(),
                available: false,
                instance_count: None,
                question_types: BTreeMap::new(),
                capabilities: BTreeSet::new(),
                reason: Some("dataset file not found".to_owned()),
                expected_path: Some(path),
            }),
            Err(error) => return Err(error),
        }
    }
    Ok(rows)
}

fn available_row(
    benchmark: &dyn Benchmark,
    instances: &[crate::bench::core::instance::EvalInstance],
) -> MatrixRow {
    let mut question_types = BTreeMap::new();
    let mut capabilities = BTreeSet::new();
    for instance in instances {
        *question_types
            .entry(instance.question_type.tag().to_owned())
            .or_insert(0) += 1;
        capabilities.insert(Capability::from(instance.question_type).id().to_owned());
    }
    MatrixRow {
        id: benchmark.id().to_owned(),
        name: benchmark.display_name().to_owned(),
        available: true,
        instance_count: Some(instances.len()),
        question_types,
        capabilities,
        reason: None,
        expected_path: None,
    }
}

/// Render the matrix as a compact operator-facing report.
pub fn render(rows: &[MatrixRow]) -> String {
    let mut out = String::from("brain-eval :: dataset matrix (offline)\n\n");
    for row in rows {
        if row.available {
            let types = format_counts(&row.question_types);
            let capabilities = row
                .capabilities
                .iter()
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!(
                "{}  AVAILABLE  instances={}  question_types=[{}]  capabilities=[{}]\n",
                row.id,
                row.instance_count.unwrap_or(0),
                types,
                capabilities
            ));
        } else {
            out.push_str(&format!(
                "{}  UNAVAILABLE  reason={}  expected={}\n",
                row.id,
                row.reason.as_deref().unwrap_or("unknown"),
                row.expected_path.as_deref().unwrap_or("unknown")
            ));
        }
    }
    let reachable = reachable_capabilities(rows);
    let reachable_text = Capability::ALL
        .iter()
        .map(|capability| capability.id())
        .filter(|id| reachable.contains(*id))
        .collect::<Vec<_>>()
        .join(", ");
    let unreachable_text = Capability::ALL
        .iter()
        .map(|capability| capability.id())
        .filter(|id| !reachable.contains(*id))
        .collect::<Vec<_>>()
        .join(", ");
    out.push_str(&format!("\ncapability axes reachable: {reachable_text}\n"));
    out.push_str(&format!(
        "capability axes not reachable: {unreachable_text}\n"
    ));
    out
}

fn format_counts(counts: &BTreeMap<String, usize>) -> String {
    counts
        .iter()
        .map(|(kind, count)| format!("{kind}={count}"))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_lists_every_benchmark_including_unavailable_files() {
        let root = std::env::temp_dir().join("brain-eval-matrix-missing");
        let rows = inspect(&root).expect("missing datasets are reportable");
        assert_eq!(rows.len(), 9);
        assert_eq!(rows.iter().filter(|row| row.available).count(), 5);
        assert!(rows.iter().any(|row| row.id == "dmr" && !row.available));
        assert!(rows
            .iter()
            .any(|row| row.id == "longmemeval-s" && !row.available));
        assert!(rows.iter().any(|row| row.id == "locomo" && !row.available));
        assert!(rows.iter().any(|row| row.id == "beam" && !row.available));
        assert!(render(&rows).contains("dmr  UNAVAILABLE"));
    }

    #[test]
    fn corrupt_file_is_still_an_error() {
        // The pid keeps two concurrent `cargo test` invocations apart: a
        // fixed path lets one run delete the dataset the other is loading,
        // and the loser reports a parse error it never wrote.
        let root =
            std::env::temp_dir().join(format!("brain-eval-matrix-corrupt-{}", std::process::id()));
        std::fs::create_dir_all(root.join("dmr")).expect("create test dataset dir");
        std::fs::write(root.join("dmr/dmr.jsonl"), b"not json\n").expect("write corrupt dataset");
        let error = inspect(&root).unwrap_err();
        assert!(matches!(error, EvalError::ParseError { .. }));
        let _ = std::fs::remove_file(root.join("dmr/dmr.jsonl"));
        let _ = std::fs::remove_dir(root.join("dmr"));
        let _ = std::fs::remove_dir(root);
    }
}
