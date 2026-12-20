//! The `Benchmark` trait — one impl per dataset.
//!
//! The [`crate::engine::EvalRunner`] is generic over `&dyn Benchmark`,
//! so adding a new dataset is mechanical: define a struct, implement
//! the trait, drop it into `src/datasets/`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::bench::core::instance::EvalInstance;
use crate::bench::datasets::EvidenceKind;
use crate::bench::score::metrics::SignalMetric;
use crate::llm::LlmClientConfigError;
use crate::report::shape::DatasetBundle;

/// Errors that surface during dataset loading or benchmark execution.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EvalError {
    /// Judge or synthesis setup failed before benchmark execution.
    #[error("scoring configuration: {0}")]
    ScoringConfiguration(#[source] Arc<LlmClientConfigError>),
    /// Filesystem or execution failure with its original typed cause.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// The dataset file or directory was not found.
    #[error("dataset file not found: {path}")]
    DatasetNotFound {
        /// The path we expected to find the dataset at.
        path: String,
    },
    /// The dataset file could not be parsed.
    #[error("dataset parse error in {path}: {reason}")]
    ParseError {
        /// Path that failed.
        path: String,
        /// Description of the parse failure.
        reason: String,
    },
    /// The `data.dir` setting resolved to nothing — the runner can't locate
    /// dataset files. Run `scripts/fetch-datasets.sh` and set `data.dir`
    /// (`--datasets-dir` or `BRAIN_EVAL_DATA_DIR`) before invoking the eval.
    #[error("data.dir is not set; run scripts/fetch-datasets.sh first")]
    DatasetsDirNotSet,
    /// Something went wrong driving the harness (TCP, handshake, op error).
    #[error("harness error: {0}")]
    Harness(#[from] crate::client::harness::HarnessError),
    /// Brain could not confirm settlement before the conversation's first question.
    #[error("conversation {conversation} settlement failed: {source}")]
    Settlement {
        /// Benchmark conversation whose writes were being checked.
        conversation: String,
        /// The SDK's refusal, terminal write failure, or deadline error.
        #[source]
        source: brain_db_sdk::error::WaitSettledError,
    },
    /// Generic pipeline failure with a free-text description.
    #[error("pipeline error: {0}")]
    Pipeline(String),
    /// The run cannot produce a meaningful benchmark result.
    #[error("not a result: {0}")]
    NotAResult(String),
}

/// A benchmark dataset that can be loaded and evaluated.
///
/// Implement this for a new dataset; the runner handles ingestion,
/// retrieval, answer synthesis, judging, and report generation.
pub trait Benchmark: Send + Sync {
    /// Short, stable, machine-readable id used in report filenames and
    /// JSON output. Examples: `"dmr"`, `"longmemeval-s"`, `"locomo"`,
    /// `"beam-1m"`.
    fn id(&self) -> &'static str;

    /// Human-readable name for reports. Example: `"DMR (MemGPT 2023)"`.
    fn display_name(&self) -> &'static str;

    /// URL to the paper or dataset repository.
    fn url(&self) -> &'static str;

    /// Retrieval metric that carries this benchmark's primary signal.
    fn signal_metric(&self) -> SignalMetric {
        SignalMetric::ContextRecall
    }

    /// The evidence this benchmark's questions carry. A benchmark that
    /// records none cannot score only the questions a turn cap answers.
    fn evidence(&self) -> EvidenceKind {
        EvidenceKind::Unknown
    }

    /// Load all evaluation instances from `datasets_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`EvalError::DatasetNotFound`] when the expected file
    /// is missing, [`EvalError::ParseError`] when it can't be parsed.
    fn load(&self, datasets_dir: &Path) -> Result<Vec<EvalInstance>, EvalError>;

    /// Visit normalized instances in source order. File-backed benchmarks
    /// override this to validate the source without retaining unrelated histories.
    /// A streaming loader returns provenance for the files it consumed. Drop
    /// emitted instances if the visitor returns an error.
    fn visit_instances(
        &self,
        datasets_dir: &Path,
        emit: &mut dyn FnMut(EvalInstance),
    ) -> Result<Vec<DatasetBundle>, EvalError> {
        for instance in self.load(datasets_dir)? {
            emit(instance);
        }
        Ok(Vec::new())
    }

    /// Return the source files whose bytes define this dataset. Compiled-in
    /// benchmarks return no files and are fingerprinted from their loaded rows.
    fn dataset_files(&self, _datasets_dir: &Path) -> Vec<PathBuf> {
        Vec::new()
    }

    /// Dataset-native category counts, when the loader has preserved them.
    fn category_counts(&self, instances: &[EvalInstance]) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        for instance in instances {
            if let Some(category) = &instance.dataset_category {
                *counts.entry(category.clone()).or_insert(0) += 1;
            }
        }
        counts
    }

    /// When `true` (the default), the runner refuses to start unless
    /// the `data.dir` setting names a directory — file-backed benchmarks need
    /// it to locate their data. Compiled-in benchmarks (the smoke
    /// corpus) override this to `false` so they run with zero config.
    fn requires_datasets_dir(&self) -> bool {
        true
    }
}
