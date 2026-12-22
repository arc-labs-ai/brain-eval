//! The dataset section a run scores, selected and digested once before any
//! pass runs.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::assemble::{file_bundles, generated_bundle};
use super::RunSettings;
use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::EvalInstance;
use crate::bench::datasets::SelectedInstances;
use crate::report::shape::DatasetBundle;

/// The digest of a compiled-in dataset: every instance it holds, whatever
/// section a run selects, so a profile can pin its content.
///
/// # Errors
/// Refuses a dataset whose loader fails.
pub fn compiled_bundle(
    benchmark: &dyn Benchmark,
    datasets_dir: &Path,
) -> Result<DatasetBundle, EvalError> {
    Ok(generated_bundle(
        benchmark.id(),
        &benchmark.load(datasets_dir)?,
    ))
}

/// Validated dataset section shared by preflight and every repetition.
pub struct PreparedDataset {
    benchmark_id: &'static str,
    selection_identity: String,
    datasets_path: Option<PathBuf>,
    selected: SelectedInstances,
    bundles: Vec<DatasetBundle>,
}

impl PreparedDataset {
    /// Prepare a section without contacting a server. File-backed datasets
    /// validate every source row, retaining only the selected questions.
    ///
    /// # Errors
    /// Refuses a file-backed benchmark with no datasets directory, and
    /// every refusal of the benchmark's loader and selection.
    pub fn load(benchmark: &dyn Benchmark, config: &RunSettings) -> Result<Self, EvalError> {
        let datasets_path = config.datasets_dir().map(Path::to_path_buf);
        if datasets_path.is_none() && benchmark.requires_datasets_dir() {
            return Err(EvalError::DatasetsDirNotSet);
        }
        let selection = config.corpus_selector();
        let path = datasets_path.as_deref().unwrap_or_else(|| Path::new("."));
        let (selected, mut bundles) =
            SelectedInstances::load(benchmark, path, selection, config.admission())?;
        if bundles.is_empty() {
            let files = benchmark.dataset_files(path);
            bundles = if files.is_empty() {
                vec![compiled_bundle(benchmark, path)?]
            } else {
                file_bundles(files)?
            };
        }
        Ok(Self {
            benchmark_id: benchmark.id(),
            selection_identity: selection.section_identity(),
            datasets_path,
            selected,
            bundles,
        })
    }

    /// Whether this section is the one `config` selects from `benchmark`.
    #[must_use]
    pub fn answers(&self, benchmark: &dyn Benchmark, config: &RunSettings) -> bool {
        benchmark.id() == self.benchmark_id
            && config.corpus_selector().section_identity() == self.selection_identity
            && config
                .datasets_dir()
                .is_none_or(|path| self.datasets_path() == Some(path))
    }

    /// Resolved directory for file-backed datasets.
    pub fn datasets_path(&self) -> Option<&Path> {
        self.datasets_path.as_deref()
    }

    /// Byte digests captured while preparing the inputs.
    pub fn bundles(&self) -> &[DatasetBundle] {
        &self.bundles
    }

    /// Total questions in the complete dataset.
    pub fn full_count(&self) -> usize {
        self.selected.survey.full_count
    }

    /// Questions that passed the filters and answerability, before offset
    /// and limit.
    pub fn matched_count(&self) -> usize {
        self.selected.survey.matched_count
    }

    /// Questions in the selected window, in source order.
    pub fn instances(&self) -> &[EvalInstance] {
        &self.selected.instances
    }

    /// Indexes into [`Self::instances`], keyed by the conversation they share.
    pub fn groups(&self) -> &BTreeMap<String, Vec<usize>> {
        &self.selected.groups
    }

    /// Maximum number of selected conversations that can run concurrently.
    pub fn concurrency(&self, requested: usize) -> usize {
        self.selected.concurrency(requested)
    }
}

#[cfg(test)]
mod tests {
    use super::PreparedDataset;
    use crate::bench::datasets::{dmr::DmrBenchmark, ContentDigest};
    use crate::engine::settings::settings_fixture;

    #[test]
    fn a_prepared_section_keeps_the_digest_of_the_source_it_parsed() {
        let root = std::env::temp_dir().join(format!("eval-section-{}", uuid::Uuid::now_v7()));
        let path = root.join("dmr/dmr.jsonl");
        let original = b"\n# source\n{\"id\":\"old\",\"question\":\"What?\",\"answer\":\"Old\"}\n";
        let replacement = b"{\"id\":\"new\",\"question\":\"What?\",\"answer\":\"New\"}\n";
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, original).unwrap();
        let datasets_dir = root.display().to_string();
        let config = settings_fixture(&[
            ("bench", "dmr"),
            ("data.dir", &datasets_dir),
            ("select.limit", "1"),
        ]);
        let prepared = PreparedDataset::load(&DmrBenchmark, &config).unwrap();
        let pending = path.with_extension("new");
        std::fs::write(&pending, replacement).unwrap();
        std::fs::rename(&pending, &path).unwrap();
        let fresh = PreparedDataset::load(&DmrBenchmark, &config).unwrap();
        std::fs::remove_dir_all(root).unwrap();

        assert_eq!(prepared.instances()[0].question_id, "old");
        assert_eq!(fresh.instances()[0].question_id, "new");
        assert_eq!(prepared.bundles[0].size_bytes, original.len() as u64);
        assert_eq!(
            prepared.bundles[0].sha256,
            ContentDigest::from_bytes(original).into_hex()
        );
        assert_ne!(prepared.bundles[0].sha256, fresh.bundles[0].sha256);
    }
}
