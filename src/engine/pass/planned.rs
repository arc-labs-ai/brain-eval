//! A planned pass: the report metadata its protocol fixes and the identity
//! of the corpus its inputs describe, before anything connects.

use super::{assembly_refused, PassRun, RunPass};
use crate::bench::config::{pipeline_code_provenance, IngestWaitMode};
use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::report::shape::BenchmarkMeta;
use crate::bench::space_manifest::CorpusFingerprint;
use crate::engine::assemble::question_counts;
use crate::engine::{EvalRunner, PreparedDataset};

/// The pass's protocol, fixed before provisioning.
pub struct Planned {
    meta: BenchmarkMeta,
    corpus: CorpusFingerprint,
}

impl Planned {
    /// The report metadata and the corpus identity.
    pub fn into_parts(self) -> (BenchmarkMeta, CorpusFingerprint) {
        (self.meta, self.corpus)
    }
}

impl<'run> RunPass<'run, Planned> {
    /// Plan pass `repetition` of `repetitions` of `benchmark` over `dataset`.
    ///
    /// # Errors
    /// Refuses unconfigured scoring and metadata the report refuses.
    pub fn plan(
        runner: &'run EvalRunner,
        benchmark: &'run dyn Benchmark,
        dataset: &'run PreparedDataset,
        ingest_wait: IngestWaitMode,
        (repetition, repetitions): (usize, usize),
    ) -> Result<Self, EvalError> {
        let run = PassRun::new(runner, benchmark, dataset, (repetition, repetitions));
        let config = &runner.config;
        let instances = dataset.instances();
        let meta = runner.scoring()?.benchmark_meta(
            benchmark.id(),
            benchmark.display_name(),
            benchmark.url(),
            instances.len(),
        );
        let meta = meta
            .with_signal_metric(benchmark.signal_metric())
            .map_err(assembly_refused)?
            .with_concurrency(run.concurrency())
            .map_err(assembly_refused)?
            .with_full_instance_count(dataset.full_count())
            .map_err(assembly_refused)?
            .with_max_questions(config.max_questions)
            .map_err(assembly_refused)?
            .with_repeat_and_top_k(config.repetitions, config.max_results)
            .map_err(assembly_refused)?
            .with_retrieval_only(config.retrieval_only)
            .map_err(assembly_refused)?
            .with_repeat_scope(config.repeat_scope)
            .map_err(assembly_refused)?
            .with_ingest_wait(ingest_wait)
            .map_err(assembly_refused)?
            .with_corpus_provenance(
                pipeline_code_provenance(),
                question_counts(instances, benchmark),
                dataset.bundles().to_vec(),
            )
            .map_err(assembly_refused)?;

        // Identity of the corpus THIS run's inputs describe. Computed from
        // the same `DatasetBundle` values the report publishes, so the
        // manifest's notion of "this corpus" and the report's
        // comparability block can never disagree. An ingesting run records
        // it; a read-only run checks the manifest against it, because
        // reused space ids resolve whether or not the bytes behind them are
        // the ones these questions were written against.
        let corpus = CorpusFingerprint::for_run(
            benchmark.id(),
            config,
            &meta.dataset_bundles,
            instances.len(),
        );
        Ok(Self {
            run,
            state: Planned { meta, corpus },
        })
    }
}
