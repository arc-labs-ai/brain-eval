//! The comparability block: the protocol this run used, the write-path
//! caveats that bound its figures, and the verdict.

use std::io::Write;

use crate::report::format::honesty::{drain_caveat, publication_bar_refusal};
use crate::report::shape::BenchmarkReport;

pub fn comparability_block(f: &mut impl Write, report: &BenchmarkReport) -> std::io::Result<()> {
    writeln!(f, "Comparability")?;
    writeln!(f, "-------------")?;
    writeln!(f, "dataset     : {}", report.comparability.dataset_id)?;
    match report.comparability.full_instance_count {
        Some(full) => writeln!(
            f,
            "coverage    : {} of {} ({:.1}%)",
            report.comparability.instance_count,
            full,
            report.comparability.coverage_fraction.unwrap_or(0.0) * 100.0
        )?,
        None => writeln!(
            f,
            "coverage    : {} (full benchmark size unknown)",
            report.comparability.instance_count
        )?,
    }
    writeln!(
        f,
        "judge       : {} ({})",
        report.comparability.judge_type, report.comparability.judge_model
    )?;
    writeln!(f, "retrieval   : {}", report.comparability.retrieval_only)?;
    writeln!(f, "build       : {}", report.comparability.build_profile)?;
    writeln!(f, "ingest wait : {:?}", report.comparability.ingest_wait)?;
    writeln!(f, "concurrency : {}", report.comparability.concurrency)?;
    writeln!(f, "top_k       : {}", report.comparability.top_k)?;
    writeln!(
        f,
        "signal      : {}",
        report.comparability.signal_metric.label()
    )?;
    for bundle in &report.meta.dataset_bundles {
        writeln!(
            f,
            "dataset file: {} ({} bytes, sha256 {})",
            bundle.path, bundle.size_bytes, bundle.sha256
        )?;
    }
    let pipeline = &report.meta.pipeline_code;
    writeln!(
        f,
        "pipeline    : build {}{}",
        pipeline.build_commit,
        if pipeline.dirty_build {
            " DIRTY BUILD — the binary holds changes no commit records"
        } else {
            ""
        }
    )?;
    writeln!(
        f,
        "question counts: total {} types {:?} categories {:?}",
        report.meta.question_counts.total_instances,
        report.meta.question_counts.by_question_type,
        report.meta.question_counts.by_dataset_category
    )?;
    writeln!(
        f,
        "context     : {} input tokens; trimming={} requests={} candidates_dropped={}",
        report.meta.context_budget.input_tokens,
        report.meta.context_budget.trimming_applied,
        report.meta.context_budget.requests_trimmed,
        report.meta.context_budget.candidates_dropped
    )?;
    writeln!(
        f,
        "contracts   : top_k violations {} total errors {}",
        report.meta.contract_errors.top_k_violations, report.meta.contract_errors.total_errors
    )?;
    writeln!(
        f,
        "tasks       : failed {} missing {} duplicated {} ingest_failed_conversations {} incomplete_derivation {} (failed {} unobserved {}; timed_out {}) publication_bar={}",
        report.meta.task_completeness.failed,
        report.meta.task_completeness.missing,
        report.meta.task_completeness.duplicated,
        report.meta.task_completeness.ingest_failed_conversations,
        report.meta.task_completeness.incomplete_derivation,
        report.meta.task_completeness.incomplete_derivation_failed,
        report.meta.task_completeness.incomplete_derivation_unobserved,
        report.meta.task_completeness.incomplete_derivation_timed_out,
        report.meets_publication_bar()
    )?;
    if let Some(message) = publication_bar_refusal(report) {
        writeln!(f, "PUBLICATION  : {message}")?;
    }
    if report.meta.task_completeness.incomplete_derivation > 0 {
        writeln!(f, "INCOMPLETE   : {} fresh memor{} lack successful extraction (failed {} never observed {}); this run is not clean",
            report.meta.task_completeness.incomplete_derivation,
            if report.meta.task_completeness.incomplete_derivation == 1 { "y" } else { "ies" },
            report.meta.task_completeness.incomplete_derivation_failed,
            report.meta.task_completeness.incomplete_derivation_unobserved)?;
    }
    if report
        .meta
        .task_completeness
        .incomplete_derivation_timed_out
        > 0
    {
        writeln!(
            f,
            "HYPE TIMEOUTS: {} waiter timeout(s) recorded; derivation completeness is not reduced",
            report
                .meta
                .task_completeness
                .incomplete_derivation_timed_out
        )?;
    }
    // The two write-path caveats, beside the figures they bound rather
    // than in the run-report sidecar. Both print only when there is
    // something to say: a settled drain and a clean extraction are the
    // expected case and need no line.
    if let Some(drain) = report.drain.as_ref() {
        if !drain.flushed {
            writeln!(f, "DRAIN        : {}", drain_caveat(drain))?;
        }
    }
    if let Some(extraction) = report.extraction.as_ref() {
        if let Some(caveat) = extraction.caveat() {
            writeln!(f, "EXTRACTION   : {caveat}")?;
        }
        if let Some(note) = extraction.drop_reason_note() {
            writeln!(f, "  {note}")?;
        }
    }
    // A read-only run's figures are bounded by an ingest it did not
    // perform, and the only record of that ingest is the corpus manifest.
    for caveat in &report.meta.corpus_caveats {
        writeln!(f, "CORPUS       : {caveat}")?;
    }
    writeln!(
        f,
        "limit       : {}",
        report.comparability.leaderboard_limit
    )?;
    for note in &report.comparability.compliance_notes {
        writeln!(f, "non-compliance: {note}")?;
    }
    writeln!(
        f,
        "repeats     : {} ({:?})",
        report.comparability.repetitions, report.comparability.repeat_scope
    )?;
    writeln!(f, "verdict     : {}", report.comparability.verdict)?;
    writeln!(f)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::comparability_block;
    use crate::bench::config::PipelineCodeProvenance;
    use crate::bench::score::metrics::compute_full_metrics;
    use crate::report::shape::{BenchmarkMeta, BenchmarkReport};

    fn header(build_commit: &str, dirty_build: bool) -> String {
        let mut meta = BenchmarkMeta::new("locomo", "LoCoMo", "", "heuristic", 1);
        meta.pipeline_code = PipelineCodeProvenance {
            build_commit: build_commit.to_owned(),
            dirty_build,
        };
        let report = BenchmarkReport::build(
            meta,
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly");
        let mut out = Vec::new();
        comparability_block(&mut out, &report).expect("render");
        String::from_utf8(out).expect("utf-8")
    }

    #[test]
    fn the_header_names_the_build_the_binary_came_from() {
        let text = header("8a77297", false);
        assert!(text.contains("pipeline    : build 8a77297\n"), "{text}");
    }

    #[test]
    fn a_dirty_build_is_flagged_in_the_header() {
        let text = header("8a77297", true);
        assert!(
            text.contains("pipeline    : build 8a77297 DIRTY BUILD"),
            "{text}"
        );
    }
}
