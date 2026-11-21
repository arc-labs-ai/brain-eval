//! The comparability block: the protocol this run used, the write-path
//! caveats that bound its figures, and the verdict.

use std::fs::File;
use std::io::Write;

use crate::bench::report::format::honesty::drain_caveat;
use crate::bench::report::shape::BenchmarkReport;

pub(super) fn comparability_block(f: &mut File, report: &BenchmarkReport) -> std::io::Result<()> {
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
    writeln!(
        f,
        "pipeline    : git {} (dirty={})",
        report.meta.pipeline_code.git_commit, report.meta.pipeline_code.dirty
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
    // The bar is task completeness AND a settled write path, so the line
    // has to name which half failed: "every task succeeded" is not the
    // same claim as "the corpus the tasks read was finished".
    if !report.meets_publication_bar() {
        let cause = if report.meta.task_completeness.meets_publication_bar {
            "the write path was never proven settled, so every figure is a floor"
        } else {
            "every task must succeed"
        };
        writeln!(
            f,
            "PUBLICATION  : does not meet the publication bar; {cause}"
        )?;
    }
    if report.meta.task_completeness.incomplete_derivation > 0 {
        writeln!(f, "INCOMPLETE   : {} fresh memor{} lack successful HyPE derivation (failed {} never observed {}); this run is not clean",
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
        if extraction.dropped > 0 || extraction.tier_failed > 0 {
            writeln!(
                f,
                "EXTRACTION   : {} item(s) dropped and {} tier failure(s) over {} LLM-tier \
                 run(s); dropped input never became retrievable graph, which caps recall \
                 before the read path is reached",
                extraction.dropped, extraction.tier_failed, extraction.tier_ran_llm
            )?;
        }
        // The per-reason breakdown, when the scrape kept it. Named as a
        // subset: `dropped` also sums enqueue and schema-filter drops,
        // which carry no `reason` label, so these need not add up to it.
        if !extraction.dropped_by_reason.is_empty() {
            let reasons = extraction
                .dropped_by_reason
                .iter()
                .map(|(reason, count)| format!("{reason} {count}"))
                .collect::<Vec<_>>()
                .join(", ");
            writeln!(
                f,
                "  apply-pass drop reasons: {reasons} (a subset of the dropped total; \
                 enqueue and schema-filter drops carry no reason label)"
            )?;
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
