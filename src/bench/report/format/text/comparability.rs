//! The comparability block: the protocol this run used, the write-path
//! caveats that bound its figures, and the verdict.

use std::fs::File;
use std::io::Write;

use crate::bench::report::run_report::DrainBarrierStats;
use crate::bench::report::shape::BenchmarkReport;
// Not re-exported beside `DrainBarrierStats`, so it comes from the barrier's
// own module.
use crate::client::drain::DrainVerdict;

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
            writeln!(f, "DRAIN        : {}", drain_clause(drain))?;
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

/// The DRAIN caveat, keyed on WHY the barrier stopped waiting.
///
/// Every give-up used to print one sentence, because `flushed: false` was
/// the whole of what reached here, and the conclusions differ: queues that
/// never emptied bound the figures below from underneath, while a metrics
/// endpoint that never answered says nothing about them at all. The second
/// is an address to fix, not an extractor to wait for, and the line must
/// not send its reader after the wrong one —
/// [`DrainBarrierStats::verdict`](crate::client::drain::DrainBarrierStats::verdict)
/// is what tells them apart.
fn drain_clause(drain: &DrainBarrierStats) -> String {
    match drain.verdict {
        // No scrape succeeded, so the pipeline was not observed slow — it
        // was not observed. "A floor, not a measurement" would be a claim
        // this run cannot make either way.
        Some(DrainVerdict::NeverScraped) => format!(
            "the write path was NOT observed at all: {}. Whether the reads below raced \
             extraction is unknown, and the usual cause is a wrong metrics address rather \
             than a slow server, so every accuracy figure below is unattested.",
            DrainVerdict::NeverScraped.as_str()
        ),
        // The remaining give-ups each observed the pipeline still working,
        // which is what makes the figures below a lower bound.
        Some(verdict) => format!(
            "the write path was NOT proven settled before the first read: {}. Reads may have \
             raced extraction, so every accuracy figure below is a floor, not a measurement. {}",
            verdict.as_str(),
            drain_counter_clause(drain)
        ),
        // An archived report from before the verdict was recorded.
        None => format!(
            "the write path was NOT proven settled before the first read, and this report \
             records no reason; reads may have raced extraction, so every accuracy figure \
             below is a floor, not a measurement. {}",
            drain_counter_clause(drain)
        ),
    }
}

/// What the drain counters are allowed to say, which is less than they look.
///
/// Both fields are cumulative per-process Prometheus counters read
/// absolutely, not deltas over this run: two archived runs of the same corpus
/// report 5527 and 5315 extractor items — it went DOWN, so those were
/// separate server processes. Attributing either figure to this run would
/// manufacture a per-run measurement out of a server-lifetime total.
///
/// A counter no scrape ever read is now `None` rather than `0`, so there is
/// no longer an ambiguous zero to explain away: the only caller that can
/// reach the unobserved arm is a verdict-less archived report, since
/// [`DrainVerdict::NeverScraped`] is handled above and every other verdict
/// implies a scrape succeeded.
fn drain_counter_clause(drain: &DrainBarrierStats) -> String {
    let (Some(items), Some(rows)) = (drain.extractor_items_written, drain.statement_rows_embedded)
    else {
        return "No drain counter was observed.".to_owned();
    };
    format!(
        "At the last scrape the server's counters stood at {items} extractor item(s) written \
         and {rows} statement row(s) embedded — cumulative per-process totals over everything \
         that server has ingested, not this run's output."
    )
}
