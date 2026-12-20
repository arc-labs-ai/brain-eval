//! The drain caveat and the publication-bar refusal, from recorded evidence.

use crate::bench::report::run_report::DrainBarrierStats;
use crate::bench::report::shape::{BenchmarkReport, RepetitionBlockReason};
// Not re-exported beside `DrainBarrierStats`, so it comes from the barrier's
// own module.
use crate::client::drain::DrainVerdict;

/// The DRAIN caveat, keyed on WHY the barrier stopped waiting.
///
/// Every give-up used to print one sentence, because `flushed: false` was the
/// whole of what reached a renderer, and the conclusions differ: queues that
/// never emptied bound the figures below from underneath, while a metrics
/// endpoint that never answered says nothing about them at all. The second is
/// an address to fix, not an extractor to wait for, and the line must not send
/// its reader after the wrong one —
/// [`DrainBarrierStats::verdict`](crate::client::drain::DrainBarrierStats::verdict)
/// is what tells them apart.
///
/// Identical in every medium: the sentence states what the write path was
/// observed to do, and nothing in it is markup.
pub fn drain_caveat(drain: &DrainBarrierStats) -> String {
    match drain.verdict {
        Some(DrainVerdict::DeclaredStagesUnconfirmedAtRead) => format!(
            "{}. Accuracy figures are unattested.",
            DrainVerdict::DeclaredStagesUnconfirmedAtRead.as_str()
        ),
        Some(DrainVerdict::Unobserved) => format!(
            "{}. No complete metrics observation was available, so every accuracy figure below is unattested.",
            DrainVerdict::Unobserved.as_str()
        ),
        // No scrape succeeded, so the pipeline was not observed slow — it was
        // not observed. "A floor, not a measurement" would be a claim this run
        // cannot make either way.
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

/// Explains a publication refusal using the recorded evidence.
pub fn publication_bar_refusal(report: &BenchmarkReport) -> Option<String> {
    if report.meets_publication_bar() {
        return None;
    }
    const UNATTESTED: &str = "write-path settlement was unattested";
    let task = &report.meta.task_completeness;
    if let Some(evidence) = task.repetition_evidence() {
        if let Some(refusal) = evidence.refusal() {
            let settlement = if evidence.blockers().iter().any(|blocker| {
                matches!(
                    blocker.reason(),
                    RepetitionBlockReason::UnsettledDrain {
                        verdict: Some(DrainVerdict::Unobserved | DrainVerdict::NeverScraped),
                    }
                )
            }) {
                format!("{UNATTESTED}; {refusal}")
            } else {
                refusal
            };
            return Some(format!("does not meet the publication bar; {settlement}"));
        }
    }
    let cause = if task.failed > 0
        || task.missing > 0
        || task.duplicated > 0
        || task.ingest_failed_conversations > 0
    {
        "every task must succeed"
    } else if task.incomplete_derivation > 0
        || task.incomplete_derivation_failed > 0
        || task.incomplete_derivation_unobserved > 0
    {
        "extraction was incomplete"
    } else if let Some(drain) = report.drain.as_ref().filter(|drain| !drain.flushed) {
        match drain.verdict {
            Some(
                DrainVerdict::StagesUnreported
                | DrainVerdict::QueuesNotEmpty
                | DrainVerdict::HypeStillRefreshing
                | DrainVerdict::CountersStillMoving,
            ) => "the write path was never proven settled, so every figure is a floor",
            Some(DrainVerdict::Unobserved | DrainVerdict::NeverScraped) | None => UNATTESTED,
            Some(verdict) => verdict.as_str(),
        }
    } else if report.stability.is_none() && !task.meets_publication_bar {
        "task completeness was not proven; every task must succeed"
    } else {
        "publication evidence was incomplete"
    };
    Some(format!("does not meet the publication bar; {cause}"))
}

/// What the drain counters are allowed to say, which is less than they look.
///
/// Both fields are cumulative per-process Prometheus counters read absolutely,
/// not deltas over this run: two archived runs of the same corpus report 5527
/// and 5315 extractor items — it went DOWN, so those were separate server
/// processes. Attributing either figure to this run would manufacture a
/// per-run measurement out of a server-lifetime total.
///
/// An absent counter stays unknown. Verdicts that describe unavailable
/// settlement evidence have their own wording.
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
