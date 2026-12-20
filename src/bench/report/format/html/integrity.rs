//! Run-integrity refusals, caveats and the competitor-table caveat.

use std::fmt::Write as _;

use crate::bench::report::format::esc;
use crate::bench::report::format::honesty::{
    drain_caveat, publication_bar_refusal, quotation_refusal, Blocker, BlockerDetail,
    CompetitorComparison,
};
use crate::bench::report::shape::BenchmarkReport;

/// A refusal: a fact that forbids quoting a figure on this page.
///
/// Tagged and toned so it cannot be skimmed past, because everything it bounds
/// is rendered below it.
pub fn refusal(h: &mut String, tag: &str, body_html: &str) {
    let _ = write!(
        h,
        "<div class=\"refusal\"><span class=\"tag\">{}</span>{body_html}</div>",
        esc(tag)
    );
}

/// A caveat that bounds what a figure means without forbidding it outright.
fn caution(h: &mut String, tag: &str, body_html: &str) {
    let _ = write!(
        h,
        "<div class=\"warn\"><span class=\"tag\">{}</span>{body_html}</div>",
        esc(tag)
    );
}

/// A condition that passed, stated once so its absence is not read as a gap.
fn cleared(h: &mut String, body_html: &str) {
    let _ = write!(h, "<div class=\"cleared\">{body_html}</div>");
}

/// The facts that bound every figure on this page, rendered above all of them.
///
/// A canary protocol, a run below the publication bar, a write path never
/// proven settled and dropped input each make the figures below something
/// other than a measurement, and this is the artifact someone opens without
/// ever seeing the text report.
pub fn run_integrity(h: &mut String, report: &BenchmarkReport) {
    let meta = &report.meta;
    let verdict = format!("<b>verdict</b> — {}", esc(&report.comparability.verdict));
    if report.is_cross_comparable() {
        cleared(h, &verdict);
    } else {
        refusal(h, "do not quote", &verdict);
    }
    if let Some(message) = publication_bar_refusal(report) {
        refusal(h, "publication", &esc(&message));
    }
    if let Some(drain) = report.drain.as_ref() {
        if !drain.flushed {
            refusal(h, "drain", &esc(&drain_caveat(drain)));
        }
    }

    // --- heuristic-fallback warning --------------------------------------
    if meta.judge_heuristic_fallbacks > 0 {
        let _ = write!(
            h,
            "<div class=\"warn\">⚠ {} question(s) fell back to the <b>heuristic</b> judge \
             (the LLM call failed or was unparseable) — accuracy is <b>not</b> fully LLM-judged.</div>",
            meta.judge_heuristic_fallbacks
        );
    }
    if meta.task_completeness.incomplete_derivation > 0 {
        let _ = write!(
            h,
            "<div class=\"warn\">⚠ {} fresh memor{} lack successful extraction — this run is not clean.</div>",
            meta.task_completeness.incomplete_derivation,
            if meta.task_completeness.incomplete_derivation == 1 { "y" } else { "ies" }
        );
        let _ = write!(
            h,
            "<div class=\"note\">Extraction detail: failed {}, never observed {}; timeouts are reported separately.</div>",
            meta.task_completeness.incomplete_derivation_failed,
            meta.task_completeness.incomplete_derivation_unobserved
        );
    }
    if meta.task_completeness.incomplete_derivation_timed_out > 0 {
        let _ = write!(
            h,
            "<div class=\"note\">Extraction waiter timeouts recorded: {}; derivation completeness is not reduced.</div>",
            meta.task_completeness.incomplete_derivation_timed_out
        );
    }

    if let Some(extraction) = report.extraction.as_ref() {
        if let Some(caveat) = extraction.caveat() {
            caution(h, "extraction", &esc(&caveat));
        }
        if let Some(note) = extraction.drop_reason_note() {
            let _ = write!(h, "<div class=\"note\">{}</div>", esc(&note));
        }
    }
    // A read-only run's figures are bounded by an ingest it did not perform,
    // and the only record of that ingest is the corpus manifest.
    for caveat in &report.meta.corpus_caveats {
        caution(h, "corpus", &esc(caveat));
    }
    for note in &report.comparability.compliance_notes {
        let _ = write!(h, "<div class=\"note\">non-compliance: {}</div>", esc(note));
    }
}

/// One run-level blocker as this page renders it: the claim, and the element of
/// this page that details it, marked up as code the way the page marks up every
/// other identifier. The text report writes the same claim with the identifier
/// in backticks, and neither markup may leak into the other.
fn blocker_clause(blocker: Blocker) -> String {
    match blocker.detail() {
        BlockerDetail::Line { line, states } => format!(
            "{} (the <code>{line}</code> line above {states})",
            blocker.claim()
        ),
        BlockerDetail::Block(block) => format!("{} ({block})", blocker.claim()),
    }
}

/// The caveats that have to sit above the competitor rows so the table is not
/// read as apples-to-apples.
///
/// The judgement is `CompetitorComparison`'s. What this adds is the page's own
/// voice for it: a toned tag where the text report writes `WARNING:` inline,
/// and a quiet note where nothing is refused.
pub fn competitor_caveat(h: &mut String, report: &BenchmarkReport) {
    let m = &report.metrics;
    let blockers = Blocker::of(report);
    let comparison = CompetitorComparison::of(
        m.correct,
        m.partial,
        m.graded_questions,
        !blockers.is_empty(),
        report
            .stability
            .as_ref()
            .and_then(|stability| stability.accuracy_sampling_ci),
    );
    // An ungraded run has no figure of ours, so the gates have nothing to
    // refuse and must not manufacture a warning about a number that does not
    // exist.
    if comparison == CompetitorComparison::NothingGraded {
        let _ = write!(h, "<p class=\"note\">{}</p>", esc(&comparison.statement()));
        return;
    }
    match comparison.refusal_label() {
        Some(label) => refusal(h, label, &esc(&comparison.statement())),
        None => {
            let _ = write!(h, "<p class=\"note\">{}</p>", esc(&comparison.statement()));
        }
    }
    if !blockers.is_empty() {
        let clauses: Vec<String> = blockers.iter().copied().map(blocker_clause).collect();
        // The clauses carry this page's own markup, so they are written raw.
        refusal(h, "do not quote", &quotation_refusal(&clauses));
    }
}
