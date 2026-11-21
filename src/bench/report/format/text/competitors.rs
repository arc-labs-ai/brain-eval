//! The competitor table, and the caveats that have to sit above it.

use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::Write;

use crate::bench::report::format::honesty::{
    quotation_refusal, Blocker, BlockerDetail, CompetitorComparison,
};
use crate::bench::report::shape::BenchmarkReport;
use crate::bench::score::stats::ConfidenceInterval;

pub(super) fn competitor_block(f: &mut File, report: &BenchmarkReport) -> std::io::Result<()> {
    let m = &report.metrics;
    if !report.competitors.is_empty() {
        writeln!(f, "Competitor comparison")?;
        writeln!(f, "---------------------")?;
        // Published rows are scored binary, and they are measurements of
        // a full benchmark run. Whether our figure may be read against
        // them turns on the scoring regime AND on the run itself, so the
        // block has to carry both before anyone reads the two columns as
        // the same measurement.
        writeln!(
            f,
            "{}",
            competitor_scoring_caveat(
                m.correct,
                m.partial,
                m.graded_questions,
                &Blocker::of(report),
                report
                    .stability
                    .as_ref()
                    .and_then(|stability| stability.accuracy_sampling_ci),
            )
        )?;
        for c in &report.competitors {
            writeln!(f, "  {:<18} {:.4}    {}", c.system, c.accuracy, c.source)?;
            if !c.note.is_empty() {
                writeln!(f, "                       note: {}", c.note)?;
            }
        }
    }
    Ok(())
}

/// One run-level blocker as this report writes it: the claim, and the line of
/// this report that details it, quoted the way the rest of the file quotes an
/// identifier.
fn blocker_clause(blocker: Blocker) -> String {
    match blocker.detail() {
        BlockerDetail::Line { line, states } => {
            format!("{} (the `{line}` line above {states})", blocker.claim())
        }
        BlockerDetail::Block(block) => format!("{} ({block})", blocker.claim()),
    }
}

/// The lines that have to sit above the competitor rows so the table is not
/// read as apples-to-apples.
///
/// The judgement is `CompetitorComparison`'s; what this adds is the file's own
/// voice for it — two-space indents, a `WARNING:` prefix where the HTML page
/// tones a tag, and a second line for the run-level refusal.
fn competitor_scoring_caveat(
    correct: usize,
    partial: usize,
    graded: usize,
    blockers: &[Blocker],
    sampling_ci: Option<ConfidenceInterval>,
) -> String {
    let comparison =
        CompetitorComparison::of(correct, partial, graded, !blockers.is_empty(), sampling_ci);
    // An ungraded run has no figure of ours, so the gates have nothing to
    // refuse and must not manufacture a warning about a number that does not
    // exist.
    if comparison == CompetitorComparison::NothingGraded {
        return format!("  {}", comparison.statement());
    }
    let mut out = match comparison.refusal_label() {
        Some(label) => format!("  WARNING: {label} — {}", comparison.statement()),
        None => format!("  {}", comparison.statement()),
    };
    if !blockers.is_empty() {
        let clauses: Vec<String> = blockers.iter().copied().map(blocker_clause).collect();
        let _ = write!(out, "\n  WARNING: {}", quotation_refusal(&clauses));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::competitor_scoring_caveat;
    use crate::bench::report::format::honesty::Blocker;
    use crate::bench::score::stats::ConfidenceInterval;

    #[test]
    fn competitor_caveat_warns_when_the_regimes_differ() {
        let caveat = competitor_scoring_caveat(35, 126, 199, &[], None);
        assert!(caveat.contains("not apples-to-apples"), "{caveat}");
        assert!(caveat.contains("126 answers"), "{caveat}");
        assert!(caveat.contains("0.1759 (35/199)"), "{caveat}");
    }

    #[test]
    fn competitor_caveat_confirms_a_binary_run_is_comparable() {
        let caveat = competitor_scoring_caveat(134, 0, 199, &[], None);
        assert!(caveat.contains("binary (no partial credits)"), "{caveat}");
        assert!(caveat.contains("directly comparable"), "{caveat}");
        assert!(!caveat.contains("WARNING"), "{caveat}");
    }

    /// The regression this block exists to prevent: both judges score binary,
    /// so a canary run produces no partials and its regime matches the
    /// published rows exactly. The regime was never the question — the run is.
    #[test]
    fn competitor_caveat_refuses_a_canary_run_that_has_no_partials() {
        let caveat = competitor_scoring_caveat(134, 0, 199, &[Blocker::Protocol], None);
        assert!(
            !caveat.contains("directly comparable"),
            "a canary run must not be called comparable: {caveat}"
        );
        assert!(caveat.contains("must NOT be quoted"), "{caveat}");
        assert!(caveat.contains("not cross-comparable"), "{caveat}");
        assert!(caveat.contains("`verdict` line above"), "{caveat}");
        // The verdict is rendered in full further up the report; beside the
        // table it is pointed at, not repeated.
        assert!(!caveat.contains("canary:"), "{caveat}");
    }

    /// Three gates, three different runs to do again, so the line names the
    /// ones that fired and no others.
    #[test]
    fn competitor_caveat_names_only_the_gate_that_failed() {
        let bar = competitor_scoring_caveat(134, 0, 199, &[Blocker::PublicationBar], None);
        assert!(bar.contains("publication bar"), "{bar}");
        assert!(bar.contains("`PUBLICATION` line above"), "{bar}");
        assert!(!bar.contains("cross-comparable"), "{bar}");
        assert!(!bar.contains("tolerance"), "{bar}");

        let unstable = competitor_scoring_caveat(134, 0, 199, &[Blocker::Instability], None);
        assert!(
            unstable.contains("tolerance between repetitions"),
            "{unstable}"
        );
        assert!(unstable.contains("stability block"), "{unstable}");
        assert!(!unstable.contains("publication bar"), "{unstable}");
        assert!(!unstable.contains("cross-comparable"), "{unstable}");
    }

    /// A half credit is a defensive path now, not a dead one: the re-score
    /// arithmetic still has to print, and the run-level refusal stacks on top
    /// of it rather than replacing it.
    #[test]
    fn competitor_caveat_keeps_the_binary_re_score_on_a_canary_run() {
        let caveat = competitor_scoring_caveat(
            35,
            126,
            199,
            &[
                Blocker::Protocol,
                Blocker::PublicationBar,
                Blocker::Instability,
            ],
            None,
        );
        assert!(caveat.contains("not apples-to-apples"), "{caveat}");
        assert!(caveat.contains("0.1759 (35/199)"), "{caveat}");
        assert!(caveat.contains("must NOT be quoted"), "{caveat}");
    }

    /// The comparable branch is the only one that invites the comparison, so
    /// it is the one that bounds it by the question-sampling interval —
    /// ±0.063 on the measured LoCoMo runs, wider than the run-to-run spread,
    /// and the axis that decides whether the gap to a published row exists.
    ///
    /// The interval's NUMBERS belong to the stability block, beside the
    /// headline accuracy they bound. Restating them here would print the same
    /// interval twice in one report, so this clause points at that block
    /// instead — the same idiom the blockers use for the `verdict` and
    /// `PUBLICATION` lines.
    #[test]
    fn competitor_caveat_bounds_a_comparable_figure_with_the_sampling_interval() {
        let caveat = competitor_scoring_caveat(
            134,
            0,
            199,
            &[],
            Some(ConfidenceInterval {
                point: 0.6734,
                lower: 0.608,
                upper: 0.734,
                level: 0.95,
                resamples: 1000,
            }),
        );
        assert!(caveat.contains("directly comparable"), "{caveat}");
        assert!(
            caveat.contains("question-sampling CI on our accuracy printed in the stability block"),
            "{caveat}"
        );
        assert!(caveat.contains("not separated from our figure"), "{caveat}");
        assert!(
            !caveat.contains("0.0630") && !caveat.contains("0.6080"),
            "the interval is printed beside the headline accuracy, not twice: {caveat}"
        );
    }

    /// Without a stability report there is no interval and no block to point
    /// at, so the comparable sentence must not gesture at one.
    #[test]
    fn competitor_caveat_claims_no_interval_without_a_stability_report() {
        let caveat = competitor_scoring_caveat(134, 0, 199, &[], None);
        assert!(caveat.contains("directly comparable"), "{caveat}");
        assert!(!caveat.contains("question-sampling"), "{caveat}");
        assert!(!caveat.contains("stability block"), "{caveat}");
    }

    /// An ungraded run has no figure of ours at all, so the gates have nothing
    /// to refuse and must not manufacture a warning about a number that does
    /// not exist.
    #[test]
    fn competitor_caveat_says_there_is_nothing_to_compare_without_grading() {
        let caveat = competitor_scoring_caveat(
            0,
            0,
            0,
            &[
                Blocker::Protocol,
                Blocker::PublicationBar,
                Blocker::Instability,
            ],
            None,
        );
        assert!(
            caveat.contains("nothing in this run was graded"),
            "{caveat}"
        );
        assert!(!caveat.contains("WARNING"), "{caveat}");
    }

    /// Each blocker names the line of THIS report that details it, in the
    /// markup this file uses for an identifier. The page writes the same claim
    /// with a `<code>` element, and neither may leak into the other.
    #[test]
    fn a_blocker_clause_quotes_its_line_the_way_this_file_does() {
        let clause = super::blocker_clause(Blocker::Protocol);
        assert_eq!(
            clause,
            "the protocol is not cross-comparable (the `verdict` line above names the conditions \
             that failed)"
        );
        assert!(!clause.contains("<code>"), "{clause}");
    }
}
