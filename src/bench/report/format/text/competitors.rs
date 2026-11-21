//! The competitor table, and the caveats that have to sit above it.

use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::Write;

use super::scoring::scored_points;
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
                ComparabilityGates::of(report),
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

/// The run-level conditions that decide whether our figure may be set beside
/// a published row, whatever regime graded it.
///
/// Each one has its own remedy, which is why they are reported separately
/// rather than as a single "not comparable": a canary protocol is re-run under
/// the protocol the verdict names, a run below the publication bar read a
/// corpus whose write path was never proven settled, and an unstable headline
/// needs repetitions. A reader told only that the figure is unquotable cannot
/// tell which run to do again.
#[derive(Debug, Clone, Copy)]
struct ComparabilityGates {
    /// The protocol conditions permit comparing this run with another.
    cross_comparable: bool,
    /// Every task succeeded and the write path was proven settled.
    publishable: bool,
    /// No published figure moved further than its tolerance across
    /// repetitions.
    stable: bool,
}

impl ComparabilityGates {
    /// Read the three gates off an assembled report.
    fn of(report: &BenchmarkReport) -> Self {
        Self {
            cross_comparable: report.is_cross_comparable(),
            publishable: report.meets_publication_bar(),
            stable: !report.is_unstable(),
        }
    }

    /// The reasons our figure may not be quoted beside the competitor rows,
    /// each naming the line of this report that details it. Empty only when
    /// all three gates pass.
    fn blockers(self) -> Vec<&'static str> {
        let mut blockers = Vec::new();
        if !self.cross_comparable {
            blockers.push(
                "the protocol is not cross-comparable (the `verdict` line above names the conditions that failed)",
            );
        }
        if !self.publishable {
            blockers.push(
                "the run misses the publication bar (the `PUBLICATION` line above names which half of it failed)",
            );
        }
        if !self.stable {
            blockers.push(
                "a published figure moves further than its tolerance between repetitions (see the stability block above)",
            );
        }
        blockers
    }
}

/// Name the question-sampling interval that bounds the comparison, for the one
/// branch that invites a reader to set our figure beside a published row.
///
/// The repetition spreads in the summary bound which RUN was quoted. The
/// interval bounds which QUESTIONS were asked, which no number of repetitions
/// reduces, and on the LoCoMo corpus it is the wider of the two: a published
/// row inside the interval is not separated from our figure at all. The
/// numbers are printed once, beside the headline accuracy they bound; this
/// clause names them in the same breath as the comparison. It is available
/// exactly where it is needed — a run can only reach the comparable branch
/// with more than one repetition, and that is also what produces the stability
/// report this interval travels on.
fn sampling_interval_clause(sampling_ci: Option<ConfidenceInterval>) -> &'static str {
    if sampling_ci.is_some() {
        ", to within the question-sampling CI on our accuracy printed in the stability block above; \
         a row inside that interval is not separated from our figure"
    } else {
        ""
    }
}

/// The lines that have to sit above the competitor rows so the table is not
/// read as apples-to-apples.
///
/// Two independent things make our figure unquotable beside a published row,
/// and the block carries both. The scoring REGIME is one: a mean over
/// 1.0 / 0.5 / 0.0 is not the binary rate those rows report. The RUN is the
/// other, and it is the one that fires in practice — a debug, question-capped,
/// read-scope or unrepeated run is a canary however its answers were graded,
/// and `ComparabilityGates` is the only thing here that knows it.
///
/// Both judges score binary, so `partial` is zero on every run a current judge
/// grades and the partial-credit arithmetic is a defensive path, not the
/// common one: [`Verdict::Partial`](crate::bench::core::outcome::Verdict::Partial)
/// still scores 0.5, so a judge that emits one must still find the binary
/// re-score printed beside the table. A partial count of zero is therefore
/// evidence about the grades alone and says nothing about the run.
fn competitor_scoring_caveat(
    correct: usize,
    partial: usize,
    graded: usize,
    gates: ComparabilityGates,
    sampling_ci: Option<ConfidenceInterval>,
) -> String {
    if graded == 0 {
        return "  scoring: nothing in this run was graded, so there is no figure of ours to compare \
                with the rows below."
            .to_owned();
    }
    let blockers = gates.blockers();
    let mut out = String::new();
    if partial == 0 {
        let _ = write!(
            out,
            "  scoring: our accuracy above is binary (no partial credits), the same regime as the \
             rows below"
        );
        if blockers.is_empty() {
            let _ = write!(
                out,
                " — these are directly comparable{}.",
                sampling_interval_clause(sampling_ci)
            );
        } else {
            let _ = write!(
                out,
                "; the regime is the only thing this run shares with them."
            );
        }
    } else {
        let points = scored_points(correct, partial);
        let partial_points = partial as f64 * 0.5;
        let share = if points > 0.0 {
            partial_points / points * 100.0
        } else {
            0.0
        };
        let binary = correct as f64 / graded as f64;
        let _ = write!(
            out,
            "  WARNING: not apples-to-apples — our accuracy above carries partial credit ({partial} answers \
             at 0.5, {share:.1}% of the figure) while the rows below are scored binary; the binary re-score \
             a leaderboard would read is {binary:.4} ({correct}/{graded}), not the headline."
        );
    }
    if !blockers.is_empty() {
        let _ = write!(
            out,
            "\n  WARNING: our figure above must NOT be quoted against the rows below — {}.",
            blockers.join("; ")
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{competitor_scoring_caveat, ComparabilityGates};
    use crate::bench::report::shape::{BenchmarkMeta, BenchmarkReport};
    use crate::bench::score::metrics::compute_full_metrics;
    use crate::bench::score::stats::ConfidenceInterval;

    /// A run whose protocol, task completeness and repetitions all clear.
    const fn clear() -> ComparabilityGates {
        ComparabilityGates {
            cross_comparable: true,
            publishable: true,
            stable: true,
        }
    }

    #[test]
    fn competitor_caveat_warns_when_the_regimes_differ() {
        let caveat = competitor_scoring_caveat(35, 126, 199, clear(), None);
        assert!(caveat.contains("not apples-to-apples"), "{caveat}");
        assert!(caveat.contains("126 answers"), "{caveat}");
        assert!(caveat.contains("0.1759 (35/199)"), "{caveat}");
    }

    #[test]
    fn competitor_caveat_confirms_a_binary_run_is_comparable() {
        let caveat = competitor_scoring_caveat(134, 0, 199, clear(), None);
        assert!(caveat.contains("binary (no partial credits)"), "{caveat}");
        assert!(caveat.contains("directly comparable"), "{caveat}");
        assert!(!caveat.contains("WARNING"), "{caveat}");
    }

    /// The regression this block exists to prevent: both judges score binary,
    /// so a canary run produces no partials and its regime matches the
    /// published rows exactly. The regime was never the question — the run is.
    #[test]
    fn competitor_caveat_refuses_a_canary_run_that_has_no_partials() {
        let caveat = competitor_scoring_caveat(
            134,
            0,
            199,
            ComparabilityGates {
                cross_comparable: false,
                publishable: true,
                stable: true,
            },
            None,
        );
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
        let bar = competitor_scoring_caveat(
            134,
            0,
            199,
            ComparabilityGates {
                cross_comparable: true,
                publishable: false,
                stable: true,
            },
            None,
        );
        assert!(bar.contains("publication bar"), "{bar}");
        assert!(bar.contains("`PUBLICATION` line above"), "{bar}");
        assert!(!bar.contains("cross-comparable"), "{bar}");
        assert!(!bar.contains("tolerance"), "{bar}");

        let unstable = competitor_scoring_caveat(
            134,
            0,
            199,
            ComparabilityGates {
                cross_comparable: true,
                publishable: true,
                stable: false,
            },
            None,
        );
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
            ComparabilityGates {
                cross_comparable: false,
                publishable: false,
                stable: false,
            },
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
            clear(),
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
        let caveat = competitor_scoring_caveat(134, 0, 199, clear(), None);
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
            ComparabilityGates {
                cross_comparable: false,
                publishable: false,
                stable: false,
            },
            None,
        );
        assert!(
            caveat.contains("nothing in this run was graded"),
            "{caveat}"
        );
        assert!(!caveat.contains("WARNING"), "{caveat}");
    }

    /// The gates come off the report, not off the scoring counts. A heuristic,
    /// read-scope, unrepeated, debug-built run is a canary whose task set
    /// nonetheless completed — exactly the reading the call site passes in.
    #[test]
    fn gates_read_the_protocol_off_the_report() {
        let mut meta = BenchmarkMeta::new("test", "Test", "", "heuristic", 0);
        meta.task_completeness.meets_publication_bar = true;
        let report = BenchmarkReport::build(
            meta,
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let gates = ComparabilityGates::of(&report);
        assert!(!gates.cross_comparable);
        assert!(gates.publishable);
        assert!(gates.stable);
    }
}
