//! The run-level gates and the competitor comparison they bound.

use crate::bench::report::shape::BenchmarkReport;
use crate::bench::score::stats::ConfidenceInterval;

use super::regime::{partial_share, scored_points};

/// One run-level condition that refuses our figure being set beside a
/// published row, whatever regime graded it.
///
/// Each one has its own remedy, which is why they are reported separately
/// rather than as a single "not comparable": a canary protocol is re-run under
/// the protocol the verdict names, a run below the publication bar read a
/// corpus whose write path was never proven settled, and an unstable headline
/// needs repetitions. A reader told only that the figure is unquotable cannot
/// tell which run to do again.
///
/// These are the conditions that fire in practice. A debug, question-capped,
/// read-scope or unrepeated run is a canary however its answers were graded,
/// so a report whose regime clears can still be refused here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Blocker {
    /// The protocol conditions do not permit comparing this run with another.
    Protocol,
    /// A task failed, or the write path was never proven settled.
    PublicationBar,
    /// A published figure moved further than its tolerance across repetitions.
    Instability,
}

impl Blocker {
    /// The gates an assembled report fails, in the order a report states them.
    /// Empty only when all three pass.
    pub fn of(report: &BenchmarkReport) -> Vec<Self> {
        let mut blockers = Vec::new();
        if !report.is_cross_comparable() {
            blockers.push(Self::Protocol);
        }
        if !report.meets_publication_bar() {
            blockers.push(Self::PublicationBar);
        }
        if report.is_unstable() {
            blockers.push(Self::Instability);
        }
        blockers
    }

    /// What this gate refuses, in the same words in every medium.
    pub const fn claim(self) -> &'static str {
        match self {
            Self::Protocol => "the protocol is not cross-comparable",
            Self::PublicationBar => "the run misses the publication bar",
            Self::Instability => {
                "a published figure moves further than its tolerance between repetitions"
            }
        }
    }

    /// Where in the report a reader finds the detail, so each medium can mark a
    /// line identifier up in its own way.
    pub const fn detail(self) -> BlockerDetail {
        match self {
            Self::Protocol => BlockerDetail::Line {
                line: "verdict",
                states: "names the conditions that failed",
            },
            Self::PublicationBar => BlockerDetail::Line {
                line: "PUBLICATION",
                states: "names which half of it failed",
            },
            Self::Instability => BlockerDetail::Block("see the stability block above"),
        }
    }
}

/// Where a blocker's detail is printed, which is what a reader is sent to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockerDetail {
    /// A line printed under the identifier `line`, which `states` what the
    /// blocker only names.
    Line {
        /// The identifier the line is printed under, verbatim.
        line: &'static str,
        /// What that line states, as a verb phrase.
        states: &'static str,
    },
    /// A block of the report, named in prose because it carries no single
    /// line identifier.
    Block(&'static str),
}

/// The sentence that refuses the comparison on run-level grounds.
///
/// `clauses` are `Blocker`s already rendered in the medium's own markup, in
/// the order `Blocker::of` produced them.
pub fn quotation_refusal(clauses: &[String]) -> String {
    format!(
        "our figure above must NOT be quoted against the rows below — {}.",
        clauses.join("; ")
    )
}

/// What has to sit above the competitor rows so the table is not read as
/// apples-to-apples.
///
/// Two independent things make our figure unquotable beside a published row.
/// The scoring REGIME is one: a mean over 1.0 / 0.5 / 0.0 is not the binary
/// rate those rows report. The RUN is the other, and it is the one that fires
/// in practice, which is why a cleared regime still carries `blocked`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompetitorComparison {
    /// Nothing was graded, so there is no figure of ours to compare with the
    /// rows at all — and therefore nothing for the gates to refuse.
    NothingGraded,
    /// Binary grades, the same regime as the published rows.
    Binary {
        /// A run-level gate refuses the comparison the regime permits.
        blocked: bool,
        /// The report bounds our figure with a question-sampling interval, so
        /// the comparison can be bounded by it.
        sampling_ci: bool,
    },
    /// Half credits, so our headline is not the binary rate the rows report.
    PartialCredit {
        /// Answers scored 1.0.
        correct: usize,
        /// Answers scored 0.5.
        partial: usize,
        /// Answers that carry a verdict.
        graded: usize,
    },
}

impl CompetitorComparison {
    /// Classify the comparison from the verdict counts, the run-level gates,
    /// and whether the report carries a question-sampling interval.
    pub fn of(
        correct: usize,
        partial: usize,
        graded: usize,
        blocked: bool,
        sampling_ci: Option<ConfidenceInterval>,
    ) -> Self {
        if graded == 0 {
            return Self::NothingGraded;
        }
        if partial > 0 {
            return Self::PartialCredit {
                correct,
                partial,
                graded,
            };
        }
        Self::Binary {
            blocked,
            sampling_ci: sampling_ci.is_some(),
        }
    }

    /// The label a medium puts on the sentence when the regime itself refuses
    /// the comparison; `None` when the sentence is a plain note.
    pub const fn refusal_label(self) -> Option<&'static str> {
        match self {
            Self::PartialCredit { .. } => Some("not apples-to-apples"),
            Self::NothingGraded | Self::Binary { .. } => None,
        }
    }

    /// The sentence above the rows, in the same words in every medium. It
    /// carries no label: `refusal_label` states that separately because each
    /// medium marks a refusal in its own way.
    ///
    /// The question-sampling interval's NUMBERS belong to the stability block,
    /// beside the headline accuracy they bound. The comparable branch is the
    /// only one that invites the comparison, so it is the only one that points
    /// at them — and it points rather than restating, or one report prints the
    /// same interval twice.
    pub fn statement(self) -> String {
        match self {
            Self::NothingGraded => {
                "scoring: nothing in this run was graded, so there is no figure \
                                    of ours to compare with the rows below."
                    .to_owned()
            }
            Self::Binary {
                blocked,
                sampling_ci,
            } => {
                let mut out = "scoring: our accuracy above is binary (no partial credits), the \
                               same regime as the rows below"
                    .to_owned();
                if blocked {
                    out.push_str("; the regime is the only thing this run shares with them.");
                } else {
                    out.push_str(" — these are directly comparable");
                    if sampling_ci {
                        out.push_str(
                            ", to within the question-sampling CI on our accuracy printed in the \
                             stability block above; a row inside that interval is not separated \
                             from our figure",
                        );
                    }
                    out.push('.');
                }
                out
            }
            Self::PartialCredit {
                correct,
                partial,
                graded,
            } => {
                let points = scored_points(correct, partial);
                let share = partial_share(partial as f64 * 0.5, points);
                let binary = correct as f64 / graded as f64;
                format!(
                    "our accuracy above carries partial credit ({partial} answers at 0.5, \
                     {share:.1}% of the figure) while the rows below are scored binary; the binary \
                     re-score a leaderboard would read is {binary:.4} ({correct}/{graded}), not \
                     the headline."
                )
            }
        }
    }
}
