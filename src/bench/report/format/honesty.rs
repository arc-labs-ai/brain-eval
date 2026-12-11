//! The judgement about a run that every reporter has to state, as facts
//! rather than as rendered prose.
//!
//! Four things decide what a figure in a report may be used for: the scoring
//! regime that produced it, the run-level gates that decide whether it may be
//! set beside a published number, whether the write path was proven settled
//! before the first read, and what has to sit above a competitor table so the
//! table is not read as apples-to-apples. None of them is a property of a
//! medium, and each reporter renders them in its own.
//!
//! WHAT STAYS WITH THE RENDERER. Markup, indentation, and the label a medium
//! puts on a refusal — the text report writes `WARNING:` inline where the HTML
//! page writes a toned tag, and a line identifier the text report quotes in
//! backticks is a `<code>` element on the page. So this module states the
//! claim and names the line; it never spells one in the other's markup.
//!
//! WHAT IS NOT HERE.
//! [`Comparability::verdict`](crate::bench::report::shape::Comparability::verdict)
//! is already a complete sentence naming every condition a run failed, and
//! both reporters print it verbatim; it needs no structure around it. The
//! blockers below point at it rather than restating it.

use crate::bench::report::run_report::DrainBarrierStats;
use crate::bench::report::shape::{BenchmarkReport, RepetitionBlockReason};
use crate::bench::score::stats::ConfidenceInterval;
// Not re-exported beside `DrainBarrierStats`, so it comes from the barrier's
// own module.
use crate::client::drain::DrainVerdict;

/// Points earned under the grading scale the scorer uses: correct 1.0,
/// partial 0.5, incorrect 0.0.
///
/// Reconstructed from the verdict counts, which is the only form a report can
/// explain a mean score in: [`crate::bench::score::metrics`] sums the real
/// [`Verdict::score`](crate::bench::core::outcome::Verdict::score) values and
/// publishes the mean, never the points. A change to that scale makes this
/// arithmetic wrong, and `scored_points_follow_the_scorers_scale` is what
/// fails when it does.
pub fn scored_points(correct: usize, partial: usize) -> f64 {
    correct as f64 + partial as f64 * 0.5
}

/// Which scoring regime produced a mean score.
///
/// With no partials the mean score IS the binary correct/graded rate. With
/// partials it is not, and the only honest thing to print beside it is the
/// share of the score they carry plus the binary re-score a leaderboard would
/// read.
///
/// Both judges score binary, so a partial-free run says nothing about WHICH
/// judge graded it. A matching REGIME is not a matching JUDGE: the heuristic
/// grader agrees with the LLM judge on 79 of 199 answers, with 45
/// Correct↔Incorrect flips, and conv-26's 0.4925 re-reads as 0.1759 under it.
/// Comparable arithmetic over incomparable grades is still not comparable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScoringRegime {
    /// No answer was graded, so no regime applies and there is no figure of
    /// ours at all.
    NotMeasured,
    /// Binary grades from the heuristic judge: the same regime as a published
    /// number, graded by a judge that is not the LLM judge. A floor, not a
    /// publishable figure.
    BinaryHeuristic {
        /// Answers that carry a verdict.
        graded: usize,
    },
    /// Binary grades from an LLM judge: directly comparable with a
    /// binary-scored published number.
    BinaryJudged {
        /// Answers that carry a verdict.
        graded: usize,
    },
    /// Half credits contribute to the figure, so it is not the binary rate a
    /// leaderboard publishes.
    ///
    /// A defensive path, not the common one: both current judges score binary,
    /// so `partial` is zero on every run either of them grades. But
    /// [`Verdict::Partial`](crate::bench::core::outcome::Verdict::Partial)
    /// still scores 0.5, so a judge that emits one must still find the binary
    /// re-score printed beside the figure.
    PartialCredit {
        /// Answers scored 1.0.
        correct: usize,
        /// Answers scored 0.5.
        partial: usize,
        /// Answers that carry a verdict.
        graded: usize,
    },
}

impl ScoringRegime {
    /// Classify the regime from the verdict counts and the judge that produced
    /// them.
    pub fn of(correct: usize, partial: usize, graded: usize, judge_type: &str) -> Self {
        if graded == 0 {
            return Self::NotMeasured;
        }
        if partial > 0 {
            return Self::PartialCredit {
                correct,
                partial,
                graded,
            };
        }
        if judge_type == "heuristic" {
            return Self::BinaryHeuristic { graded };
        }
        Self::BinaryJudged { graded }
    }

    /// Whether this regime forbids the figure being quoted against a published
    /// number.
    pub const fn refuses(self) -> bool {
        matches!(
            self,
            Self::BinaryHeuristic { .. } | Self::PartialCredit { .. }
        )
    }

    /// The sentence that has to sit beside the figure, in the same words in
    /// every medium.
    pub fn statement(self) -> String {
        match self {
            Self::NotMeasured => {
                "not measured — no answer was graded, so no scoring regime applies".to_owned()
            }
            Self::BinaryHeuristic { graded } => format!(
                "binary, heuristically graded — every one of the {graded} graded answers scored 1.0 or 0.0, \
                 the same regime as published numbers, but the grades are the heuristic judge's, which \
                 disagreed with the LLM judge on 120 of the 199 answers both have graded. Read this as a \
                 floor; it is not publishable"
            ),
            Self::BinaryJudged { graded } => format!(
                "binary — no partial credits, so every one of the {graded} graded answers scored 1.0 or 0.0 \
                 and this figure is directly comparable with binary-scored published numbers"
            ),
            Self::PartialCredit {
                correct,
                partial,
                graded,
            } => {
                let points = scored_points(correct, partial);
                let partial_points = partial as f64 * 0.5;
                let share = partial_share(partial_points, points);
                let binary = correct as f64 / graded as f64;
                format!(
                    "PARTIAL CREDIT — {partial} partial answer(s) at 0.5 contribute {partial_points:.1} of the \
                     {points:.1} scored points ({share:.1}% of the figure); re-scored binary (a partial counts \
                     wrong) it reads {binary:.4} ({correct}/{graded}). Do NOT quote the figure above against \
                     binary-scored published numbers"
                )
            }
        }
    }
}

/// The share of a mean score that half credits carry, as a percentage. Zero
/// when no points were earned at all, which a division would make undefined.
fn partial_share(partial_points: f64, points: f64) -> f64 {
    if points > 0.0 {
        partial_points / points * 100.0
    } else {
        0.0
    }
}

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
    let task_cause = if task.failed > 0
        || task.missing > 0
        || task.duplicated > 0
        || task.ingest_failed_conversations > 0
    {
        Some("every task must succeed")
    } else if report.stability.is_none() && !task.meets_publication_bar {
        Some("task completeness was not proven; every task must succeed")
    } else {
        None
    };
    let cause = match (task_cause, report.ingest_settlement_blocker()) {
        (Some(task_cause), Some(blocker)) => format!("{task_cause}; {blocker}"),
        (Some(task_cause), None) => task_cause.to_owned(),
        (None, Some(blocker)) => blocker.to_string(),
        (None, None) => "publication evidence was incomplete".to_owned(),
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

#[cfg(test)]
mod tests {
    use super::{
        drain_caveat, partial_share, scored_points, Blocker, BlockerDetail, CompetitorComparison,
        ScoringRegime,
    };
    use crate::bench::config::RepeatScope;
    use crate::bench::core::outcome::Verdict;
    use crate::bench::report::run_report::DrainBarrierStats;
    use crate::bench::report::shape::{BenchmarkMeta, BenchmarkReport};
    use crate::bench::score::metrics::compute_full_metrics;
    use crate::client::drain::DrainVerdict;

    /// The grading scale lives in [`Verdict::score`]; this module only
    /// reconstructs the points from the counts. Derived from that function
    /// rather than from the literal 0.5, so a change to the scale fails here
    /// instead of silently making every scored-points figure wrong.
    #[test]
    fn scored_points_follow_the_scorers_scale() {
        let correct = 35;
        let partial = 126;
        let expected =
            correct as f64 * Verdict::Correct.score() + partial as f64 * Verdict::Partial.score();
        assert!((scored_points(correct, partial) - expected).abs() < f64::EPSILON);
        assert!((scored_points(0, 0) - 0.0).abs() < f64::EPSILON);
    }

    /// A run that earned no points at all has no denominator for the share,
    /// and a percentage of nothing is not 100%.
    #[test]
    fn a_zero_point_run_carries_no_partial_share() {
        assert!((partial_share(0.0, 0.0) - 0.0).abs() < f64::EPSILON);
    }

    #[test]
    fn the_regime_of_a_partial_credit_run_quantifies_the_share() {
        let regime = ScoringRegime::of(35, 126, 199, "llm:openai:gpt-4o-mini@v3");
        assert!(regime.refuses());
        let note = regime.statement();
        assert!(note.contains("PARTIAL CREDIT"), "{note}");
        assert!(note.contains("126 partial answer(s) at 0.5"), "{note}");
        assert!(note.contains("63.0 of the 98.0 scored points"), "{note}");
        assert!(note.contains("64.3% of the figure"), "{note}");
        assert!(note.contains("0.1759 (35/199)"), "{note}");
        assert!(note.contains("Do NOT quote"), "{note}");
    }

    #[test]
    fn a_partial_free_llm_graded_run_is_binary_and_refuses_nothing() {
        let regime = ScoringRegime::of(134, 0, 199, "llm:openai:gpt-4o-mini@v3");
        assert_eq!(regime, ScoringRegime::BinaryJudged { graded: 199 });
        assert!(!regime.refuses());
        let note = regime.statement();
        assert!(note.starts_with("binary"), "{note}");
        assert!(note.contains("directly comparable"), "{note}");
    }

    /// The heuristic judge is binary too, so the partial-free branch does not
    /// imply an LLM-graded run. A matching regime is not a matching judge.
    #[test]
    fn a_heuristically_graded_run_refuses_its_own_figure() {
        let regime = ScoringRegime::of(134, 0, 199, "heuristic");
        assert_eq!(regime, ScoringRegime::BinaryHeuristic { graded: 199 });
        assert!(regime.refuses());
        let note = regime.statement();
        assert!(note.contains("heuristically graded"), "{note}");
        assert!(note.contains("not publishable"), "{note}");
        assert!(
            !note.contains("directly comparable"),
            "a heuristic run must not claim comparability: {note}"
        );
    }

    #[test]
    fn an_ungraded_run_claims_no_regime() {
        let regime = ScoringRegime::of(0, 0, 0, "heuristic");
        assert_eq!(regime, ScoringRegime::NotMeasured);
        assert!(!regime.refuses());
        let note = regime.statement();
        assert!(note.contains("not measured"), "{note}");
        assert!(!note.contains("binary"), "{note}");
    }

    /// The gates come off the report, not off the scoring counts: a heuristic,
    /// read-scope, unrepeated, debug-built run is a canary whose task set
    /// nonetheless completed.
    #[test]
    fn the_blockers_read_the_protocol_off_the_report() {
        let mut meta = BenchmarkMeta::new("test", "Test", "", "heuristic", 0);
        let task_evidence = crate::bench::report::shape::task_completeness(&[], &[]);
        meta = meta
            .with_task_completeness(task_evidence)
            .expect("raw fixture assembly");
        let report = BenchmarkReport::build(
            meta,
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly")
        .with_drain(Some(DrainBarrierStats {
            flushed: true,
            verdict: Some(DrainVerdict::QueuesEmpty),
            ..DrainBarrierStats::default()
        }))
        .expect("raw fixture drain");
        assert_eq!(Blocker::of(&report), vec![Blocker::Protocol]);
    }

    /// Three gates, three different runs to do again, so each names its own
    /// remedy and points at its own line of the report.
    #[test]
    fn each_blocker_points_at_the_line_that_details_it() {
        assert_eq!(
            Blocker::Protocol.detail(),
            BlockerDetail::Line {
                line: "verdict",
                states: "names the conditions that failed",
            }
        );
        assert_eq!(
            Blocker::PublicationBar.detail(),
            BlockerDetail::Line {
                line: "PUBLICATION",
                states: "names which half of it failed",
            }
        );
        assert_eq!(
            Blocker::Instability.detail(),
            BlockerDetail::Block("see the stability block above")
        );
        // The claim names the gate and nothing else: the detail is where the
        // reader is sent, so the claim must not pre-empt it in either medium.
        for blocker in [
            Blocker::Protocol,
            Blocker::PublicationBar,
            Blocker::Instability,
        ] {
            assert!(!blocker.claim().contains('`'), "{}", blocker.claim());
            assert!(!blocker.claim().contains('<'), "{}", blocker.claim());
        }
    }

    /// An ungraded run has no figure of ours, so the comparison is classified
    /// before the gates are consulted and no gate can manufacture a warning
    /// about a number that does not exist.
    #[test]
    fn an_ungraded_comparison_outranks_every_gate() {
        assert_eq!(
            CompetitorComparison::of(0, 0, 0, true, None),
            CompetitorComparison::NothingGraded
        );
        assert_eq!(CompetitorComparison::NothingGraded.refusal_label(), None);
        let statement = CompetitorComparison::NothingGraded.statement();
        assert!(
            statement.contains("nothing in this run was graded"),
            "{statement}"
        );
    }

    /// The comparable branch is the only one that invites the comparison, so it
    /// is the one that bounds it by the question-sampling interval — and points
    /// at the block that prints the numbers rather than printing them twice.
    #[test]
    fn a_comparable_binary_run_is_bounded_by_the_sampling_interval() {
        let bounded = CompetitorComparison::of(
            134,
            0,
            199,
            false,
            Some(crate::bench::score::stats::ConfidenceInterval {
                point: 0.6734,
                lower: 0.608,
                upper: 0.734,
                level: 0.95,
                resamples: 1000,
            }),
        )
        .statement();
        assert!(bounded.contains("directly comparable"), "{bounded}");
        assert!(
            bounded.contains("question-sampling CI on our accuracy printed in the stability block"),
            "{bounded}"
        );
        assert!(
            !bounded.contains("0.0630") && !bounded.contains("0.6080"),
            "the interval is printed beside the headline accuracy, not twice: {bounded}"
        );

        let unbounded = CompetitorComparison::of(134, 0, 199, false, None).statement();
        assert!(unbounded.contains("directly comparable"), "{unbounded}");
        assert!(!unbounded.contains("question-sampling"), "{unbounded}");
        assert!(!unbounded.contains("stability block"), "{unbounded}");
    }

    /// Both judges score binary, so a canary run produces no partials and its
    /// regime matches the published rows exactly. The regime was never the
    /// question — the run is.
    #[test]
    fn a_blocked_binary_run_shares_only_its_regime() {
        let statement = CompetitorComparison::of(134, 0, 199, true, None).statement();
        assert!(
            !statement.contains("directly comparable"),
            "a canary run must not be called comparable: {statement}"
        );
        assert!(
            statement.contains("the regime is the only thing this run shares with them"),
            "{statement}"
        );
    }

    /// A half credit is a defensive path, not a dead one: the re-score
    /// arithmetic still has to print, and it carries the medium-neutral label
    /// the renderer tones in its own way.
    #[test]
    fn a_partial_credit_comparison_carries_the_binary_re_score() {
        let comparison = CompetitorComparison::of(35, 126, 199, true, None);
        assert_eq!(comparison.refusal_label(), Some("not apples-to-apples"));
        let statement = comparison.statement();
        assert!(statement.contains("0.1759 (35/199)"), "{statement}");
        assert!(statement.contains("64.3% of the figure"), "{statement}");
        assert!(
            !statement.contains("not apples-to-apples"),
            "the label is stated once, by the renderer: {statement}"
        );
    }

    /// A metrics endpoint that never answered is not a slow extractor: it
    /// supports no claim about the write path either way, so the caveat must
    /// not call the figures below a floor.
    #[test]
    fn a_never_scraped_drain_is_not_reported_as_a_racing_extractor() {
        let caveat = drain_caveat(&DrainBarrierStats {
            extractor_items_written: None,
            statement_rows_embedded: None,
            flushed: false,
            verdict: Some(DrainVerdict::NeverScraped),
        });
        assert!(caveat.contains("NOT observed at all"), "{caveat}");
        assert!(caveat.contains("unattested"), "{caveat}");
        assert!(
            !caveat.contains("floor, not a measurement"),
            "a wait that observed nothing cannot bound the figures below: {caveat}"
        );
        assert!(
            !caveat.contains("0 extractor item(s) written"),
            "an unscraped counter must not print as a count of zero: {caveat}"
        );
    }

    fn assert_unobserved(outcome: crate::client::drain::DrainOutcome) {
        assert_eq!(outcome.verdict, DrainVerdict::Unobserved);
        assert!(!outcome.settled());
        assert!(!outcome.proved());
        let serialized = serde_json::to_value(&outcome.stats).expect("serialize observation");
        assert_eq!(
            serialized,
            serde_json::json!({
                "verdict": "unobserved",
                "flushed": false,
                "extractor_items_written": null,
                "statement_rows_embedded": null,
            })
        );
        let caveat = drain_caveat(&outcome.stats);
        assert!(caveat.contains("settlement was unobserved"), "{caveat}");
        assert!(caveat.contains("unattested"), "{caveat}");
        assert!(!caveat.contains("floor"), "{caveat}");
    }

    #[tokio::test]
    async fn missing_metrics_url_is_unobserved() {
        assert_unobserved(crate::client::drain::observe_write_path(None, "test", None).await);
    }

    #[tokio::test]
    async fn unsuccessful_metrics_response_is_unobserved() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind metrics stub");
        let addr = listener.local_addr().expect("metrics stub address");
        let url = reqwest::Url::parse(&format!("http://{addr}/custom-metrics?job=eval"))
            .expect("metrics URL");
        let serve = async {
            let (mut stream, _) = listener.accept().await.expect("accept scrape");
            let mut request_line = vec![0; b"GET /custom-metrics?job=eval HTTP/1.1\r\n".len()];
            stream
                .read_exact(&mut request_line)
                .await
                .expect("read metrics request");
            assert_eq!(request_line, b"GET /custom-metrics?job=eval HTTP/1.1\r\n");
            stream
                .write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n")
                .await
                .expect("reply unavailable");
        };
        let ((), outcome) = tokio::time::timeout(std::time::Duration::from_secs(10), async {
            tokio::join!(
                serve,
                crate::client::drain::observe_write_path(Some(&url), "test", None),
            )
        })
        .await
        .expect("metrics request completed");
        assert_unobserved(outcome);
    }

    /// Every other give-up observed the pipeline still working, which is what
    /// makes the figures below a lower bound — and its counters are the
    /// server's lifetime totals, not this run's.
    #[test]
    fn an_unsettled_drain_bounds_the_figures_from_underneath() {
        let caveat = drain_caveat(&DrainBarrierStats {
            extractor_items_written: Some(5315),
            statement_rows_embedded: Some(369),
            flushed: false,
            verdict: Some(DrainVerdict::QueuesNotEmpty),
        });
        assert!(caveat.contains("NOT proven settled"), "{caveat}");
        assert!(caveat.contains("floor, not a measurement"), "{caveat}");
        assert!(caveat.contains("cumulative per-process totals"), "{caveat}");
        assert!(
            !caveat.contains("(5315 extractor item(s) written"),
            "a server-lifetime total must not read as this run's count: {caveat}"
        );
    }

    /// An archived report from before the verdict existed admits the gap
    /// rather than guessing a cause.
    #[test]
    fn a_verdict_less_drain_says_so_instead_of_guessing() {
        let caveat = drain_caveat(&DrainBarrierStats::default());
        assert!(caveat.contains("records no reason"), "{caveat}");
        assert!(caveat.contains("No drain counter was observed"), "{caveat}");
    }

    /// Every verdict names itself, or a reader handed only "not proven
    /// settled" goes looking at the extractor whatever actually happened.
    #[test]
    fn every_unsettled_verdict_names_itself() {
        for verdict in [
            DrainVerdict::QueuesNotEmpty,
            DrainVerdict::CountersStillMoving,
            DrainVerdict::GaugeLost,
            DrainVerdict::NeverScraped,
        ] {
            let caveat = drain_caveat(&DrainBarrierStats {
                extractor_items_written: Some(5315),
                statement_rows_embedded: Some(369),
                flushed: false,
                verdict: Some(verdict),
            });
            assert!(
                caveat.contains(verdict.as_str()),
                "the caveat must say {verdict:?}: {caveat}"
            );
        }
    }

    /// A read-scope run is a canary, which keeps the fixture below honest: its
    /// own metadata is what the protocol gate reads.
    #[test]
    fn a_read_scope_run_is_a_protocol_blocker() {
        let meta = BenchmarkMeta::new("test", "Test", "", "llm:openai:model@v1", 1)
            .repetition_fixture(RepeatScope::Read, 3);
        let report = BenchmarkReport::build(
            meta,
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly");
        assert!(Blocker::of(&report).contains(&Blocker::Protocol));
    }
}

/// The one check that the two reporters have not drifted apart.
///
/// Every test beside each renderer pins that renderer's own bytes, and all of
/// them passed while the honesty logic had two homes. What none of them can
/// see is the two homes DISAGREEING: the same run quotable on the page and
/// refused in the file, or a figure the text report calls a floor and the page
/// calls unattested. This drives both reporters over one report and asserts
/// each states the judgement this module reached.
#[cfg(test)]
mod shared_judgement_tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{drain_caveat, Blocker, ScoringRegime};
    use crate::bench::config::RepeatScope;
    use crate::bench::report::format::esc;
    use crate::bench::report::format::html::HtmlReporter;
    use crate::bench::report::format::text::TextReporter;
    use crate::bench::report::format::Reporter;
    use crate::bench::report::run_report::DrainBarrierStats;
    use crate::bench::report::shape::{BenchmarkMeta, BenchmarkReport, CompetitorRow};
    use crate::bench::score::metrics::compute_full_metrics;
    use crate::bench::score::stats::{metric_stability, StabilityReport};
    use crate::client::drain::DrainVerdict;

    fn competitor() -> CompetitorRow {
        CompetitorRow {
            system: "GPT-4 (full-context)".to_owned(),
            accuracy: 0.58,
            source: "Maharana et al., ACL 2024".to_owned(),
            note: String::new(),
        }
    }

    /// A heuristic, read-scope, unrepeated run: the canary shape most runs
    /// actually have, with a graded figure so the regime has something to
    /// classify.
    fn canary() -> BenchmarkReport {
        let mut report = BenchmarkReport::build(
            BenchmarkMeta::new("locomo", "LoCoMo", "", "heuristic", 1),
            compute_full_metrics(&[], &[]),
            vec![competitor()],
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly");
        report.metrics.accuracy = Some(0.6734);
        report.metrics.graded_questions = 199;
        report.metrics.correct = 134;
        report
    }

    /// A run whose protocol, task set and repetitions all clear — the only
    /// shape that reaches the branch inviting the comparison.
    fn comparable_with_drain(drain: Option<DrainBarrierStats>) -> BenchmarkReport {
        let mut metrics = compute_full_metrics(&[], &[]);
        metrics.accuracy = Some(0.6734);
        metrics.total_questions = 199;
        metrics.graded_questions = 199;
        metrics.correct = 134;
        metrics.incorrect = 65;
        let meta = BenchmarkMeta::new("locomo", "LoCoMo", "", "llm:openai:gpt-4o-mini@v3", 199)
            .repetition_fixture(RepeatScope::Full, 5);
        let report =
            BenchmarkReport::build(meta, metrics, vec![competitor()], Vec::new(), Vec::new())
                .expect("raw fixture assembly");
        let report = report.with_drain(drain).expect("raw fixture drain");
        let mut stability = StabilityReport {
            scope: RepeatScope::Full,
            repetitions: 5,
            ..StabilityReport::default()
        };
        stability.headline.insert(
            "accuracy".to_owned(),
            metric_stability(&[Some(0.6734), Some(0.6731)], 0.5).expect("two repetitions"),
        );
        report.with_stability_fixture(stability)
    }

    fn comparable() -> BenchmarkReport {
        comparable_with_drain(Some(DrainBarrierStats {
            flushed: true,
            verdict: Some(DrainVerdict::QueuesEmpty),
            ..DrainBarrierStats::default()
        }))
    }

    /// A partial-credit run, which is the branch both renderers assemble out
    /// of a label and a body rather than one sentence.
    fn partial_credit() -> BenchmarkReport {
        let mut report = comparable();
        report.metrics.accuracy = Some(0.4925);
        report.metrics.correct = 35;
        report.metrics.partial = 126;
        report.metrics.incorrect = 38;
        report
    }

    /// A run whose write path was observed still working, so every figure is a
    /// floor.
    fn unsettled_drain() -> BenchmarkReport {
        let observed_write_path = Some(DrainBarrierStats {
            extractor_items_written: Some(5315),
            statement_rows_embedded: Some(369),
            flushed: false,
            verdict: Some(DrainVerdict::QueuesNotEmpty),
        });
        comparable_with_drain(observed_write_path)
    }

    /// A run whose metrics endpoint never answered, which supports no claim
    /// about the write path either way.
    fn never_scraped() -> BenchmarkReport {
        let observed_write_path = Some(DrainBarrierStats {
            extractor_items_written: None,
            statement_rows_embedded: None,
            flushed: false,
            verdict: Some(DrainVerdict::NeverScraped),
        });
        comparable_with_drain(observed_write_path)
    }

    /// A failed scrape with no complete observation says settlement is
    /// unattested, not that the figures form a measured lower bound.
    fn unobserved() -> BenchmarkReport {
        let drain = Some(DrainBarrierStats {
            extractor_items_written: None,
            statement_rows_embedded: None,
            flushed: false,
            verdict: Some(DrainVerdict::Unobserved),
        });
        comparable_with_drain(drain)
    }

    /// Renderings so far in this process. Two tests in this module render the
    /// same fixture under the same name, and they run in parallel in one
    /// process, so the path is made unique per CALL rather than per fixture:
    /// a shared path lets one rendering read — or delete — another's output.
    static RENDERS: AtomicUsize = AtomicUsize::new(0);

    /// Both reporters, over one report. `label` names the fixture in the
    /// assertion messages and does not have to be unique.
    fn render_both(report: &BenchmarkReport, label: &str) -> (String, String) {
        let dir = std::env::temp_dir();
        let unique = format!(
            "{}-{}",
            std::process::id(),
            RENDERS.fetch_add(1, Ordering::Relaxed)
        );
        let text_path = dir.join(format!("brain-eval-shared-judgement-{unique}-{label}.txt"));
        let html_path = dir.join(format!("brain-eval-shared-judgement-{unique}-{label}.html"));
        TextReporter.write(report, &text_path).expect("write text");
        HtmlReporter.write(report, &html_path).expect("write html");
        let text = std::fs::read_to_string(&text_path).expect("read back text");
        let html = std::fs::read_to_string(&html_path).expect("read back html");
        let _ = std::fs::remove_file(&text_path);
        let _ = std::fs::remove_file(&html_path);
        (text, html)
    }

    #[test]
    fn real_repeated_report_names_later_execution_failures_in_text_and_html() {
        use crate::bench::report::shape::{
            IngestObservations, RepetitionBlockReason, TaskCompleteness,
        };

        let clean = BenchmarkReport::measured_repetition_fixture();
        let first_accuracy = clean.metrics.accuracy;
        let cause = "later <ingest> refused & unsafe";
        let later = BenchmarkReport::measured_repetition_fixture();
        let mut results = later.per_question;
        results[0].retrieval_failed = true;
        let meta = later
            .meta
            .with_task_completeness(TaskCompleteness::from_observations(
                &["q1".to_owned()],
                &results,
                IngestObservations::new(1, Some(cause.to_owned())),
            ))
            .expect("raw task observations");
        let failed = BenchmarkReport::build(
            meta,
            compute_full_metrics(&results, &[]),
            Vec::new(),
            results,
            Vec::new(),
        )
        .expect("raw fixture assembly");
        let report = BenchmarkReport::from_repetitions(
            vec![
                clean,
                failed,
                BenchmarkReport::measured_repetition_fixture(),
            ],
            0.0,
            RepeatScope::Full,
        )
        .expect("matching raw observations construct a repeated report");
        assert_eq!(report.metrics.accuracy, first_accuracy);
        assert!(!report.meets_publication_bar());
        assert!(Blocker::of(&report).contains(&Blocker::PublicationBar));
        let evidence = report
            .meta
            .task_completeness
            .repetition_evidence()
            .expect("all-run evidence");
        assert!(evidence.blockers().iter().any(|blocker| {
            blocker.run_index() == 2
                && matches!(blocker.reason(), RepetitionBlockReason::FailedIngest {
                    conversations: 1,
                    cause: Some(original),
                } if original == cause)
        }));
        let (text, html) = render_both(&report, "later-ingest-refusal");
        assert!(text.contains("publication_bar=false"), "{text}");
        let refusal = shared_publication_refusal(&text, &html);
        assert!(refusal.contains("run 2: 1 failed task(s)"), "{refusal}");
        assert!(
            refusal.contains("run 2: 1 conversation(s) failed ingest"),
            "{refusal}"
        );
        assert!(text.contains(cause), "{text}");
        assert!(html.contains("run 2"), "{html}");
        assert!(
            html.contains("later &lt;ingest&gt; refused &amp; unsafe"),
            "{html}"
        );
        assert!(!html.contains("<ingest>"), "unescaped cause: {html}");
    }

    #[test]
    fn repeated_fresh_runs_report_unattested_settlement() {
        let runs = (0..3)
            .map(|_| {
                BenchmarkReport::measured_repetition_fixture()
                    .with_drain(Some(DrainBarrierStats {
                        verdict: Some(DrainVerdict::Unobserved),
                        ..DrainBarrierStats::default()
                    }))
                    .expect("raw fixture drain")
            })
            .collect();
        let report = BenchmarkReport::from_repetitions(runs, 0.0, RepeatScope::Full)
            .expect("compatible fresh passes");
        assert_eq!(report.meta.task_completeness.failed, 0);
        assert!(!report.meets_publication_bar());
        let (text, html) = render_both(&report, "repeated-unobserved");
        let refusal = shared_publication_refusal(&text, &html);
        assert!(refusal.starts_with("write-path settlement was unattested"));
        assert!(refusal.contains("run 3: write path not settled"));
        for artifact in [&text, &html] {
            assert!(!artifact.contains("every task must succeed"), "{artifact}");
            assert!(!artifact.contains("is a floor"), "{artifact}");
        }
    }

    #[test]
    fn repeated_external_replay_reports_its_protocol_blocker() {
        let runs = (0..3)
            .map(|_| {
                let raw = BenchmarkReport::measured_repetition_fixture();
                let meta = raw
                    .meta
                    .with_repeat_scope(RepeatScope::Read)
                    .expect("raw read scope")
                    .with_corpus_caveats(vec!["external corpus evidence".to_owned()])
                    .expect("raw corpus caveats");
                BenchmarkReport::build(meta, raw.metrics, Vec::new(), raw.per_question, Vec::new())
                    .expect("raw replay fixture")
            })
            .collect();
        let report = BenchmarkReport::from_repetitions(runs, 0.0, RepeatScope::Read)
            .expect("compatible replay passes");
        assert_eq!(report.meta.task_completeness.failed, 0);
        assert!(report.drain.is_none());
        assert!(!report.meets_publication_bar());
        let (text, html) = render_both(&report, "external-replay");
        let refusal = shared_publication_refusal(&text, &html);
        assert!(refusal.contains("run 1: read-scope"), "{refusal}");
        assert!(!refusal.contains("write"), "{refusal}");
        assert!(!refusal.contains("task"), "{refusal}");
    }

    #[test]
    fn both_reporters_state_the_same_scoring_regime() {
        for (label, report) in [
            ("canary", canary()),
            ("comparable", comparable()),
            ("partial", partial_credit()),
        ] {
            let regime = ScoringRegime::of(
                report.metrics.correct,
                report.metrics.partial,
                report.metrics.graded_questions,
                &report.meta.judge_type,
            );
            let statement = regime.statement();
            let (text, html) = render_both(&report, label);
            assert!(
                text.contains(&statement),
                "{label}: the text report states a regime this module did not reach: {text}"
            );
            assert!(
                html.contains(&esc(&statement)),
                "{label}: the HTML page states a regime this module did not reach: {html}"
            );
        }
    }

    /// A gate that fires has to fire on both surfaces, and a gate that clears
    /// has to be silent on both. A report refused in the file and quotable on
    /// the page is the failure this test exists for.
    #[test]
    fn both_reporters_refuse_on_the_same_gates() {
        for (label, report) in [
            ("canary", canary()),
            ("comparable", comparable()),
            ("partial", partial_credit()),
            ("unsettled", unsettled_drain()),
        ] {
            let blockers = Blocker::of(&report);
            let (text, html) = render_both(&report, label);
            for blocker in [
                Blocker::Protocol,
                Blocker::PublicationBar,
                Blocker::Instability,
            ] {
                let fired = blockers.contains(&blocker);
                let claim = blocker.claim();
                assert_eq!(
                    text.contains(claim),
                    fired,
                    "{label}: the text report disagrees with this module about {blocker:?}: {text}"
                );
                assert_eq!(
                    html.contains(claim),
                    fired,
                    "{label}: the HTML page disagrees with this module about {blocker:?}: {html}"
                );
            }
            // The run-level refusal is one sentence, and a report that prints
            // it on one surface only lets a reader pick the surface that
            // agrees with them.
            let refused = "must NOT be quoted against the rows below";
            let expected = !blockers.is_empty() && report.metrics.graded_questions > 0;
            assert_eq!(text.contains(refused), expected, "{label}: {text}");
            assert_eq!(html.contains(refused), expected, "{label}: {html}");
        }
    }

    fn assert_publication_refusal(text: &str, html: &str, cause: &str) {
        assert_eq!(shared_publication_refusal(text, html), cause);
    }

    fn shared_publication_refusal<'a>(text: &'a str, html: &str) -> &'a str {
        let wording = text
            .lines()
            .find_map(|line| line.strip_prefix("PUBLICATION  : "))
            .expect("text publication refusal");
        assert!(
            html.contains(&format!(
                "<span class=\"tag\">publication</span>{}</div>",
                esc(wording)
            )),
            "{html}"
        );
        wording
            .strip_prefix("does not meet the publication bar; ")
            .expect("publication refusal prefix")
    }

    #[test]
    fn unproven_tasks_and_missing_drain_name_both_halves() {
        let report = canary();
        let (text, html) = render_both(&report, "unproven-tasks-and-missing-drain");
        assert_publication_refusal(
            &text,
            &html,
            "task completeness was not proven; every task must succeed; \
             write path not settled: write-path settlement was unobserved",
        );
    }

    #[test]
    fn ingesting_run_without_drain_is_not_publishable() {
        let report = BenchmarkReport::measured_repetition_fixture()
            .with_drain(None)
            .expect("raw fixture drain");
        assert!(report.meta.task_completeness.meets_publication_bar);
        assert!(!report.meets_publication_bar());
        assert!(!report.is_cross_comparable());
        let cause = "write path not settled: write-path settlement was unobserved";
        assert!(report.comparability.verdict.contains(cause));
        let (text, html) = render_both(&report, "missing-drain");
        assert_publication_refusal(&text, &html, cause);
    }

    #[test]
    fn both_reporters_state_the_same_drain_caveat() {
        for (label, report, verdict) in [
            ("unsettled", unsettled_drain(), DrainVerdict::QueuesNotEmpty),
            ("unscraped", never_scraped(), DrainVerdict::NeverScraped),
            ("unobserved", unobserved(), DrainVerdict::Unobserved),
        ] {
            assert!(report.meta.task_completeness.meets_publication_bar);
            assert!(!report.meets_publication_bar());
            let drain = report.drain.as_ref().expect("the fixture carries a drain");
            let caveat = drain_caveat(drain);
            let (text, html) = render_both(&report, label);
            assert!(text.contains(&caveat), "{label}: {text}");
            assert!(html.contains(&esc(&caveat)), "{label}: {html}");
            let cause = format!("write path not settled: {}", verdict.as_str());
            assert!(report.comparability.verdict.contains(&cause));
            assert_publication_refusal(&text, &html, &cause);
            if verdict != DrainVerdict::QueuesNotEmpty {
                assert!(!text.contains("is a floor"), "{label}: {text}");
                assert!(!html.contains("is a floor"), "{label}: {html}");
            }
        }
    }

    #[test]
    fn unconfirmed_ack_completion_is_unattested_at_read_time_in_both_formats() {
        let drain = DrainBarrierStats::declared_stages_unconfirmed_at_read();
        let report = comparable_with_drain(Some(drain));
        assert!(!report.meets_publication_bar());
        let (text, html) = render_both(&report, "unconfirmed-ack");
        let cause = "write-path completion was unattested when reads started";
        assert_publication_refusal(
            &text,
            &html,
            &format!(
                "write path not settled: {}",
                DrainVerdict::DeclaredStagesUnconfirmedAtRead.as_str()
            ),
        );
        for artifact in [&text, &html] {
            assert!(artifact.contains(cause));
            assert!(artifact.contains("Accuracy figures are unattested."));
            assert!(!artifact.contains("is a floor"));
        }
    }

    /// A settled write path is the expected case and earns no caveat on either
    /// surface, or the caveat's absence stops meaning anything.
    #[test]
    fn neither_reporter_invents_a_drain_caveat() {
        let observed_write_path = Some(DrainBarrierStats {
            extractor_items_written: Some(10),
            statement_rows_embedded: Some(10),
            flushed: true,
            verdict: Some(DrainVerdict::QueuesEmpty),
        });
        let report = comparable_with_drain(observed_write_path);
        let (text, html) = render_both(&report, "flushed");
        assert!(!text.contains("NOT proven settled"), "{text}");
        assert!(!html.contains("NOT proven settled"), "{html}");
    }
}
