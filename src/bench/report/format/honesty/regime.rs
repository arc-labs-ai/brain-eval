//! The scoring regime that produced a mean score, and the points it reconstructs.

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
pub fn partial_share(partial_points: f64, points: f64) -> f64 {
    if points > 0.0 {
        partial_points / points * 100.0
    } else {
        0.0
    }
}
