//! The 1.0 / 0.5 / 0.0 grading scale, and what a mean score over it means.

/// Points earned under the grading scale the scorer actually uses:
/// correct 1.0, partial 0.5, incorrect 0.0.
pub(super) fn scored_points(correct: usize, partial: usize) -> f64 {
    correct as f64 + partial as f64 * 0.5
}

/// Which scoring regime produced a mean score, and — when partials
/// contributed — how much of the figure they are.
///
/// With no partials the mean score IS the binary correct/graded rate and is
/// directly comparable with a binary-scored published number. With partials
/// it is not, and the only honest thing to print beside it is the share of
/// the score they carry plus the binary re-score a leaderboard would read.
///
/// `judge_type` is needed because the heuristic judge is now binary too, so
/// the partial-free branch no longer implies an LLM-graded run. A matching
/// REGIME is not a matching JUDGE: the heuristic grader agrees with the LLM
/// judge on 79 of 199 answers, with 45 Correct↔Incorrect flips, and conv-26's
/// 0.4925 re-reads as 0.1759 under it. Comparable arithmetic over
/// incomparable grades is still not comparable.
pub(super) fn scoring_regime(
    correct: usize,
    partial: usize,
    graded: usize,
    judge_type: &str,
) -> String {
    if graded == 0 {
        return "not measured — no answer was graded, so no scoring regime applies".to_owned();
    }
    if partial == 0 && judge_type == "heuristic" {
        return format!(
            "binary, heuristically graded — every one of the {graded} graded answers scored 1.0 or 0.0, \
             the same regime as published numbers, but the grades are the heuristic judge's, which \
             disagreed with the LLM judge on 120 of the 199 answers both have graded. Read this as a \
             floor; it is not publishable"
        );
    }
    if partial == 0 {
        return format!(
            "binary — no partial credits, so every one of the {graded} graded answers scored 1.0 or 0.0 \
             and this figure is directly comparable with binary-scored published numbers"
        );
    }
    let points = scored_points(correct, partial);
    let partial_points = partial as f64 * 0.5;
    let share = if points > 0.0 {
        partial_points / points * 100.0
    } else {
        0.0
    };
    let binary = correct as f64 / graded as f64;
    format!(
        "PARTIAL CREDIT — {partial} partial answer(s) at 0.5 contribute {partial_points:.1} of the \
         {points:.1} scored points ({share:.1}% of the figure); re-scored binary (a partial counts \
         wrong) it reads {binary:.4} ({correct}/{graded}). Do NOT quote the figure above against \
         binary-scored published numbers"
    )
}

/// How a mean score was earned, for the parenthetical beside it.
///
/// A half-credit score cannot be produced by a correct/total fraction, so
/// printing one there invites the reader to conclude the report is wrong.
/// This spells the arithmetic out instead.
pub(super) fn score_breakdown(
    correct: usize,
    partial: usize,
    incorrect: usize,
    graded: usize,
) -> String {
    if graded == 0 {
        return "no graded questions".to_owned();
    }
    if partial == 0 {
        return format!("{correct}/{graded} correct, no partial credit");
    }
    format!(
        "{:.1}/{graded} points: {correct} correct, {partial} partial at 0.5, {incorrect} incorrect",
        scored_points(correct, partial)
    )
}

#[cfg(test)]
mod tests {
    use super::scoring_regime;

    /// The heuristic-judge run that motivated this: 0.4925 is 35 outright
    /// correct answers plus 126 half credits. The line must say so, and it
    /// must offer the binary re-score, because 0.4925 next to a binary
    /// 0.58 is not a comparison.
    #[test]
    fn scoring_regime_quantifies_the_partial_credit_share() {
        let note = scoring_regime(35, 126, 199, "llm:openai:gpt-4o-mini@v3");
        assert!(note.contains("PARTIAL CREDIT"), "{note}");
        assert!(note.contains("126 partial answer(s) at 0.5"), "{note}");
        assert!(note.contains("63.0 of the 98.0 scored points"), "{note}");
        assert!(note.contains("64.3% of the figure"), "{note}");
        assert!(note.contains("0.1759 (35/199)"), "{note}");
        assert!(note.contains("Do NOT quote"), "{note}");
    }

    #[test]
    fn scoring_regime_says_a_partial_free_run_is_binary() {
        let note = scoring_regime(134, 0, 199, "llm:openai:gpt-4o-mini@v3");
        assert!(note.starts_with("binary"), "{note}");
        assert!(note.contains("directly comparable"), "{note}");
        assert!(!note.contains("PARTIAL CREDIT"), "{note}");
    }

    /// The heuristic judge is binary now too, so the partial-free branch no
    /// longer implies an LLM-graded run. A matching regime is not a matching
    /// judge, and the old line called such a run directly comparable.
    #[test]
    fn scoring_regime_does_not_call_a_heuristic_run_comparable() {
        let note = scoring_regime(134, 0, 199, "heuristic");
        assert!(note.starts_with("binary"), "{note}");
        assert!(note.contains("heuristically graded"), "{note}");
        assert!(note.contains("not publishable"), "{note}");
        assert!(
            !note.contains("directly comparable"),
            "a heuristic run must not claim comparability: {note}"
        );
    }

    #[test]
    fn scoring_regime_does_not_claim_a_regime_without_grading() {
        let note = scoring_regime(0, 0, 0, "heuristic");
        assert!(note.contains("not measured"), "{note}");
        assert!(!note.contains("binary"), "{note}");
    }
}
