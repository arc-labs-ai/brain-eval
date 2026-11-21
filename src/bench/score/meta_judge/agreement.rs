//! Chance-corrected judge agreement — the 3x3 confusion index, Cohen's κ,
//! and the interval on an agreement rate.

use serde::Serialize;

use crate::bench::core::outcome::Verdict;

/// Verdict class labels in confusion-matrix index order: Correct(0),
/// Partial(1), Incorrect(2). Must stay in step with [`verdict_index`].
pub(super) const CLASS_NAMES: [&str; 3] = ["correct", "partial", "incorrect"];

/// Index into the 3x3 agreement matrix.
///
/// `NotJudged` has no index: the meta-judge measures a JUDGE against human
/// labels, so an ungraded verdict is not a judgement to score. Callers filter
/// it out before building the matrix — see `LabeledVerdict::new`.
pub(super) fn verdict_index(v: Verdict) -> Option<usize> {
    match v {
        Verdict::Correct => Some(0),
        Verdict::Partial => Some(1),
        Verdict::Incorrect => Some(2),
        Verdict::NotJudged => None,
    }
}

/// Cohen's κ from a 3×3 confusion matrix. `p_o` is observed agreement (the
/// diagonal); `p_e` is expected-by-chance agreement from the marginals.
/// Returns `1.0` when there is no room to disagree (`p_e == 1`).
pub(super) fn cohens_kappa(confusion: &[[usize; 3]; 3], n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let nf = n as f64;

    let mut agree = 0_usize;
    let mut row_tot = [0_usize; 3];
    let mut col_tot = [0_usize; 3];
    for (gi, row) in confusion.iter().enumerate() {
        for (ji, &c) in row.iter().enumerate() {
            row_tot[gi] += c;
            col_tot[ji] += c;
            if gi == ji {
                agree += c;
            }
        }
    }
    let p_o = agree as f64 / nf;
    #[allow(clippy::cast_precision_loss)]
    let p_e: f64 = (0..3)
        .map(|i| (row_tot[i] as f64 / nf) * (col_tot[i] as f64 / nf))
        .sum();
    if (1.0 - p_e).abs() < f64::EPSILON {
        // No expected disagreement: perfect iff observed is also perfect.
        return if (p_o - 1.0).abs() < f64::EPSILON {
            1.0
        } else {
            0.0
        };
    }
    (p_o - p_e) / (1.0 - p_e)
}

// ---------------------------------------------------------------------------
// Interval on the agreement rate
// ---------------------------------------------------------------------------

/// Two-sided 95% standard-normal quantile, `z_{0.975}`.
const Z_975: f64 = 1.959_963_984_540_054_5;

/// A two-sided interval on an agreement rate, carrying the method that
/// produced it so no formatter can print the bounds without naming them.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct AgreementInterval {
    /// The observed rate, `successes / n`. NOT the midpoint of the interval:
    /// the Wilson interval is centred on a shrunken estimate, so it is
    /// asymmetric about the point and must not be rendered as `point ± h`.
    pub point: f64,
    /// Lower bound, clamped to `0.0`.
    pub lower: f64,
    /// Upper bound, clamped to `1.0`.
    pub upper: f64,
    /// Confidence level the bounds were computed at.
    pub level: f64,
    /// Items the judge agreed with gold on.
    pub successes: usize,
    /// Graded items the rate was computed over.
    pub n: usize,
    /// Stable identifier for the method, recorded in JSON output.
    pub method: &'static str,
}

/// 95% Wilson score interval for a binomial proportion `successes / n`.
/// `None` when `n == 0` or the counts are impossible.
///
/// WHY NOT A BOOTSTRAP. Agreement is a mean over per-item 0/1 indicators, so a
/// nonparametric bootstrap looks applicable — but when every indicator is
/// identical (a small gold set the judge agrees with throughout: the first
/// thing anyone runs) every resample has the same mean, the percentile
/// interval collapses, and the report prints `±0.0000`. That is a stronger
/// false claim than printing no interval at all: three agreeing items cannot
/// license "the judge agrees 100% of the time". A bootstrap cannot recover
/// spread a degenerate sample does not contain; a binomial method does not
/// need it to.
///
/// WHY WILSON. Wilson and Clopper-Pearson are the two standard choices.
/// Clopper-Pearson is exact but needs an inverse incomplete beta, and it is
/// conservative — its nominal 95% coverage is typically well above 95%. Wilson
/// is closed-form, stays inside `[0,1]`, and is non-degenerate at
/// `successes == 0` and `successes == n`, which is precisely the case the
/// bootstrap could not handle. (Brown, Cai & DasGupta 2001 recommend it over
/// both Wald and exact at these sample sizes.) For 3 of 3 it gives
/// `[0.4385, 1.0000]`; Clopper-Pearson would give a lower bound near `0.29`.
///
/// ASSUMPTIONS, which are the reader's to check and not this function's: the
/// `n` items are independent draws from one population, and the judge's
/// chance of matching gold is the same for each. A gold set stratified by
/// verdict class, or drawn from one conversation, or hand-picked from the
/// items the judge already got right, violates them — and the interval then
/// bounds nothing transferable, however narrow it looks.
#[must_use]
pub fn wilson_interval(successes: usize, n: usize) -> Option<AgreementInterval> {
    if n == 0 || successes > n {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let (k, nf) = (successes as f64, n as f64);
    let z2 = Z_975 * Z_975;
    let denom = nf + z2;
    // Centre is the success count shifted by z²/2 — the shrinkage that keeps
    // the interval off the 0 and 1 boundaries.
    let centre = (k + z2 / 2.0) / denom;
    let half = (Z_975 / denom) * (k * (nf - k) / nf + z2 / 4.0).sqrt();
    Some(AgreementInterval {
        point: k / nf,
        lower: (centre - half).max(0.0),
        upper: (centre + half).min(1.0),
        level: 0.95,
        successes,
        n,
        method: "wilson_score",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wilson_interval_matches_the_published_value() {
        // 8/10 at 95%: the textbook Wilson interval is [0.490, 0.943]. Checked
        // against a published figure so an algebra slip cannot pass.
        let ci = wilson_interval(8, 10).expect("non-empty");
        assert!((ci.point - 0.8).abs() < 1e-12);
        assert!((ci.lower - 0.490_163).abs() < 1e-5, "{ci:?}");
        assert!((ci.upper - 0.943_318).abs() < 1e-5, "{ci:?}");
        assert_eq!(ci.method, "wilson_score");
        assert!((ci.level - 0.95).abs() < 1e-12);
    }

    #[test]
    fn wilson_interval_is_not_degenerate_at_the_boundaries() {
        // The defect this replaces: the bootstrap over three identical 0/1
        // indicators reported `±0.0000`, i.e. infinite precision from three
        // items. Three agreeing items cannot exclude a judge that agrees two
        // times in three.
        let all = wilson_interval(3, 3).expect("non-empty");
        assert!((all.point - 1.0).abs() < 1e-12);
        assert!(all.lower > 0.0 && all.lower < 0.5, "{all:?}");
        assert!((all.lower - 0.438_503).abs() < 1e-5, "{all:?}");
        assert!((all.upper - 1.0).abs() < 1e-12, "clamped to 1: {all:?}");

        let none = wilson_interval(0, 1).expect("non-empty");
        assert!((none.point).abs() < 1e-12);
        assert!((none.lower).abs() < 1e-12, "clamped to 0: {none:?}");
        assert!(none.upper > 0.5, "one miss does not prove 0%: {none:?}");

        // Monotone in n: more agreeing items raise the floor.
        let wider = wilson_interval(20, 20).expect("non-empty");
        assert!(wider.lower > all.lower, "{wider:?} vs {all:?}");
    }

    #[test]
    fn wilson_interval_rejects_impossible_counts() {
        assert!(wilson_interval(0, 0).is_none(), "no items, no interval");
        assert!(wilson_interval(4, 3).is_none(), "more hits than items");
    }
}
