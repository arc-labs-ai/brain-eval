//! Token accounting — the three-state token metric and the run summary built
//! from it.
//!
//! A side the protocol never reported is `unavailable`, never a synthetic
//! zero, and a combined figure is withheld unless every side it sums was
//! reported.

use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::bench::core::outcome::QuestionResult;

/// A token metric that can distinguish an observed zero from no wire value.
///
/// The current protocol does not report token counts, so benchmark reports
/// must carry the latter state instead of presenting a synthetic zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenMetric(Option<f64>);

impl TokenMetric {
    /// A metric for which the protocol supplied no token count.
    #[must_use]
    pub const fn unavailable() -> Self {
        Self(None)
    }

    /// A metric backed by a token count reported by the protocol.
    #[must_use]
    pub const fn reported(value: f64) -> Self {
        Self(Some(value))
    }

    /// Whether this metric has a server-reported value.
    #[must_use]
    pub const fn is_available(self) -> bool {
        self.0.is_some()
    }
}

impl Default for TokenMetric {
    fn default() -> Self {
        Self::unavailable()
    }
}

impl fmt::Display for TokenMetric {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Some(value) => match formatter.precision() {
                Some(precision) => write!(formatter, "{value:.prec$}", prec = precision),
                None => write!(formatter, "{value}"),
            },
            None => formatter.write_str("unavailable"),
        }
    }
}

impl Serialize for TokenMetric {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for TokenMetric {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Option::<f64>::deserialize(deserializer).map(Self)
    }
}

/// Token usage summary across all questions.
///
/// Every field is gated on its own evidence: the two server-side sides are
/// plumbed independently, so one of them being reported says nothing about
/// the other. See `compute_token_stats`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenStats {
    /// Average write tokens per question, or unavailable when no question
    /// reported a write count.
    pub write_avg: TokenMetric,
    /// Average read tokens per question, or unavailable when no question
    /// reported a read count.
    pub read_avg: TokenMetric,
    /// Average write + read tokens per question, or unavailable unless BOTH
    /// sides reported: a sum that silently omits one side is a floor.
    pub total_avg: TokenMetric,
    /// Write + read across the entire run, under the same both-sides rule as
    /// [`Self::total_avg`].
    pub grand_total: TokenMetric,
    /// Average harness-side answer-synthesis tokens per question.
    ///
    /// Our own cost, not Brain's: the synthesis call is what turns retrieved
    /// memories into an answer to grade. Kept out of the four figures above
    /// so a dearer synthesis model cannot read as a dearer store.
    pub synth_avg: TokenMetric,
    /// Harness-side synthesis tokens across the entire run.
    ///
    /// Unavailable unless EVERY question reported one, the same rule
    /// `LlmJudge::judge_token_total` applies to grading spend: a sum over the
    /// subset that reported is a floor, and a floor printed as a total is a
    /// wrong number.
    pub synth_total: TokenMetric,
}

pub(super) fn compute_token_stats(results: &[QuestionResult]) -> TokenStats {
    // A SIDE THAT TOTALS ZERO IS UNMEASURED, NOT FREE.
    //
    // `QuestionResult::tokens_write` / `tokens_read` are plain `u64`, so they
    // carry no "unmeasured" state of their own and every question starts at 0.
    // Averaging those placeholders straight would publish an unknown as a hard
    // zero — the claim `TokenMetric` exists to avoid.
    //
    // Each side is therefore gated on ITS OWN total, not on the pair's. The
    // two are plumbed independently and the read side comes first, because
    // that is where the LLM is: a run with `tokens_read` wired while
    // `tokens_write` is still the placeholder is the realistic intermediate
    // state, and a shared gate would print `write_avg: 0.0` for it — "writing
    // cost nothing" — as a measurement.
    //
    // This does mean a side that genuinely spent nothing cannot be told apart
    // from one nobody metered. That ambiguity is in the field type, not here:
    // it ends when `tokens_write` / `tokens_read` become `Option<u64>` and the
    // runner fills them from provider usage, at which point this function
    // should average over the questions that reported a count.
    if results.is_empty() {
        return TokenStats::default();
    }
    let total = |pick: fn(&QuestionResult) -> u64| {
        results
            .iter()
            .map(pick)
            .fold(0_u64, |acc, n| acc.saturating_add(n))
    };
    let write_total = total(|r| r.tokens_write);
    let read_total = total(|r| r.tokens_read);

    // The denominator is every question asked, not only the metered ones:
    // what the figure answers is "what did a question of this benchmark
    // cost", and the per-question fields cannot say which questions were
    // metered anyway.
    #[allow(clippy::cast_precision_loss)]
    let denominator = results.len() as f64;
    #[allow(clippy::cast_precision_loss)]
    let widen = |value: u64| value as f64;
    let avg = |sum: u64| TokenMetric::reported(widen(sum) / denominator);
    let gated_avg = |sum: u64| {
        if sum > 0 {
            avg(sum)
        } else {
            TokenMetric::unavailable()
        }
    };

    // The combined figures need BOTH sides. Summing a reported side with an
    // unmetered one yields a floor, and a floor labelled `total` is the same
    // defect one level up.
    let (total_avg, grand_total) = if write_total > 0 && read_total > 0 {
        let both = write_total.saturating_add(read_total);
        (avg(both), TokenMetric::reported(widen(both)))
    } else {
        (TokenMetric::unavailable(), TokenMetric::unavailable())
    };

    // `synth_tokens` is already `Option<u64>`, so it needs none of the gating
    // above — but `None` covers both "no call was made" and "the provider
    // stopped reporting usage", so a sum across a run where any question is
    // `None` is a floor. Publish only when every question reported.
    let synth_total = results
        .iter()
        .map(|r| r.synth_tokens)
        .try_fold(0_u64, |acc, n| Some(acc.saturating_add(n?)));
    let (synth_avg, synth_total) = match synth_total {
        Some(sum) => (avg(sum), TokenMetric::reported(widen(sum))),
        None => (TokenMetric::unavailable(), TokenMetric::unavailable()),
    };

    TokenStats {
        write_avg: gated_avg(write_total),
        read_avg: gated_avg(read_total),
        total_avg,
        grand_total,
        synth_avg,
        synth_total,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::core::outcome::{AnswerKind, Verdict};
    use crate::bench::score::metrics::{compute_full_metrics, tests::qr};

    #[test]
    fn unavailable_tokens_do_not_render_as_zero() {
        let metrics =
            compute_full_metrics(&[qr(AnswerKind::Single, Verdict::Correct, "Berlin")], &[]);

        assert!(!metrics.tokens.write_avg.is_available());
        assert!(!metrics.tokens.read_avg.is_available());
        assert_eq!(format!("{:.1}", metrics.tokens.write_avg), "unavailable");
        assert_eq!(format!("{}", metrics.tokens.grand_total), "unavailable");
        assert!(TokenMetric::reported(0.0).is_available());
    }

    /// The counts a run DOES report must reach the summary.
    ///
    /// `compute_token_stats` used to ignore its argument and hand back
    /// `TokenStats::default()`, so the aggregation was a dead end: wiring
    /// provider usage into `QuestionResult` would have changed nothing in any
    /// report. Reported counts have to survive the aggregation for the plumbing
    /// to be worth landing.
    #[test]
    fn reported_tokens_reach_the_summary() {
        let mut first = qr(AnswerKind::Single, Verdict::Correct, "Berlin");
        first.tokens_write = 300;
        first.tokens_read = 100;
        let mut second = qr(AnswerKind::Single, Verdict::Correct, "Berlin");
        second.tokens_write = 100;
        second.tokens_read = 0;

        let tokens = compute_full_metrics(&[first, second], &[]).tokens;

        assert_eq!(format!("{:.1}", tokens.write_avg), "200.0");
        assert_eq!(format!("{:.1}", tokens.read_avg), "50.0");
        assert_eq!(format!("{:.1}", tokens.total_avg), "250.0");
        assert_eq!(format!("{}", tokens.grand_total), "500");
    }

    /// Two properties at once, because they constrain each other.
    ///
    /// A question with no count still sits in the DENOMINATOR: the average
    /// being reported is cost per question asked, not per metered question,
    /// and the per-question fields cannot say which is which.
    ///
    /// But the AVAILABILITY of each side is its own. Read tokens get plumbed
    /// first — that is where the LLM is — so a run with read counts beside a
    /// never-filled `tokens_write` is what the intermediate state looks like.
    /// Gating the pair on their grand total printed `write_avg: 0.0` for it,
    /// publishing "writing cost zero tokens" as a measurement.
    #[test]
    fn an_unmetered_side_stays_unavailable_beside_a_metered_one() {
        let mut metered = qr(AnswerKind::Single, Verdict::Correct, "Berlin");
        metered.tokens_read = 400;
        let unmetered = qr(AnswerKind::Single, Verdict::Correct, "Berlin");

        let tokens = compute_full_metrics(&[metered, unmetered], &[]).tokens;

        assert_eq!(format!("{:.1}", tokens.read_avg), "200.0");
        assert!(
            !tokens.write_avg.is_available(),
            "no question reported a write count, so there is no write figure"
        );
        assert_eq!(format!("{:.1}", tokens.write_avg), "unavailable");
        assert!(
            !tokens.total_avg.is_available() && !tokens.grand_total.is_available(),
            "write + read over an unmetered write side is a floor, not a total"
        );
    }

    /// Synthesis spend is ours, not the store's, and it is a bill only when
    /// every question's call reported usage. A sum over the subset that did
    /// understates the run, so it publishes as unavailable instead.
    #[test]
    fn synthesis_spend_publishes_only_when_every_question_reported_it() {
        let mut reported = qr(AnswerKind::Single, Verdict::Correct, "Berlin");
        reported.synth_tokens = Some(900);
        let mut also_reported = qr(AnswerKind::Single, Verdict::Correct, "Berlin");
        also_reported.synth_tokens = Some(100);
        let abstained = qr(AnswerKind::None, Verdict::Correct, "I don't know.");

        let full = compute_full_metrics(&[reported.clone(), also_reported.clone()], &[]).tokens;
        assert_eq!(format!("{:.1}", full.synth_avg), "500.0");
        assert_eq!(format!("{}", full.synth_total), "1000");
        // Harness spend must not leak into the server-side figures.
        assert!(!full.grand_total.is_available(), "{}", full.grand_total);

        let partial = compute_full_metrics(&[reported, also_reported, abstained], &[]).tokens;
        assert!(!partial.synth_avg.is_available());
        assert!(!partial.synth_total.is_available());
    }
}
