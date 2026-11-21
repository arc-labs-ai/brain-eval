//! Meta-evaluation of the answer judge.
//!
//! "The LLM judge agrees with itself" is not validation. A judge is only
//! trustworthy once it is measured against a **gold** label set — a small
//! batch of (question, answer) pairs a human (or a task-grounded oracle) has
//! graded — and reported with the same rigour we demand of the system under
//! test:
//!
//! - **Agreement** — exact-match rate against gold, and a lenient
//!   adjacent-agreement rate that forgives only Correct↔Partial /
//!   Partial↔Incorrect confusions (never Correct↔Incorrect).
//! - **Chance-corrected agreement** — Cohen's κ, so a judge that scores well
//!   only because the labels are skewed (almost all Correct) is caught.
//! - **Bias** — mean signed score error (judge − gold). Positive ⇒ the judge
//!   systematically over-credits (grade inflation); negative ⇒ it under-credits.
//! - **Confusion matrix** — the full 3×3, so a specific failure mode (e.g.
//!   Partial graded Correct) is visible, not averaged away.
//! - **Sensitivity** — [`disagreement_rate`] over two runs of the same judge
//!   on the same items, for order- / style-perturbation robustness checks.
//! - **An interval on the agreement rate** — [`wilson_interval`], because the
//!   gold sets this command is actually run on are small and a bare rate from
//!   twenty items reads exactly like one from five hundred.
//!
//! Everything that computes a rate here is a pure function over verdict pairs,
//! so the arithmetic runs offline against a checked-in label set with no live
//! model. The labels themselves arrive through [`GoldItem`] /
//! [`parse_gold_set`]: a gold file carries the question, the system's answer and
//! the reference answer as well as the gold verdict, because a judge has to be
//! re-run over the same items to have anything to compare. Only the `gold` field
//! is withheld from the judge — that withholding is the measurement.
//!
//! The command that drives this is `brain-eval meta-judge <gold.jsonl>`; see the
//! README's "Judge meta-evaluation" section for the file format and for what an
//! agreement figure on N items does and does not license.

use serde::{Deserialize, Serialize};

use crate::bench::core::instance::QuestionType;
use crate::bench::core::outcome::Verdict;

mod agreement;
mod gold;

pub use agreement::{wilson_interval, AgreementInterval};
pub use gold::{parse_gold_set, GoldError};

use agreement::{cohens_kappa, verdict_index, CLASS_NAMES};

/// One graded item: what the gold label says, what the judge produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LabeledVerdict {
    /// Human / oracle gold label.
    pub gold: Verdict,
    /// The judge's verdict for the same item.
    pub judge: Verdict,
}

impl LabeledVerdict {
    /// Construct a pair.
    #[must_use]
    pub fn new(gold: Verdict, judge: Verdict) -> Self {
        Self { gold, judge }
    }
}

/// Meta-evaluation report for a judge over a gold set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JudgeMetaReport {
    /// Number of graded items.
    pub n: usize,
    /// Exact-match agreement rate in `[0,1]`.
    pub exact_agreement: f64,
    /// Adjacent agreement: exact matches plus one-step confusions
    /// (Correct↔Partial, Partial↔Incorrect). A Correct↔Incorrect flip never
    /// counts. In `[0,1]` and always `>= exact_agreement`.
    pub adjacent_agreement: f64,
    /// Cohen's κ — agreement corrected for chance. `1.0` perfect, `0.0`
    /// chance-level, negative worse than chance.
    pub cohens_kappa: f64,
    /// Mean signed score error (judge − gold), in `[-1,1]`. `> 0` ⇒ the judge
    /// over-credits on average; `< 0` ⇒ under-credits; `≈ 0` ⇒ unbiased.
    pub score_bias: f64,
    /// Mean absolute score error, in `[0,1]` — magnitude of disagreement
    /// regardless of direction.
    pub score_mae: f64,
    /// Row-major 3×3 confusion, indexed `[gold][judge]` with the order
    /// Correct(0), Partial(1), Incorrect(2).
    pub confusion: [[usize; 3]; 3],
}

impl JudgeMetaReport {
    /// A 95% interval on [`Self::exact_agreement`] — see [`wilson_interval`].
    ///
    /// Both the numerator and the denominator are read back out of the
    /// confusion matrix, which holds only graded pairs. A caller that counted
    /// its own input items instead would bound the rate over a population the
    /// rate was never computed over, and the two differ by every pair
    /// [`meta_evaluate`] skipped.
    #[must_use]
    pub fn agreement_interval(&self) -> Option<AgreementInterval> {
        let agreed: usize = (0..3).map(|i| self.confusion[i][i]).sum();
        wilson_interval(agreed, self.n)
    }

    /// How many graded items carry `gold` as their human label.
    ///
    /// Reads the matrix row, so the count is over the same graded pairs as
    /// [`Self::n`] — the denominator any rate built from it must use.
    /// `NotJudged` has no row and counts zero.
    #[must_use]
    pub fn gold_label_count(&self, gold: Verdict) -> usize {
        verdict_index(gold).map_or(0, |gi| self.confusion[gi].iter().sum())
    }

    /// Does the judge clear the trust bar? A conventional floor: exact
    /// agreement and κ both at or above the given thresholds, and the bias
    /// magnitude within `max_bias`. Callers pick the numbers per label set;
    /// there is no universal constant.
    #[must_use]
    pub fn passes(&self, min_agreement: f64, min_kappa: f64, max_bias: f64) -> bool {
        self.exact_agreement >= min_agreement
            && self.cohens_kappa >= min_kappa
            && self.score_bias.abs() <= max_bias
    }

    /// Render the report for a terminal. `judge_id` is the judge's own
    /// identity string (`LlmJudge::describe()`, or `heuristic`) — without it
    /// the numbers say nothing about *which* judge was measured, which is the
    /// one fact a reader needs before quoting them.
    ///
    /// The confusion matrix and the per-class rates are printed in full rather
    /// than summarised: the aggregate rate hides exactly the failure that
    /// matters most, a minority class the judge never gets right.
    #[must_use]
    pub fn to_text(&self, judge_id: &str) -> String {
        let mut s = String::from("=== judge meta-evaluation ===\n");
        s.push_str(&format!("judge     : {judge_id}\n"));
        s.push_str(&format!("items     : {} graded gold labels\n", self.n));
        s.push_str(&format!(
            "agreement : {:.4} exact   {:.4} lenient (adjacent only; correct<->incorrect never counts)\n",
            self.exact_agreement, self.adjacent_agreement
        ));
        s.push_str(&format!(
            "kappa     : {:.4} (Cohen's, chance-corrected)\n",
            self.cohens_kappa
        ));
        s.push_str(&format!(
            "bias      : {:+.4} signed (judge - gold; >0 over-credits)   {:.4} mean absolute\n",
            self.score_bias, self.score_mae
        ));

        s.push_str("confusion : rows = gold, cols = judge\n");
        s.push_str("              ");
        for name in CLASS_NAMES {
            s.push_str(&format!("{name:>11}"));
        }
        s.push('\n');
        for (gi, name) in CLASS_NAMES.iter().enumerate() {
            s.push_str(&format!("  {name:<12}"));
            for cell in &self.confusion[gi] {
                s.push_str(&format!("{cell:>11}"));
            }
            s.push('\n');
        }

        s.push_str("per-class : (gold class, how often the judge matched it)\n");
        for (gi, name) in CLASS_NAMES.iter().enumerate() {
            let total: usize = self.confusion[gi].iter().sum();
            let agreed = self.confusion[gi][gi];
            // A class with no gold items has no rate — printing 0.000 would
            // read as "the judge always gets this wrong".
            let rate = if total == 0 {
                "     n/a".to_owned()
            } else {
                #[allow(clippy::cast_precision_loss)]
                let value = agreed as f64 / total as f64;
                format!("{value:.4}")
            };
            s.push_str(&format!(
                "  {name:<12} n={total:<5} agreed {agreed:<5} rate {rate}\n"
            ));
        }
        s
    }
}

/// Meta-evaluate a judge from its labeled verdicts. Returns `None` for an empty
/// set — no rate is meaningful over zero items.
#[must_use]
pub fn meta_evaluate(labels: &[LabeledVerdict]) -> Option<JudgeMetaReport> {
    let n = labels.len();
    if n == 0 {
        return None;
    }

    let mut confusion = [[0_usize; 3]; 3];
    // Counted inside the loop, not taken from `labels.len()`: ungraded pairs
    // are skipped, and dividing agreement by a denominator that still
    // included them would understate every rate below.
    let mut graded = 0_usize;
    let mut exact = 0_usize;
    let mut adjacent = 0_usize;
    let mut signed = 0.0_f64;
    let mut abs = 0.0_f64;

    for l in labels {
        // An ungraded verdict on either side is not a judgement, so it is not
        // a data point about judge agreement. Skipping keeps it out of the
        // matrix AND out of every rate derived from it below, rather than
        // silently binning it as "incorrect".
        let (Some(gi), Some(ji)) = (verdict_index(l.gold), verdict_index(l.judge)) else {
            continue;
        };
        confusion[gi][ji] += 1;
        graded += 1;
        if gi == ji {
            exact += 1;
        }
        // Adjacent ⇒ index distance <= 1 (Correct↔Incorrect is distance 2).
        if gi.abs_diff(ji) <= 1 {
            adjacent += 1;
        }
        let d = l.judge.score() - l.gold.score();
        signed += d;
        abs += d.abs();
    }

    // Every pair was ungraded: there is no judge agreement to report.
    if graded == 0 {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let nf = graded as f64;
    let exact_agreement = exact as f64 / nf;
    let adjacent_agreement = adjacent as f64 / nf;
    let score_bias = signed / nf;
    let score_mae = abs / nf;
    let cohens_kappa = cohens_kappa(&confusion, graded);

    Some(JudgeMetaReport {
        n: graded,
        exact_agreement,
        adjacent_agreement,
        cohens_kappa,
        score_bias,
        score_mae,
        confusion,
    })
}

/// Fraction of items on which two verdict streams (e.g. the same judge run
/// twice with perturbed answer order or phrasing) disagree. A robust,
/// low-variance judge keeps this near zero. Returns `None` on length mismatch
/// or empty input — the two runs must be aligned item-for-item.
#[must_use]
pub fn disagreement_rate(run_a: &[Verdict], run_b: &[Verdict]) -> Option<f64> {
    if run_a.is_empty() || run_a.len() != run_b.len() {
        return None;
    }
    let disagreements = run_a
        .iter()
        .zip(run_b.iter())
        .filter(|(a, b)| a != b)
        .count();
    #[allow(clippy::cast_precision_loss)]
    Some(disagreements as f64 / run_a.len() as f64)
}

/// One human-labeled item: everything the judge needs to grade the item, plus
/// the verdict a human already gave it.
///
/// This is the INPUT to a meta-eval; a [`LabeledVerdict`] is what one becomes
/// once a judge has graded the same item. The judge is handed every field here
/// except `gold`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GoldItem {
    /// Stable id, unique within the file. Carried into the judge call so a
    /// disagreement can be traced back to the line that produced it.
    pub id: String,
    /// Question category, as a [`QuestionType`] tag (`single_hop`,
    /// `multi_hop`, `temporal`, `knowledge_update`, `abstention`,
    /// `preference`, `context_execution`, `adversarial`, `other`).
    ///
    /// Required, not defaulted: the judge's rubric is category-aware — an
    /// abstention question wants a refusal, a knowledge-update question wants
    /// the newest value — so an item that does not name its category would be
    /// graded under a rubric nobody chose, and the disagreement would be
    /// attributed to the judge.
    pub question_type: QuestionType,
    /// The question as it was asked.
    pub question: String,
    /// The answer the system under test produced. May be empty — an empty
    /// answer is a real outcome, and how a judge grades it is worth measuring.
    pub system_answer: String,
    /// The dataset's reference answer, the thing `system_answer` is graded
    /// against.
    pub reference_answer: String,
    /// The human's verdict. `not_judged` is rejected: a gold set records what
    /// a human decided, and `not_judged` records that nobody did.
    pub gold: Verdict,
    /// Optional free text from the labeler — why this verdict, which is the
    /// only durable defence when a judge disagrees and someone has to decide
    /// who was right.
    #[serde(default)]
    pub note: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use Verdict::{Correct, Incorrect, Partial};

    fn pairs(v: &[(Verdict, Verdict)]) -> Vec<LabeledVerdict> {
        v.iter().map(|&(g, j)| LabeledVerdict::new(g, j)).collect()
    }

    #[test]
    fn perfect_judge_scores_perfectly() {
        let labels = pairs(&[
            (Correct, Correct),
            (Partial, Partial),
            (Incorrect, Incorrect),
            (Correct, Correct),
        ]);
        let r = meta_evaluate(&labels).expect("non-empty");
        assert!((r.exact_agreement - 1.0).abs() < 1e-9);
        assert!((r.adjacent_agreement - 1.0).abs() < 1e-9);
        assert!((r.cohens_kappa - 1.0).abs() < 1e-9);
        assert!(r.score_bias.abs() < 1e-9 && r.score_mae.abs() < 1e-9);
        assert!(r.passes(0.9, 0.8, 0.05));
    }

    #[test]
    fn grade_inflation_shows_positive_bias() {
        // Judge upgrades every Partial to Correct and every Incorrect to Partial.
        let labels = pairs(&[
            (Partial, Correct),
            (Incorrect, Partial),
            (Partial, Correct),
            (Incorrect, Partial),
        ]);
        let r = meta_evaluate(&labels).expect("non-empty");
        assert!(r.score_bias > 0.0, "over-crediting => positive bias: {r:?}");
        assert!((r.exact_agreement).abs() < 1e-9, "never exactly agrees");
        // All confusions are one step, so adjacent agreement is full.
        assert!((r.adjacent_agreement - 1.0).abs() < 1e-9);
        assert!(!r.passes(0.5, 0.0, 0.1));
    }

    #[test]
    fn correct_incorrect_flip_is_not_adjacent() {
        let labels = pairs(&[(Correct, Incorrect), (Incorrect, Correct)]);
        let r = meta_evaluate(&labels).expect("non-empty");
        assert!(r.adjacent_agreement.abs() < 1e-9, "distance-2 flips: {r:?}");
        assert!(r.cohens_kappa < 0.0, "worse than chance");
    }

    #[test]
    fn confusion_matrix_indices() {
        let labels = pairs(&[(Correct, Partial), (Correct, Partial), (Partial, Partial)]);
        let r = meta_evaluate(&labels).expect("non-empty");
        assert_eq!(r.confusion[0][1], 2, "two gold-Correct graded Partial");
        assert_eq!(r.confusion[1][1], 1, "one gold-Partial graded Partial");
    }

    #[test]
    fn empty_set_has_no_report() {
        assert!(meta_evaluate(&[]).is_none());
    }

    #[test]
    fn disagreement_rate_basics() {
        let a = [Correct, Partial, Incorrect];
        let b = [Correct, Incorrect, Incorrect];
        assert!((disagreement_rate(&a, &b).expect("aligned") - 1.0 / 3.0).abs() < 1e-9);
        assert!(
            disagreement_rate(&a, &[Correct]).is_none(),
            "length mismatch"
        );
        assert!(disagreement_rate(&[], &[]).is_none());
    }

    #[test]
    fn report_interval_and_class_counts_use_the_graded_denominator() {
        // Three agreeing pairs plus one the judge never graded. Every figure
        // must be over the three, not the four: a caller counting its own
        // input items would bound a rate computed over a different set.
        let labels = pairs(&[
            (Correct, Correct),
            (Partial, Partial),
            (Incorrect, Incorrect),
            (Partial, Verdict::NotJudged),
        ]);
        let r = meta_evaluate(&labels).expect("three graded pairs");
        assert_eq!(r.n, 3);
        assert_eq!(r.gold_label_count(Partial), 1, "the ungraded pair is out");
        assert_eq!(r.gold_label_count(Verdict::NotJudged), 0, "no row");

        let ci = r.agreement_interval().expect("n > 0");
        assert_eq!((ci.successes, ci.n), (3, 3));
        assert!((ci.point - 1.0).abs() < 1e-12);
        assert!(
            ci.lower < 0.5,
            "a 3-item perfect score is not precise: {ci:?}"
        );
    }

    #[test]
    fn to_text_shows_every_class_and_the_judge_identity() {
        let labels = pairs(&[
            (Correct, Correct),
            (Partial, Correct),
            (Incorrect, Incorrect),
        ]);
        let text = meta_evaluate(&labels)
            .expect("non-empty")
            .to_text("llm:openai:gpt-4o-mini@v3");
        assert!(text.contains("llm:openai:gpt-4o-mini@v3"), "{text}");
        for name in CLASS_NAMES {
            assert!(text.contains(name), "class {name} missing from:\n{text}");
        }
        assert!(text.contains("exact"), "{text}");
        assert!(text.contains("kappa"), "{text}");
    }

    #[test]
    fn to_text_prints_no_rate_for_an_absent_class() {
        // No gold `partial` items at all: a 0.0000 rate would read as "the
        // judge never gets partials right".
        let labels = pairs(&[(Correct, Correct), (Incorrect, Incorrect)]);
        let text = meta_evaluate(&labels)
            .expect("non-empty")
            .to_text("heuristic");
        let partial_row = text
            .lines()
            .find(|line| line.trim_start().starts_with("partial") && line.contains("n="))
            .expect("per-class partial row");
        assert!(partial_row.contains("n/a"), "{partial_row}");
    }
}
