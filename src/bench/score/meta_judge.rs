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

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::bench::core::instance::QuestionType;
use crate::bench::core::outcome::Verdict;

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

/// Verdict class labels in confusion-matrix index order: Correct(0),
/// Partial(1), Incorrect(2). Must stay in step with [`verdict_index`].
const CLASS_NAMES: [&str; 3] = ["correct", "partial", "incorrect"];

/// Index into the 3x3 agreement matrix.
///
/// `NotJudged` has no index: the meta-judge measures a JUDGE against human
/// labels, so an ungraded verdict is not a judgement to score. Callers filter
/// it out before building the matrix — see `LabeledVerdict::new`.
fn verdict_index(v: Verdict) -> Option<usize> {
    match v {
        Verdict::Correct => Some(0),
        Verdict::Partial => Some(1),
        Verdict::Incorrect => Some(2),
        Verdict::NotJudged => None,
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

/// Cohen's κ from a 3×3 confusion matrix. `p_o` is observed agreement (the
/// diagonal); `p_e` is expected-by-chance agreement from the marginals.
/// Returns `1.0` when there is no room to disagree (`p_e == 1`).
fn cohens_kappa(confusion: &[[usize; 3]; 3], n: usize) -> f64 {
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

// ---------------------------------------------------------------------------
// Gold label files
// ---------------------------------------------------------------------------

/// Sentinel stamped into every text field of every line of the shipped
/// template, and refused by [`parse_gold_set`] wherever it appears.
///
/// A template that parses is a template someone eventually runs and quotes a
/// number from, and a meta-eval against invented labels is worse than no
/// meta-eval: it manufactures confidence in a judge nobody checked.
///
/// The guard used to be a per-field prefix scan over `question`,
/// `system_answer` and `reference_answer` — the three fields step 2 of the
/// template's instructions tells a labeler to replace. That is precisely the
/// wrong three to check, because they are the ones a half-edited template no
/// longer has: a reviewer did step 2, skipped step 3 (the grading), and ran a
/// file whose every line still read `"id":"PLACEHOLDER-1"` and whose `gold`
/// was the template's filler verdict. It reported 1.0000 agreement and
/// κ 1.0000 over three verdicts nobody graded, with no warning.
///
/// So the scan is over the item's WHOLE serialized form (see
/// [`template_sentinel_field`]), not a list of field names: the sentinel is
/// the thing being detected, and a field added to [`GoldItem`] later is
/// covered without anyone remembering to extend a list. `gold` and
/// `question_type` are enums and cannot carry it, which is why a sentinel in
/// the free-text fields — `id` and `note` above all — has to be what trips the
/// refusal.
///
/// Matched case-INSENSITIVELY and anywhere in the value, not just at the
/// start. The costs are not symmetric: a false refusal costs one reworded
/// field and the error names it, while a false accept publishes a judge
/// validation that never happened. A genuine gold item that must contain the
/// word has to say it some other way, and that is the cheaper error.
///
/// A longer, less plausible sentinel would shrink the false-positive window
/// further, and it is deliberately not used: an ordinary English word is one
/// a labeler ALSO reaches for when leaving their own line half-finished
/// (`"note":"placeholder - still need to check this one"`), and such a file
/// must not be graded against either. The word being guessable is the point.
const TEMPLATE_SENTINEL: &str = "PLACEHOLDER";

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

/// Why a gold file was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoldError {
    /// 1-based line number, when the fault belongs to one line.
    pub line: Option<usize>,
    /// What is wrong, phrased so the labeler can fix the file.
    pub message: String,
}

impl fmt::Display for GoldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.line {
            Some(line) => write!(f, "line {line}: {}", self.message),
            None => write!(f, "{}", self.message),
        }
    }
}

impl std::error::Error for GoldError {}

/// Name of the first field of `item` carrying [`TEMPLATE_SENTINEL`], if any.
///
/// Walks the item's own serialized object rather than a hand-written list of
/// fields, so the guard cannot fall behind the struct. Serialization order is
/// `serde_json`'s map order (alphabetical), so the reported field is stable
/// for a given line.
fn template_sentinel_field(item: &GoldItem) -> Option<String> {
    let value = serde_json::to_value(item).ok()?;
    value.as_object()?.iter().find_map(|(field, value)| {
        value
            .as_str()?
            .to_uppercase()
            .contains(TEMPLATE_SENTINEL)
            .then(|| field.clone())
    })
}

impl GoldError {
    fn at(line: usize, message: impl Into<String>) -> Self {
        Self {
            line: Some(line),
            message: message.into(),
        }
    }
}

/// Parse a gold label file: one JSON [`GoldItem`] per line (JSONL), blank
/// lines and `#` comment lines ignored.
///
/// Strict and all-or-nothing on purpose. A malformed line fails the whole file
/// rather than being skipped, because a silently-dropped item moves the
/// denominator of every rate in the report without leaving a trace — the
/// agreement figure would still print, just over a set nobody chose. The same
/// reasoning rejects an unknown field (`deny_unknown_fields`): a misspelled
/// `refrence_answer` would otherwise leave the real field empty and blame the
/// judge for grading against nothing.
///
/// It also refuses any line carrying `TEMPLATE_SENTINEL` in any field, so no
/// descendant of the shipped template can be graded against until every field
/// of it has been replaced — see that constant for what the narrower guard let
/// through.
pub fn parse_gold_set(text: &str) -> Result<Vec<GoldItem>, GoldError> {
    let mut items: Vec<GoldItem> = Vec::new();
    let mut ids: BTreeSet<String> = BTreeSet::new();

    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let item: GoldItem = serde_json::from_str(trimmed)
            .map_err(|error| GoldError::at(line, format!("not a gold item: {error}")))?;

        // First, before any field-level complaint: a half-edited template is
        // not a file with a bad field, it is a file with no labels in it, and
        // saying so is the only message that leads anywhere.
        if let Some(field) = template_sentinel_field(&item) {
            return Err(GoldError::at(
                line,
                format!(
                    "`{field}` contains {TEMPLATE_SENTINEL}: this line is schema-template filler, \
                     not a human label. Replace EVERY field — the real question, the answer the \
                     system produced, and your own verdict — or delete the line. (The check is \
                     case-insensitive and covers every field, so a real item that must contain \
                     the word has to be reworded.)"
                ),
            ));
        }
        if item.id.trim().is_empty() {
            return Err(GoldError::at(line, "`id` is empty"));
        }
        if item.gold == Verdict::NotJudged {
            return Err(GoldError::at(
                line,
                "`gold` is `not_judged`, which is not a label: it records that nobody graded the \
                 item. Grade it, or delete the line.",
            ));
        }
        if item.question.trim().is_empty() {
            return Err(GoldError::at(line, "`question` is empty"));
        }
        if item.reference_answer.trim().is_empty() {
            return Err(GoldError::at(
                line,
                "`reference_answer` is empty; a judge with no reference has nothing to grade \
                 against",
            ));
        }
        if !ids.insert(item.id.clone()) {
            return Err(GoldError::at(
                line,
                format!(
                    "duplicate id `{}`; ids must be unique so a disagreement traces to one item",
                    item.id
                ),
            ));
        }
        items.push(item);
    }

    if items.is_empty() {
        return Err(GoldError {
            line: None,
            message: "no gold items: every line was blank or a `#` comment".to_owned(),
        });
    }
    Ok(items)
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

    /// One well-formed gold line, with every required field.
    fn gold_line(id: &str, gold: &str) -> String {
        format!(
            r#"{{"id":"{id}","question_type":"single_hop","question":"Where does Ana work?","system_answer":"At a bakery.","reference_answer":"A bakery.","gold":"{gold}"}}"#
        )
    }

    #[test]
    fn parses_well_formed_gold_file() {
        let text = format!(
            "# a comment line is ignored\n\n{}\n{}\n",
            gold_line("g1", "correct"),
            gold_line("g2", "incorrect"),
        );
        let items = parse_gold_set(&text).expect("well-formed");
        assert_eq!(items.len(), 2, "comment and blank line are not items");
        assert_eq!(items[0].id, "g1");
        assert_eq!(items[0].gold, Correct);
        assert_eq!(items[0].question_type, QuestionType::SingleHop);
        assert_eq!(items[1].gold, Incorrect);
        assert_eq!(items[1].note, "", "`note` defaults to empty");
    }

    #[test]
    fn optional_note_round_trips() {
        let line = r#"{"id":"g1","question_type":"temporal","question":"When?","system_answer":"March","reference_answer":"March 2024","gold":"partial","note":"month right, year absent"}"#;
        let items = parse_gold_set(line).expect("well-formed");
        assert_eq!(items[0].gold, Partial);
        assert_eq!(items[0].note, "month right, year absent");
    }

    #[test]
    fn malformed_line_fails_with_its_line_number() {
        let text = format!("{}\nnot json at all\n", gold_line("g1", "correct"));
        let error = parse_gold_set(&text).expect_err("second line is not JSON");
        assert_eq!(error.line, Some(2), "the message must point at the line");
        assert!(error.to_string().contains("line 2"), "{error}");
    }

    #[test]
    fn missing_field_fails_rather_than_defaulting() {
        // No `reference_answer` key at all.
        let line = r#"{"id":"g1","question_type":"single_hop","question":"Where?","system_answer":"Here","gold":"correct"}"#;
        let error = parse_gold_set(line).expect_err("missing reference_answer");
        assert!(
            error.to_string().contains("reference_answer"),
            "the error must name the missing field: {error}"
        );
    }

    #[test]
    fn unknown_field_fails_so_a_typo_is_not_silent() {
        // `refrence_answer` — one letter out. Accepting it would leave the
        // real field empty and blame the judge.
        let line = r#"{"id":"g1","question_type":"single_hop","question":"Where?","system_answer":"Here","refrence_answer":"There","reference_answer":"There","gold":"correct"}"#;
        let error = parse_gold_set(line).expect_err("unknown field");
        assert!(error.to_string().contains("refrence_answer"), "{error}");
    }

    #[test]
    fn empty_required_fields_and_not_judged_are_rejected() {
        let blank_reference = r#"{"id":"g1","question_type":"single_hop","question":"Where?","system_answer":"Here","reference_answer":"   ","gold":"correct"}"#;
        assert!(parse_gold_set(blank_reference)
            .expect_err("blank reference")
            .to_string()
            .contains("reference_answer"));

        let blank_question = r#"{"id":"g1","question_type":"single_hop","question":"","system_answer":"Here","reference_answer":"There","gold":"correct"}"#;
        assert!(parse_gold_set(blank_question)
            .expect_err("blank question")
            .to_string()
            .contains("question"));

        let ungraded = gold_line("g1", "not_judged");
        assert!(parse_gold_set(&ungraded)
            .expect_err("not_judged is not a label")
            .to_string()
            .contains("not_judged"));
    }

    #[test]
    fn empty_system_answer_is_a_valid_item() {
        // An empty answer is a real outcome; how a judge grades it is exactly
        // what a meta-eval is for.
        let line = r#"{"id":"g1","question_type":"single_hop","question":"Where?","system_answer":"","reference_answer":"A bakery","gold":"incorrect"}"#;
        let items = parse_gold_set(line).expect("empty system_answer is allowed");
        assert_eq!(items[0].gold, Incorrect);
    }

    #[test]
    fn duplicate_ids_are_rejected() {
        let text = format!(
            "{}\n{}\n",
            gold_line("g1", "correct"),
            gold_line("g1", "incorrect")
        );
        let error = parse_gold_set(&text).expect_err("duplicate id");
        assert_eq!(error.line, Some(2));
        assert!(error.to_string().contains("duplicate id"), "{error}");
    }

    #[test]
    fn template_placeholder_content_is_refused() {
        let line = r#"{"id":"example-1","question_type":"single_hop","question":"PLACEHOLDER: the real question","system_answer":"PLACEHOLDER: what the system said","reference_answer":"PLACEHOLDER: the reference","gold":"correct"}"#;
        let error = parse_gold_set(line).expect_err("template filler is not a label");
        assert!(error.to_string().contains("PLACEHOLDER"), "{error}");
    }

    /// The template as shipped, so the guard is tested against the real file
    /// rather than a copy of it that can drift.
    const TEMPLATE: &str = include_str!("../../../gold/TEMPLATE.placeholder-not-real-labels.jsonl");

    #[test]
    fn the_shipped_template_does_not_parse() {
        let first_item = TEMPLATE
            .lines()
            .position(|line| line.trim_start().starts_with('{'))
            .expect("the template ships example lines")
            + 1;
        let error = parse_gold_set(TEMPLATE).expect_err("the template carries no labels");
        assert_eq!(error.line, Some(first_item), "fails at its first item");
        assert!(error.to_string().contains("PLACEHOLDER"), "{error}");
    }

    #[test]
    fn template_with_only_the_three_old_fields_edited_is_refused() {
        // The reviewer's reproduction, and the reason the guard is no longer a
        // three-field prefix scan: copy the shipped template, do step 2 of its
        // own instructions (replace question / system_answer /
        // reference_answer), skip step 3 (grade it yourself), run it. That file
        // parsed, and `meta-judge` printed 1.0000 agreement and κ 1.0000 over
        // the template's filler verdicts.
        let mut edited = String::new();
        let mut lines = 0_usize;
        for raw in TEMPLATE.lines() {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut value: serde_json::Value =
                serde_json::from_str(trimmed).expect("every template item is JSON");
            let object = value
                .as_object_mut()
                .expect("every template item is an object");
            object.insert("question".to_owned(), "Where does Ana work?".into());
            object.insert("system_answer".to_owned(), "At a bakery.".into());
            object.insert("reference_answer".to_owned(), "A bakery.".into());
            edited.push_str(&value.to_string());
            edited.push('\n');
            lines += 1;
        }
        assert!(lines >= 3, "the template must ship example lines: {lines}");

        let error = parse_gold_set(&edited)
            .expect_err("a template with only the three old fields edited must not parse");
        assert_eq!(error.line, Some(1));
        // `id` is the cheapest tell the half-edit leaves behind, and the first
        // field alphabetically that still carries the sentinel.
        assert!(error.to_string().contains("`id`"), "{error}");
    }

    #[test]
    fn sentinel_in_any_single_field_is_refused() {
        // Each of these lines is well-formed and would have parsed under the
        // old three-field prefix scan.
        let cases = [
            (
                "id",
                r#"{"id":"PLACEHOLDER-1","question_type":"single_hop","question":"Where?","system_answer":"Here","reference_answer":"There","gold":"correct"}"#,
            ),
            (
                "note",
                r#"{"id":"g1","question_type":"single_hop","question":"Where?","system_answer":"Here","reference_answer":"There","gold":"correct","note":"PLACEHOLDER: schema filler, NOT a human label."}"#,
            ),
            (
                // Not at the start of the field: the old guard was anchored.
                "question",
                r#"{"id":"g1","question_type":"single_hop","question":"Where? (PLACEHOLDER)","system_answer":"Here","reference_answer":"There","gold":"correct"}"#,
            ),
            (
                // Case-insensitive: a lowercased half-edit is still a half-edit.
                "question",
                r#"{"id":"g1","question_type":"single_hop","question":"placeholder: the question","system_answer":"Here","reference_answer":"There","gold":"correct"}"#,
            ),
        ];
        for (field, line) in cases {
            let error = parse_gold_set(line).expect_err("sentinel anywhere is refused");
            assert!(
                error.to_string().contains(&format!("`{field}`")),
                "expected the error to name `{field}`: {error}"
            );
        }
    }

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
    fn comments_only_file_is_an_error_not_an_empty_report() {
        let error = parse_gold_set("# header\n\n  # indented\n").expect_err("no items");
        assert_eq!(error.line, None);
        assert!(error.to_string().contains("no gold items"), "{error}");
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
