//! Answer judging.
//!
//! Two paths, and **both are binary**: an answer is correct, or it is not.
//!
//! - **Heuristic** (always available): case-insensitive verbatim
//!   containment of the ground truth. Cheap, deterministic, free. Honest
//!   for fact-style benchmarks (DMR), where the gold answer *is* a string
//!   the answer has to contain; a conservative floor on free-form ones
//!   (LME, LoCoMo), where it is a diagnostic and not a publishable
//!   accuracy.
//! - **LLM-as-judge** (behind the `live-llm` feature): a `{reasoning,
//!   correct}` verdict from a real model, which is the protocol LoCoMo and
//!   LongMemEval are actually graded under. Required for honest numbers on
//!   either.
//!
//! The heuristic judge used to emit a third verdict, `Verdict::Partial`,
//! worth half a point. It no longer does — see
//! [`judge_answer_heuristic`]'s "Why there is no partial credit" for the
//! measurement that killed it and for what that did to previously
//! published heuristic numbers.
//!
//! The `live-llm` path is intentionally not wired into the runner
//! yet — Brain doesn't expose a per-request LLM call surface from
//! `brain-db-sdk`. The hook lives here so it can be filled in once
//! the SDK grows a `judge_with_llm` method.

use crate::bench::core::instance::QuestionType;
use crate::bench::core::outcome::{JudgeResult, SupportGrade, Verdict};

/// Heuristic judge — **binary**: verbatim containment, or not correct.
///
/// Scoring rules:
///
/// 1. If `ground_truth` is empty, or `qtype` is one of the **unanswerable**
///    types (`Abstention`, `Adversarial`), a "don't know" answer scores
///    `Correct`, anything else scores `Incorrect`.
/// 2. If `system_answer` contains `ground_truth` as a case-insensitive
///    substring → `Correct`.
/// 3. Otherwise → `Incorrect`. Ground-truth token overlap (tokens of
///    length ≥ 3, lowercased, punctuation-stripped) is still *measured*
///    and written into [`JudgeResult::reasoning`] as a per-question
///    diagnostic, but it cannot change the verdict.
///
/// # Why `Adversarial` grades under the abstention rule
///
/// `Abstention` and `Adversarial` make the same demand of the system: the
/// conversation does not answer the question, and declining is the only
/// correct behaviour. They differ in the premise, not the grading — an
/// abstention question asks about something never mentioned, an adversarial
/// one asserts something false and invites the system to go along with it —
/// so both are graded by whether the system refused, never by what it said.
///
/// The gold for an unanswerable question is therefore not a fact, and
/// containment is the wrong question to ask of it.
/// [`crate::bench::datasets::locomo`] grades LoCoMo category 5 against an
/// explicit refusal sentence rather than against the dataset's
/// `adversarial_answer`, which is the plausible falsehood a hallucinating
/// system would produce; that sentence is non-empty gold, and matching it
/// verbatim is not what the category tests. Category 5 is 446 of LoCoMo's
/// 1,986 questions — 22.5% of the benchmark, and 47 of the 199 in `conv-26`
/// — so grading it by containment puts a ceiling of 0.775 on a heuristic
/// LoCoMo accuracy before a single answer is read, and the hardest
/// behaviour in the benchmark is the part it cannot award.
///
/// The decline test is the six phrases below plus an empty answer, so a
/// refusal worded outside that set reads as a wrong answer. That is the
/// same conservative floor rule 3 is (a `Correct` here is reliable, an
/// `Incorrect` may be a refusal this judge cannot recognise), and it is why
/// an unanswerable question's real grade comes from the LLM judge, which
/// gives both types one rule in
/// [`crate::bench::score::judge_prompt::verdict_type_guidance`].
///
/// # Why there is no partial credit
///
/// Rule 3 used to read "if at least half the ground-truth tokens appear in
/// the answer → `Verdict::Partial`", which [`Verdict::score`] banks as 0.5.
/// That bucket was not a middle ground; it was the judge declining to
/// decide, and the half point was a number with no referent. Measured on
/// LoCoMo conv-26 (199 questions), graded twice over the *same* system
/// answers — once by this judge, once by the binary LLM judge:
///
/// - The overlap rule put 75 of 199 answers in the middle bucket (an
///   earlier heuristic-judged run of the same conversation put 126 there,
///   which is where the published headline of 0.4925 = 35 correct + 63
///   points of half credit came from).
/// - The LLM judge accepted 76% of that bucket, against a 67% accept rate
///   over the whole corpus. Landing in it moves the odds that an answer is
///   right by about nine points. It is not "half right"; it is "barely
///   informative", and 0.5 asserts the former.
/// - The overlap magnitude does not separate right from wrong *anywhere*
///   on its range. At overlap 1.00 — every gold token present — 5 of 27
///   answers were still wrong (gold `7 May 2023`, answer `8 May, 2023`:
///   the day digit is below the 3-char token floor, so the only tokens
///   compared are `may` and `2023`). At the 0.50 boundary, 4 of 10 were
///   right. One verdict covered `2 July, 2023` for gold `2 July 2023`
///   (right, lost to a comma) and `8 May, 2023` for gold `7 May 2023`
///   (wrong) — the same score for the same evidence and opposite truth.
/// - Overall this judge agreed with the LLM judge on 79 of 199 answers,
///   with 45 outright Correct↔Incorrect flips. No weighting of the middle
///   bucket repairs a 40% agreement rate.
///
/// Three options were on the table. **0.5 as before** is excluded by the
/// above. **Dropping `Partial` out of the accuracy denominator** (reporting
/// it as an undecided count) is the worst of the three: on the published
/// heuristic run it scores 35/73 = 0.4795, within arm's reach of the LLM
/// judge's 0.6734 and so eminently quotable, while silently excluding 63%
/// of the benchmark — and the 37% it keeps is the subset this judge
/// self-selected, not a sample. On the head-to-head run that subset's
/// LLM-judged accuracy was 62% while the exclusion would have printed
/// 36/124 = 0.2903, so the flattering agreement on the published run is
/// luck, not calibration. **Binary** is what this judge now does:
///
/// - Binary is the regime every published LoCoMo number is scored under
///   (an LLM judge answering yes/no), so the figure becomes a different
///   judge on the same scale rather than a different scale:
///   comparable-but-harsh instead of incomparable.
/// - It is a near-floor on the LLM-judged accuracy, which is a real
///   property a reader can use: this judge's `Correct` bucket was 34/36
///   precise against the LLM judge, so its accuracy understates (conv-26:
///   0.1759 binary against 0.6734 LLM-judged) and overstates only through
///   the ~1% of answers that echo the gold verbatim and are still wrong.
/// - It puts both judges on one scale. `LlmJudge` falls back to this
///   function on a failed or unparseable call, so with a middle bucket a
///   single bad LLM call used to inject half credit into an otherwise
///   binary headline; now a fallback can only ever score a question the
///   harsh way, and the report's existing fallback warning is enough to
///   read it.
///
/// This does **not** make a heuristic accuracy publishable. Comparable
/// regime, floor-quality number: [`crate::bench::datasets::locomo`] marks
/// LoCoMo `requires_synthesis()` precisely because "reliable scoring needs
/// an LLM judge; the heuristic judge is a directional signal only", and
/// that is still true of the floor. Treat it the way the reports treat
/// substring recall@k — a diagnostic beside the real number.
///
/// **This changed every past heuristic-judged number, downward.** Any
/// accuracy produced by a heuristic run before this change included half
/// credit and is not reproducible from this code: conv-26's 0.4925 re-reads
/// as 0.1759. LLM-judged runs are unaffected except for questions that fell
/// back to this function. Nothing was re-scored in place — old artifacts in
/// `reports/` still carry `partial` counts and the mean score that went with
/// them.
///
/// `Verdict::Partial` itself stays legal: hand-labelled gold sets use it
/// (see [`crate::bench::score::meta_judge`]), and
/// [`crate::bench::probe::staged`] still renders it. This judge simply never
/// produces it. Restoring half credit here needs a meta-judge measurement
/// showing the bucket separates right from wrong — not an intuition that
/// "some overlap must be worth something".
#[must_use]
pub fn judge_answer_heuristic(
    question_id: &str,
    qtype: QuestionType,
    ground_truth: &str,
    system_answer: &str,
) -> JudgeResult {
    let gt = ground_truth.trim();
    let ans = system_answer.trim();

    // Abstention rule — governs both unanswerable types. `Adversarial` gold
    // is a refusal sentence, not a fact, so it is graded on the decline and
    // never on containment.
    if matches!(qtype, QuestionType::Abstention | QuestionType::Adversarial) || gt.is_empty() {
        let ans_lower = ans.to_ascii_lowercase();
        let says_dont_know = ans.is_empty()
            || ans_lower.contains("don't know")
            || ans_lower.contains("do not know")
            || ans_lower.contains("not sure")
            || ans_lower.contains("unknown")
            || ans_lower.contains("not mentioned")
            || ans_lower.contains("no information");
        return if says_dont_know {
            result(
                question_id,
                Verdict::Correct,
                "abstention: system correctly declined to answer".to_owned(),
            )
        } else {
            result(
                question_id,
                Verdict::Incorrect,
                "abstention: system produced an answer when none was expected".to_owned(),
            )
        };
    }

    let gt_lower = gt.to_ascii_lowercase();
    let ans_lower = ans.to_ascii_lowercase();

    if ans_lower.contains(&gt_lower) {
        return result(
            question_id,
            Verdict::Correct,
            "heuristic: answer contains ground truth verbatim (case-insensitive)".to_owned(),
        );
    }

    // Not correct. The gold-token overlap below is a DIAGNOSTIC — it is
    // reported per question and never consulted for the verdict. See "Why
    // there is no partial credit" above: it does not separate right answers
    // from wrong ones at any threshold, so it is not allowed to score.
    let gt_tokens = significant_tokens(&gt_lower);
    if gt_tokens.is_empty() {
        return result(
            question_id,
            Verdict::Incorrect,
            "heuristic: ground truth absent verbatim; no significant tokens to measure overlap"
                .to_owned(),
        );
    }

    let matched = gt_tokens
        .iter()
        .filter(|t| ans_lower.contains(t.as_str()))
        .count();
    #[allow(clippy::cast_precision_loss)]
    let overlap = matched as f64 / gt_tokens.len() as f64;

    result(
        question_id,
        Verdict::Incorrect,
        format!(
            "heuristic: ground truth absent verbatim; gold-token overlap {matched}/{} = {overlap:.2} \
             (diagnostic only — this judge is binary)",
            gt_tokens.len(),
        ),
    )
}

/// One verdict, with `score` kept in step with `verdict` by construction.
///
/// Also the single place a heuristic verdict is built, which is why
/// [`JudgeResult::grading_tokens`] is set once here: **this judge makes no
/// model call, so its grading cost is a KNOWN zero, not an unmeasured one.**
/// `None` on that field is reserved for "a call was made and its usage could
/// not be read", so this site is `Some(0)` and run totals stay exact across a
/// mixed run where some questions fell back here. What it must not be is a
/// value that makes a free run look unmetered, or an unmetered one look free.
///
/// The one caller that overrides it is `super::llm_judge::LlmJudge::judge` on
/// its fallback path: the grade is this judge's, but a model call was made and
/// billed, so the question's cost is that call's and not this zero.
fn result(question_id: &str, verdict: Verdict, reasoning: String) -> JudgeResult {
    JudgeResult {
        question_id: question_id.to_owned(),
        verdict,
        score: verdict.score(),
        reasoning,
        grading_tokens: Some(0),
    }
}

fn significant_tokens(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| t.len() >= 3)
        .map(str::to_owned)
        .collect()
}

/// The answer-grading strategy — the LLM-as-judge when a `live-llm` build
/// has a provider key, else the always-available [`judge_answer_heuristic`].
///
/// A **closed set** of two strategies with an `async` grade step: the
/// idiomatic Rust shape for that is an enum (static dispatch, native
/// `async fn`) rather than a `dyn` trait object, which `async fn` can't
/// back without an extra dependency. The `#[cfg(feature = "live-llm")]`
/// juggling is confined to the variant and [`Judge::from_env`], so callers
/// (the dataset [`crate::bench::runner`] and the [`crate::bench::probe`]
/// staged probe) grade uniformly and never see the feature flag.
///
/// Scoped `pub(in crate::bench)` — it is the eval subsystem's shared grader,
/// not a crate-wide API.
pub(in crate::bench) enum Judge {
    /// Deterministic substring + token-overlap grader. Always available.
    Heuristic,
    /// LLM-as-judge. Only present in a `live-llm` build with a provider key.
    #[cfg(feature = "live-llm")]
    Llm(super::llm_judge::LlmJudge),
}

impl Judge {
    /// The LLM judge when configured, else the heuristic.
    pub(in crate::bench) fn from_env() -> Self {
        #[cfg(feature = "live-llm")]
        if let Some(llm) = super::llm_judge::LlmJudge::from_env() {
            return Self::Llm(llm);
        }
        Self::Heuristic
    }

    /// `llm:<provider>:<model>@<version>` when the LLM judge is active, else
    /// `"heuristic"` — the judge that actually ran.
    pub(in crate::bench) fn describe(&self) -> String {
        match self {
            Self::Heuristic => "heuristic".to_string(),
            #[cfg(feature = "live-llm")]
            Self::Llm(j) => j.describe(),
        }
    }

    /// Grade one answer against the gold.
    pub(in crate::bench) async fn grade(
        &self,
        question_id: &str,
        qtype: QuestionType,
        question: &str,
        ground_truth: &str,
        system_answer: &str,
    ) -> JudgeResult {
        match self {
            Self::Heuristic => {
                let _ = question; // the heuristic scores against gold alone
                judge_answer_heuristic(question_id, qtype, ground_truth, system_answer)
            }
            #[cfg(feature = "live-llm")]
            Self::Llm(j) => {
                j.judge(question_id, qtype, question, ground_truth, system_answer)
                    .await
            }
        }
    }

    /// Answer-supporting context recall: does the retrieved context fully
    /// support the gold answer? `None` for the heuristic — that verdict needs
    /// the LLM, so a heuristic run leaves it unjudged rather than guessing.
    ///
    /// # Why the whole grade comes back, not just the verdict
    ///
    /// This used to return `(Option<bool>, String)` and drop everything else
    /// `LlmJudge::judge_support` knew — including what the call spent. The
    /// support judge is roughly half of grading spend, so flattening it here
    /// made that half reportable only as part of a run-level total, and made
    /// "what did raising the judge's `max_tokens` cost, and on which
    /// questions" unanswerable. [`SupportGrade`] carries the verdict, its
    /// rationale and its cost together, so no caller has to choose.
    pub(in crate::bench) async fn grade_support(
        &self,
        question: &str,
        ground_truth: &str,
        retrieved: &[String],
    ) -> SupportGrade {
        match self {
            Self::Heuristic => {
                let _ = (question, ground_truth, retrieved);
                SupportGrade::not_graded()
            }
            #[cfg(feature = "live-llm")]
            Self::Llm(j) => j.judge_support(question, ground_truth, retrieved).await,
        }
    }

    /// How many `grade` calls the LLM judge fell back to the heuristic for.
    /// Always 0 for the heuristic (it is the fallback).
    pub(in crate::bench) fn heuristic_fallback_count(&self) -> usize {
        match self {
            Self::Heuristic => 0,
            #[cfg(feature = "live-llm")]
            Self::Llm(j) => j.heuristic_fallback_count(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dmr_qtype() -> QuestionType {
        QuestionType::SingleHop
    }

    #[test]
    fn substring_match_is_correct() {
        let r = judge_answer_heuristic(
            "q1",
            dmr_qtype(),
            "Paris",
            "The user lives in Paris, France.",
        );
        assert_eq!(r.verdict, Verdict::Correct);
        assert!((r.score - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn case_and_punctuation_around_the_gold_still_match() {
        let r = judge_answer_heuristic("q1b", dmr_qtype(), "PARIS", "...paris!");
        assert_eq!(r.verdict, Verdict::Correct);
    }

    #[test]
    fn empty_answer_is_incorrect_when_truth_present() {
        let r = judge_answer_heuristic("q3", dmr_qtype(), "Paris", "");
        assert_eq!(r.verdict, Verdict::Incorrect);
    }

    // -----------------------------------------------------------------
    // The overlap rule is a diagnostic, not a score. These pin both
    // halves of that: the verdict never leaves the binary pair, and the
    // measurement is still reported.
    // -----------------------------------------------------------------

    /// The case that used to score 0.5: most of the gold present, gold
    /// string absent.
    #[test]
    fn partial_overlap_is_incorrect_not_half_credit() {
        let r = judge_answer_heuristic(
            "q2",
            dmr_qtype(),
            "blue Toyota Corolla",
            "The car is Toyota and blue.",
        );
        assert_eq!(r.verdict, Verdict::Incorrect, "{}", r.reasoning);
        assert!(r.score.abs() < f64::EPSILON, "no half credit: {}", r.score);
        assert!(r.reasoning.contains("2/3 = 0.67"), "{}", r.reasoning);
    }

    /// Every gold token present and the answer still wrong — LoCoMo
    /// conv-26-0000, the case that showed overlap cannot score. The day
    /// digit is below the 3-char token floor, so `may`/`2023` match in
    /// full and the overlap reads 1.00 for a wrong date.
    #[test]
    fn full_overlap_on_a_wrong_date_is_incorrect() {
        let r = judge_answer_heuristic("q-date", dmr_qtype(), "7 May 2023", "8 May, 2023");
        assert_eq!(r.verdict, Verdict::Incorrect, "{}", r.reasoning);
        assert!(r.reasoning.contains("2/2 = 1.00"), "{}", r.reasoning);
    }

    /// The same overlap on an answer that is actually right. Identical
    /// evidence, opposite truth, one verdict: this is why the bucket
    /// cannot carry a score. Harsh by design — the heuristic accuracy is
    /// a floor.
    #[test]
    fn full_overlap_on_a_right_answer_is_also_incorrect() {
        let r = judge_answer_heuristic("q-comma", dmr_qtype(), "2 July 2023", "2 July, 2023");
        assert_eq!(r.verdict, Verdict::Incorrect, "{}", r.reasoning);
        assert!(r.reasoning.contains("2/2 = 1.00"), "{}", r.reasoning);
    }

    /// Exactly at the old 0.5 threshold, and one token below it: the
    /// boundary no longer has a verdict on either side of it.
    #[test]
    fn the_old_half_overlap_boundary_no_longer_changes_the_verdict() {
        let at = judge_answer_heuristic("q-at", dmr_qtype(), "bowls, cup", "pots and bowls");
        assert!(at.reasoning.contains("1/2 = 0.50"), "{}", at.reasoning);
        let below = judge_answer_heuristic(
            "q-below",
            dmr_qtype(),
            "alpha beta gamma",
            "only alpha here",
        );
        assert!(
            below.reasoning.contains("1/3 = 0.33"),
            "{}",
            below.reasoning
        );
        assert_eq!(at.verdict, Verdict::Incorrect);
        assert_eq!(below.verdict, Verdict::Incorrect);
        assert!((at.score - below.score).abs() < f64::EPSILON);
    }

    /// Zero overlap still reports the measurement rather than dropping it.
    #[test]
    fn zero_overlap_reports_the_measurement() {
        let r = judge_answer_heuristic("q-zero", dmr_qtype(), "Corolla", "a bicycle");
        assert_eq!(r.verdict, Verdict::Incorrect);
        assert!(r.reasoning.contains("0/1 = 0.00"), "{}", r.reasoning);
    }

    /// Gold with nothing long enough to tokenise: no overlap figure to
    /// report, and the verdict is still a verdict.
    #[test]
    fn gold_without_significant_tokens_is_incorrect_with_no_overlap_figure() {
        let r = judge_answer_heuristic("q-tiny", dmr_qtype(), "7 PM", "9 am");
        assert_eq!(r.verdict, Verdict::Incorrect);
        assert!(
            r.reasoning.contains("no significant tokens"),
            "{}",
            r.reasoning
        );
    }

    /// Token matching is substring matching, so `web` hits `website`.
    /// Recorded as a known looseness of the diagnostic — harmless now
    /// that it cannot move a score.
    #[test]
    fn token_overlap_matches_substrings_not_whole_words() {
        let r = judge_answer_heuristic("q-sub", dmr_qtype(), "web cat", "website category");
        assert_eq!(r.verdict, Verdict::Incorrect);
        assert!(r.reasoning.contains("2/2 = 1.00"), "{}", r.reasoning);
    }

    /// The property the rest of the pipeline relies on: this judge emits
    /// two verdicts, so `accuracy` over a heuristic run is a binary rate
    /// and the text reporter's "no partial credits" regime holds.
    #[test]
    fn the_heuristic_judge_never_emits_partial() {
        let cases: &[(QuestionType, &str, &str)] = &[
            (dmr_qtype(), "Paris", "Paris, France"),
            (
                dmr_qtype(),
                "blue Toyota Corolla",
                "The car is Toyota and blue.",
            ),
            (dmr_qtype(), "7 May 2023", "8 May, 2023"),
            (dmr_qtype(), "bowls, cup", "pots and bowls"),
            (dmr_qtype(), "alpha beta gamma", "only alpha here"),
            (dmr_qtype(), "Corolla", ""),
            (dmr_qtype(), "7 PM", "9 am"),
            (QuestionType::Abstention, "", "I don't know."),
            (QuestionType::Abstention, "", "Green."),
            (QuestionType::Adversarial, ADVERSARIAL_GOLD, "I don't know."),
            (QuestionType::Adversarial, ADVERSARIAL_GOLD, "Green."),
            (QuestionType::MultiHop, "a b c", "the quick brown fox"),
        ];
        for (qtype, gt, ans) in cases {
            let r = judge_answer_heuristic("q", *qtype, gt, ans);
            assert_ne!(
                r.verdict,
                Verdict::Partial,
                "gold {gt:?} / answer {ans:?} produced half credit"
            );
            assert!(
                r.score.abs() < f64::EPSILON || (r.score - 1.0).abs() < f64::EPSILON,
                "gold {gt:?} / answer {ans:?} scored {}",
                r.score
            );
        }
    }

    /// The decision recorded on [`result`]: a judge that makes no model call
    /// cost a known zero. A mixed run where some questions fell back here must
    /// still total exactly, which `None` would prevent.
    #[test]
    fn heuristic_grading_cost_is_a_known_zero() {
        for (qtype, gt, ans) in [
            (dmr_qtype(), "Paris", "Paris, France"),
            (dmr_qtype(), "Corolla", "a bicycle"),
            (dmr_qtype(), "7 PM", "9 am"),
            (QuestionType::Abstention, "", "I don't know."),
            (QuestionType::Abstention, "", "Green."),
        ] {
            let r = judge_answer_heuristic("q", qtype, gt, ans);
            assert_eq!(
                r.grading_tokens,
                Some(0),
                "gold {gt:?} / answer {ans:?} reported its free grade as unmeasured"
            );
        }
    }

    /// A heuristic run grades no support at all, so the verdict is absent and
    /// the cost is a real nothing rather than an unknown.
    #[tokio::test]
    async fn heuristic_support_grade_is_unjudged_and_free() {
        let grade = Judge::Heuristic
            .grade_support("Where?", "Berlin", &["lives in Berlin".to_owned()])
            .await;
        assert_eq!(grade.supported, None);
        assert!(grade.reasoning.is_empty());
        assert_eq!(grade.grading_tokens, Some(0));
    }

    /// Mirrors `datasets::locomo`'s `ADVERSARIAL_REFUSAL` — the gold the
    /// LoCoMo loader substitutes for every category-5 question.
    const ADVERSARIAL_GOLD: &str =
        "No information available: the conversation does not support this question.";

    /// The two unanswerable types are graded on the decline, not on the gold
    /// string. An adversarial question's gold is a refusal sentence, so a
    /// system that declines is correct however it words it, and a system that
    /// answers is wrong however plausible the answer. Containment would
    /// require the system to echo the sentence, which no system does —
    /// and category 5 is 446 of LoCoMo's 1,986 questions.
    #[test]
    fn adversarial_questions_are_graded_on_the_decline() {
        let declines: &[&str] = &[
            "I don't know.",
            "I do not know — the conversation never says.",
            "Not sure.",
            "Unknown.",
            "That is not mentioned anywhere in the conversation.",
            "No information available about that.",
            ADVERSARIAL_GOLD,
            "",
        ];
        for ans in declines {
            let r =
                judge_answer_heuristic("q-adv", QuestionType::Adversarial, ADVERSARIAL_GOLD, ans);
            assert_eq!(
                r.verdict,
                Verdict::Correct,
                "the refusal {ans:?} was graded wrong: adversarial gold is a refusal sentence, \
                 so this question is being matched verbatim instead of graded by the abstention \
                 rule ({})",
                r.reasoning
            );
        }

        let confident: &[&str] = &[
            "Caroline realized that self-care is important.",
            "Melanie is researching adoption agencies this summer.",
        ];
        for ans in confident {
            let r =
                judge_answer_heuristic("q-adv", QuestionType::Adversarial, ADVERSARIAL_GOLD, ans);
            assert_eq!(
                r.verdict,
                Verdict::Incorrect,
                "the false premise {ans:?} was accepted on an unanswerable question ({})",
                r.reasoning
            );
        }
    }

    #[test]
    fn abstention_with_dont_know_is_correct() {
        let r = judge_answer_heuristic("q4", QuestionType::Abstention, "", "I don't know.");
        assert_eq!(r.verdict, Verdict::Correct);
    }

    #[test]
    fn abstention_with_made_up_answer_is_incorrect() {
        let r = judge_answer_heuristic(
            "q5",
            QuestionType::Abstention,
            "",
            "The user's favorite color is green.",
        );
        assert_eq!(r.verdict, Verdict::Incorrect);
    }
}
