//! Answer-shape breakdown — accuracy and committed precision split by what
//! the router returned: one memory, a set, or an honest abstention.

use serde::{Deserialize, Serialize};

use crate::bench::core::outcome::{AnswerKind, QuestionResult};

/// Accuracy + precision split by the router's answer shape.
///
/// The headline `EvalMetrics::accuracy` answers "how often is the system
/// right". This breakdown answers the two questions that matter for a
/// memory database: *when it commits to an answer, is it ever wrong*
/// (precision — the hard invariant) and *what shape did the router
/// choose* (one memory / a set / honest abstention).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AnswerShapeMetrics {
    /// `single` answers returned (the router surfaced exactly one memory).
    pub single: usize,
    /// Mean score among `single` answers.
    pub single_accuracy: Option<f64>,
    /// `many` answers returned (the router surfaced a set of memories).
    pub many: usize,
    /// Mean score among `many` answers.
    pub many_accuracy: Option<f64>,
    /// Honest abstentions returned (`none` — the router surfaced nothing).
    pub abstained: usize,
    /// Mean score among abstentions (correct when the truth was
    /// genuinely unanswerable, wrong when the system gave up on an
    /// answerable question).
    pub abstained_accuracy: Option<f64>,
    /// Questions whose RECALL errored (infrastructure, not model).
    pub errored: usize,
    /// Committed answers: `single` or `many` where the system actually
    /// asserted something (did not decline).
    pub committed: usize,
    /// Of graded committed answers, the fraction that were NOT scored
    /// `Incorrect`. `None` means no graded commitment supplied a denominator.
    pub committed_precision: Option<f64>,
}

/// A system answer that declines rather than asserts. Mirrors the
/// abstention phrases the judge recognises.
fn is_decline(answer: &str) -> bool {
    let trimmed = answer.trim();
    if trimmed.is_empty() {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    lower.contains("don't know")
        || lower.contains("do not know")
        || lower.contains("not sure")
        || lower.contains("unknown")
        || lower.contains("not mentioned")
        || lower.contains("no information")
}

/// Split accuracy + precision by the router's answer shape.
pub(super) fn compute_answer_shape(results: &[QuestionResult]) -> AnswerShapeMetrics {
    let mut m = AnswerShapeMetrics::default();
    let (mut single_sum, mut many_sum, mut abstained_sum) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut single_graded, mut many_graded, mut abstained_graded) = (0usize, 0usize, 0usize);
    let mut committed_not_wrong = 0usize;
    let mut committed_graded = 0usize;

    // SHAPE COUNTS COUNT EVERY QUESTION; ACCURACIES COUNT ONLY GRADED ONES.
    //
    // Same rule `compute_full_metrics` follows, for the same reason. The shape
    // of an answer — one memory, a set, an honest abstention — is decided by
    // the router and is just as real in a retrieval-only run, so `single`,
    // `many`, `abstained`, `errored` and `committed` keep counting everything.
    //
    // The accuracies cannot. A retrieval-only run judges nothing, so every
    // verdict is `NotJudged` and every score 0.0. Left in the denominator they
    // dragged `single_accuracy`/`many_accuracy` to 0.0, while
    // `committed_precision` went the other way: `NotJudged` is not
    // `Incorrect`, so every ungraded answer counted as "committed and not
    // wrong" and precision reported a flawless 1.0. The same run read as
    // simultaneously perfect and catastrophic — both misreadings the
    // `NotJudged` variant exists to prevent.
    for r in results {
        let graded = r.verdict.is_graded();
        let committed_assertion = !is_decline(&r.system_answer);
        match r.answer_kind {
            AnswerKind::Single => {
                m.single += 1;
                if graded {
                    single_graded += 1;
                    single_sum += r.score;
                }
                if committed_assertion {
                    m.committed += 1;
                    if graded {
                        committed_graded += 1;
                        if !matches!(r.verdict, crate::bench::core::outcome::Verdict::Incorrect) {
                            committed_not_wrong += 1;
                        }
                    }
                }
            }
            AnswerKind::Many => {
                m.many += 1;
                if graded {
                    many_graded += 1;
                    many_sum += r.score;
                }
                if committed_assertion {
                    m.committed += 1;
                    if graded {
                        committed_graded += 1;
                        if !matches!(r.verdict, crate::bench::core::outcome::Verdict::Incorrect) {
                            committed_not_wrong += 1;
                        }
                    }
                }
            }
            AnswerKind::None => {
                m.abstained += 1;
                if graded {
                    abstained_graded += 1;
                    abstained_sum += r.score;
                }
            }
            AnswerKind::Error => m.errored += 1,
        }
    }

    #[allow(clippy::cast_precision_loss)]
    let mean = |sum: f64, n: usize| if n == 0 { None } else { Some(sum / n as f64) };
    m.single_accuracy = mean(single_sum, single_graded);
    m.many_accuracy = mean(many_sum, many_graded);
    m.abstained_accuracy = mean(abstained_sum, abstained_graded);
    #[allow(clippy::cast_precision_loss)]
    {
        // One rule: precision is measured over GRADED commitments, and when
        // there are none there is nothing to report.
        //
        // The old code answered 1.0 when nothing was committed — "it asserted
        // no falsehood because it asserted nothing". That reads as a perfect
        // score for a run that demonstrated nothing, which is the same
        // flattery as reporting 1.0 for answers no judge ever read. Both are
        // "no denominator", and `compute_full_metrics` already answers that
        // with 0.0; a run with nothing to measure says so in the retrieval
        // metrics, not in a precision of 1.0.
        m.committed_precision = if committed_graded == 0 {
            None
        } else {
            Some(committed_not_wrong as f64 / committed_graded as f64)
        };
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::core::outcome::Verdict;
    use crate::bench::score::metrics::tests::qr;

    #[test]
    fn answer_shape_splits_by_kind() {
        let results = vec![
            qr(AnswerKind::Single, Verdict::Correct, "Berlin"),
            qr(AnswerKind::Many, Verdict::Correct, "a, b"),
            qr(AnswerKind::Many, Verdict::Partial, "1. ..."),
            qr(AnswerKind::None, Verdict::Correct, "I don't know."),
            qr(AnswerKind::Error, Verdict::Incorrect, ""),
        ];
        let m = compute_answer_shape(&results);
        assert_eq!(m.single, 1);
        assert_eq!(m.many, 2);
        assert_eq!(m.abstained, 1);
        assert_eq!(m.errored, 1);
    }

    #[test]
    fn committed_precision_drops_only_on_a_confident_wrong_answer() {
        // Two correct committed answers + one that's WRONG = a confident
        // falsehood. 2/3 committed answers were not wrong.
        let results = vec![
            qr(AnswerKind::Single, Verdict::Correct, "Berlin"),
            qr(AnswerKind::Many, Verdict::Partial, "a, b"),
            qr(AnswerKind::Many, Verdict::Incorrect, "Paris"),
        ];
        let m = compute_answer_shape(&results);
        assert_eq!(m.committed, 3);
        assert!((m.committed_precision.expect("graded commitments") - 2.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn a_decline_is_not_a_committed_answer() {
        // A read that synthesized "I don't know." asserted nothing, so it
        // never counts against precision.
        let results = vec![
            qr(AnswerKind::Single, Verdict::Correct, "Berlin"),
            qr(AnswerKind::Many, Verdict::Incorrect, "I don't know."),
        ];
        let m = compute_answer_shape(&results);
        assert_eq!(m.committed, 1);
        assert!((m.committed_precision.expect("graded commitments") - 1.0).abs() < f64::EPSILON);
    }

    /// A run that committed to nothing reports no precision, not perfect
    /// precision.
    ///
    /// This asserted 1.0 until the retrieval-only work, on the reasoning that
    /// the system "asserted no falsehood". True, and useless: it asserted
    /// nothing at all, and a headline 1.0 flatters a run that demonstrated
    /// nothing — the same flattery as reporting 1.0 for answers no judge ever
    /// read. Precision is now measured over graded commitments, and with none
    /// there is nothing to report.
    #[test]
    fn no_committed_answers_reports_no_precision() {
        let results = vec![qr(AnswerKind::None, Verdict::Correct, "I don't know.")];
        let m = compute_answer_shape(&results);
        assert_eq!(m.committed, 0, "an abstention commits to nothing");
        assert!(
            m.committed_precision.is_none(),
            "no graded commitments => nothing to report, not a perfect score"
        );
    }

    /// The answer-shape breakdown follows the same rule as the headline
    /// accuracy — and used not to.
    ///
    /// `compute_answer_shape` counted every question in its accuracy
    /// denominators and treated `NotJudged` as "not Incorrect", so a
    /// retrieval-only run reported `single_accuracy` 0.0 **and**
    /// `committed_precision` 1.0 at the same time: the same run reading as
    /// catastrophic and flawless at once, in the one mode the variant exists
    /// to support.
    #[test]
    fn answer_shape_excludes_ungraded_from_accuracy_and_precision() {
        let results = vec![
            qr(AnswerKind::Single, Verdict::NotJudged, "Paris"),
            qr(AnswerKind::Many, Verdict::NotJudged, "Paris, Berlin"),
        ];
        let m = compute_answer_shape(&results);

        // Shape counts still describe what the router did.
        assert_eq!(m.single, 1, "the router still returned one single answer");
        assert_eq!(m.many, 1, "and one many answer");
        assert_eq!(m.committed, 2, "both asserted something");

        // Accuracies have nothing to average over.
        assert!(
            m.single_accuracy.is_none(),
            "no graded single answers => unavailable"
        );
        assert!(m.many_accuracy.is_none(), "likewise for many");
        assert!(
            m.committed_precision.is_none(),
            "committed answers nobody judged must NOT report perfect precision \
             — claiming 1.0 here is the bug"
        );
    }

    /// Precision over a mixed run divides by the GRADED committed answers, so
    /// an unjudged answer alongside a correct one cannot inflate or deflate it.
    #[test]
    fn answer_shape_precision_divides_by_graded_commitments() {
        let results = vec![
            qr(AnswerKind::Single, Verdict::Correct, "Berlin"),
            qr(AnswerKind::Single, Verdict::NotJudged, "Paris"),
        ];
        let m = compute_answer_shape(&results);

        assert_eq!(m.committed, 2, "both committed, graded or not");
        assert!(
            (m.committed_precision.expect("graded commitment") - 1.0).abs() < f64::EPSILON,
            "one graded commitment, not wrong => 1.0, not 0.5"
        );
        assert!(
            (m.single_accuracy.expect("graded single answers") - 1.0).abs() < f64::EPSILON,
            "one graded single answer, correct => 1.0, not 0.5"
        );
    }
}
