use super::{add_grading_tokens, GradingSpend};

/// A question's grading cost is BOTH judge calls. The support judge is
/// roughly half of grading spend, and it used to be dropped on the floor
/// by the time the runner saw it.
#[test]
fn a_questions_cost_includes_the_support_judges_share() {
    assert_eq!(add_grading_tokens(Some(900), Some(600)), Some(1500));
    // A heuristic grade beside a real support call, and the reverse.
    assert_eq!(add_grading_tokens(Some(0), Some(600)), Some(600));
    assert_eq!(add_grading_tokens(Some(900), Some(0)), Some(900));
}

/// Either call being unknowable makes the question's cost unknowable: a
/// sum missing one of its terms is a floor, and publishing a floor as a
/// bill is the under-report this convention exists to prevent.
#[test]
fn an_unknowable_call_absorbs_the_questions_cost() {
    assert_eq!(add_grading_tokens(None, Some(600)), None);
    assert_eq!(add_grading_tokens(Some(900), None), None);
    assert_eq!(add_grading_tokens(None, None), None);
}

/// The reconciliation the report depends on: `judge_token_total` is the
/// arithmetic sum of the per-question figures, across concurrent groups.
#[test]
fn the_run_total_is_the_sum_of_the_per_question_costs() {
    let questions = [
        add_grading_tokens(Some(900), Some(600)),
        add_grading_tokens(Some(100), Some(50)),
        add_grading_tokens(Some(0), Some(0)),
    ];
    let mut group_a = GradingSpend::default();
    group_a.push(questions[0]);
    let mut group_b = GradingSpend::default();
    group_b.push(questions[1]);
    group_b.push(questions[2]);

    let mut run = GradingSpend::default();
    run.merge(group_a);
    run.merge(group_b);

    let expected: u64 = questions.iter().map(|q| q.expect("all metered")).sum();
    assert_eq!(run.total(), Some(expected));
    assert_eq!(expected, 1650);
}

/// One unmeasured question bounds the whole report, and the bound survives
/// the merge from the group that observed it.
#[test]
fn one_unknowable_question_withholds_the_run_total() {
    let mut metered = GradingSpend::default();
    metered.push(Some(900));
    let mut unknown = GradingSpend::default();
    unknown.push(None);

    let mut run = GradingSpend::default();
    run.merge(metered);
    run.merge(unknown);
    assert_eq!(run.total(), None);
}

/// A heuristic or retrieval-only run grades without a model, so its total
/// is a measured zero. `None` here would report a genuinely free run as
/// unmeasured — see [`crate::bench::core::outcome::JudgeResult::grading_tokens`].
#[test]
fn a_run_that_graded_without_a_model_totals_a_measured_zero() {
    let mut run = GradingSpend::default();
    for _ in 0..5 {
        run.push(add_grading_tokens(Some(0), Some(0)));
    }
    assert_eq!(run.total(), Some(0));
}

/// A report whose questions were never graded at all (none collected) is
/// zero rather than unavailable: nothing was spent, and nothing is unknown.
#[test]
fn a_report_with_no_graded_questions_totals_zero() {
    assert_eq!(GradingSpend::default().total(), Some(0));
}
