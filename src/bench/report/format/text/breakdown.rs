//! The grouped accuracy tables: per dimension tag, and per dataset-native
//! category.

use std::collections::HashMap;
use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::Write;

use super::scoring::score_breakdown;
use crate::bench::report::shape::BenchmarkReport;
use crate::bench::score::metrics::DimensionMetrics;

pub(super) fn breakdown_block(f: &mut File, report: &BenchmarkReport) -> std::io::Result<()> {
    let m = &report.metrics;
    write!(f, "{}", per_dimension_block(&m.per_dimension))?;

    write!(
        f,
        "{}",
        category_block(report.per_category.as_deref(), report.uncategorized_count)
    )?;
    Ok(())
}

/// Render the dataset-native category section, or nothing for an untagged
/// benchmark.
///
/// `uncategorized_count` is the questions the dataset gave no category. They
/// are a row of the table like any other, but the dataset's own categories do
/// not account for them, so the count is stated beneath the rows for a reader
/// reconciling the table against the headline denominator.
pub(crate) fn category_block(
    categories: Option<&[crate::bench::report::category::CategoryMetrics]>,
    uncategorized_count: usize,
) -> String {
    let Some(categories) = categories else {
        return String::new();
    };
    let mut out = String::new();
    let _ = writeln!(out, "Per-category accuracy");
    let _ = writeln!(out, "---------------------");
    let _ = writeln!(
        out,
        "  {:<34} {:>7} {:>10} {:>7}",
        "category", "questions", "accuracy", "graded"
    );
    for category in categories {
        let label = format!(
            "{}  {}",
            category.category.as_deref().unwrap_or("untagged"),
            category.meaning
        );
        if category.graded_count == 0 {
            let _ = writeln!(
                out,
                "  {:<34} {:>7} {:>10} {:>7}",
                label, category.count, "not covered", category.graded_count
            );
        } else {
            let _ = writeln!(
                out,
                "  {:<34} {:>7} {:>10.4} {:>7}",
                label,
                category.count,
                category.accuracy.expect("graded category has accuracy"),
                category.graded_count
            );
        }
    }
    if uncategorized_count > 0 {
        let _ = writeln!(
            out,
            "  untagged: {uncategorized_count} question(s) carry no dataset category — the `untagged` row above — so the dataset's own categories do not account for the whole run."
        );
    }
    let _ = writeln!(
        out,
        "  protocol: LoCoMo accuracy uses all 5 categories, including adversarial category 5; excluding it can inflate scores by about 25 points."
    );
    out.push('\n');
    out
}

/// Render the per-dimension section, with each mean score's arithmetic
/// beside it. Empty for a run with no dimension tags.
pub(crate) fn per_dimension_block(dimensions: &HashMap<String, DimensionMetrics>) -> String {
    if dimensions.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    let _ = writeln!(out, "Per-dimension");
    let _ = writeln!(
        out,
        "  accuracy is the mean score over graded questions (correct 1.0, partial 0.5, incorrect 0.0);"
    );
    let _ = writeln!(
        out,
        "  the parenthetical is how those points were earned, so it accounts for the figure beside it."
    );
    let mut entries: Vec<(&String, &DimensionMetrics)> = dimensions.iter().collect();
    entries.sort_by(|a, b| a.0.cmp(b.0));
    for (tag, d) in entries {
        let _ = writeln!(
            out,
            "  {:<18} {}  ({})",
            tag,
            d.accuracy
                .map_or("not covered".to_owned(), |value| format!("{value:.4}")),
            score_breakdown(d.correct, d.partial, d.incorrect, d.graded_count)
        );
    }
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::{category_block, per_dimension_block};
    use crate::bench::report::category::CategoryMetrics;
    use crate::bench::report::format::text::tests::dimension;

    #[test]
    fn category_block_marks_zero_questions_as_not_covered() {
        let categories = vec![CategoryMetrics {
            category: Some(String::from("5")),
            meaning: String::from("adversarial / unanswerable"),
            count: 0,
            graded_count: 0,
            correct_count: 0,
            accuracy: None,
        }];
        let block = category_block(Some(categories.as_slice()), 0);
        assert!(block.contains("5  adversarial / unanswerable"));
        assert!(block.contains("not covered"));
        assert!(!block.contains("0.0000"));
    }

    #[test]
    fn category_block_is_absent_for_untagged_benchmarks() {
        assert!(category_block(None, 0).is_empty());
    }

    #[test]
    fn category_accuracy_and_graded_count_are_consistent() {
        let categories = vec![CategoryMetrics {
            category: Some(String::from("1")),
            meaning: String::from("single-hop"),
            count: 2,
            graded_count: 2,
            correct_count: 1,
            accuracy: Some(0.75),
        }];
        let block = category_block(Some(categories.as_slice()), 0);
        assert!(block.contains("0.7500"));
        assert!(block.contains("graded"));
        assert!(!block.contains("1/2 correct/graded"));
    }

    /// A per-category table whose rows do not all come from the dataset's own
    /// categories has to say so: the untagged row is easy to read as a sixth
    /// LoCoMo category, and the protocol note below it names five.
    #[test]
    fn category_block_states_how_many_questions_carry_no_category() {
        let categories = vec![
            CategoryMetrics {
                category: Some(String::from("1")),
                meaning: String::from("multi-hop"),
                count: 2,
                graded_count: 2,
                correct_count: 2,
                accuracy: Some(1.0),
            },
            CategoryMetrics {
                category: None,
                meaning: String::from("not tagged"),
                count: 3,
                graded_count: 3,
                correct_count: 0,
                accuracy: Some(0.0),
            },
        ];
        let block = category_block(Some(categories.as_slice()), 3);
        assert!(
            block.contains("untagged: 3 question(s) carry no dataset category"),
            "{block}"
        );
        assert!(
            block.contains("do not account for the whole run"),
            "{block}"
        );
    }

    /// A fully tagged run must not grow a line about questions it does not
    /// have.
    #[test]
    fn a_fully_tagged_category_block_says_nothing_about_untagged_questions() {
        let categories = vec![CategoryMetrics {
            category: Some(String::from("1")),
            meaning: String::from("multi-hop"),
            count: 2,
            graded_count: 2,
            correct_count: 2,
            accuracy: Some(1.0),
        }];
        let block = category_block(Some(categories.as_slice()), 0);
        assert!(!block.contains("carry no dataset category"), "{block}");
        assert!(block.contains("protocol: LoCoMo accuracy"), "{block}");
    }

    #[test]
    fn category_label_distinguishes_literal_uncategorized_from_untagged() {
        let categories = vec![
            CategoryMetrics {
                category: Some(String::from("uncategorized")),
                meaning: String::from("unknown"),
                count: 1,
                graded_count: 1,
                correct_count: 1,
                accuracy: Some(1.0),
            },
            CategoryMetrics {
                category: None,
                meaning: String::from("not tagged"),
                count: 1,
                graded_count: 1,
                correct_count: 1,
                accuracy: Some(1.0),
            },
        ];
        let block = category_block(Some(categories.as_slice()), 1);
        assert!(block.contains("uncategorized  unknown"));
        assert!(block.contains("untagged  not tagged"));
    }

    /// `multi_hop 0.4324 (1/37)` was the bug: 1 correct out of 37 is
    /// 0.027, and the 30 partials that make up the rest were invisible.
    #[test]
    fn per_dimension_parenthetical_accounts_for_a_half_credit_score() {
        let block = per_dimension_block(&dimension("multi_hop", Some(16.0 / 37.0), 1, 30, 6));
        assert!(block.contains("0.4324"), "{block}");
        assert!(
            block.contains("16.0/37 points: 1 correct, 30 partial at 0.5, 6 incorrect"),
            "{block}"
        );
        assert!(!block.contains("(1/37)"), "{block}");
    }

    #[test]
    fn per_dimension_parenthetical_stays_a_fraction_without_partials() {
        let block = per_dimension_block(&dimension("single_hop", Some(0.8), 8, 0, 2));
        assert!(block.contains("8/10 correct, no partial credit"), "{block}");
    }

    #[test]
    fn per_dimension_block_is_absent_without_dimensions() {
        assert!(per_dimension_block(&HashMap::new()).is_empty());
    }

    #[test]
    fn per_dimension_marks_an_ungraded_dimension_as_not_covered() {
        let block = per_dimension_block(&dimension("other", None, 0, 0, 0));
        assert!(block.contains("not covered"), "{block}");
        assert!(block.contains("no graded questions"), "{block}");
        assert!(!block.contains("0.0000"), "{block}");
    }
}
