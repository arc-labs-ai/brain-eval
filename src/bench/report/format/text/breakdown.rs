//! The grouped accuracy tables: per dimension tag, and per dataset-native
//! category.

use std::collections::HashMap;
use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::Write;

use super::scoring::score_breakdown;
use super::values::{missing_repetitions, spread_basis};
use crate::bench::report::shape::BenchmarkReport;
use crate::bench::score::metrics::DimensionMetrics;
use crate::bench::score::stats::StabilityReport;

pub(super) fn breakdown_block(f: &mut File, report: &BenchmarkReport) -> std::io::Result<()> {
    let m = &report.metrics;
    write!(
        f,
        "{}",
        per_dimension_block(&m.per_dimension, report.stability.as_ref())
    )?;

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

/// Render the per-dimension section, with each mean score's arithmetic beside
/// it and the spread the stability gate bounded it with. Empty for a run with
/// no dimension tags.
///
/// A dimension's spread sits on its own line beneath its row, as the
/// per-capability table does, so the accuracy figures keep their column and the
/// parenthetical keeps its place beside the figure it accounts for. The line
/// names no metric: `DimensionMetrics` carries accuracy only, and naming it
/// would imply a second figure exists.
pub(crate) fn per_dimension_block(
    dimensions: &HashMap<String, DimensionMetrics>,
    stability: Option<&StabilityReport>,
) -> String {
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
        // Every published figure carries a spread or the reason it has none.
        // This table is where a reader meets these accuracies, so it is where
        // their bounds belong; the headline block prints neither.
        let Some(stability) = stability else {
            continue;
        };
        if let Some(metric) = stability.per_dimension.get(tag.as_str()) {
            let _ = writeln!(
                out,
                "    stability: repetitions {:?}, spread {:.4}, median {:.4}, {}{}",
                metric.repetitions,
                metric.spread,
                metric.median,
                spread_basis(metric),
                missing_repetitions(metric)
            );
        } else if let Some(reason) = stability.unbounded.get(tag.as_str()) {
            let _ = writeln!(out, "    stability: NO SPREAD — {reason}");
        }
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
    use crate::bench::score::stats::{metric_stability, StabilityReport};

    /// The gap: this table is published and carried no spread, while the
    /// headline and per-capability tables both carried one. A dimension that
    /// moved 25 points between repetitions printed as a bare point estimate
    /// beside figures that were bounded, with nothing to tell a reader which
    /// was which.
    #[test]
    fn a_dimension_row_carries_its_spread_or_the_reason_it_has_none() {
        let mut dimensions = dimension("multi_hop", Some(0.4324), 1, 30, 6);
        dimensions.extend(dimension("other", None, 0, 0, 0));
        let mut stability = StabilityReport::default();
        stability.per_dimension.insert(
            "multi_hop".to_owned(),
            metric_stability(&[Some(0.4324), Some(0.6824)], 0.5).expect("two repetitions"),
        );
        stability.unbounded.insert(
            "other".to_owned(),
            "no repetition produced this figure".to_owned(),
        );

        let block = per_dimension_block(&dimensions, Some(&stability));
        assert!(
            block.contains(
                "    stability: repetitions [0.4324, 0.6824], spread 0.2500, \
                 median 0.5574, basis range"
            ),
            "{block}"
        );
        assert!(
            block.contains("    stability: NO SPREAD — no repetition produced this figure"),
            "an ungated dimension must say so beside its own row: {block}"
        );
        // A single run has nothing to say about spread and must not grow a
        // line claiming otherwise.
        assert!(
            !per_dimension_block(&dimensions, None).contains("stability"),
            "an unrepeated run has no spread to print"
        );
    }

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
        let block = per_dimension_block(&dimension("multi_hop", Some(16.0 / 37.0), 1, 30, 6), None);
        assert!(block.contains("0.4324"), "{block}");
        assert!(
            block.contains("16.0/37 points: 1 correct, 30 partial at 0.5, 6 incorrect"),
            "{block}"
        );
        assert!(!block.contains("(1/37)"), "{block}");
    }

    #[test]
    fn per_dimension_parenthetical_stays_a_fraction_without_partials() {
        let block = per_dimension_block(&dimension("single_hop", Some(0.8), 8, 0, 2), None);
        assert!(block.contains("8/10 correct, no partial credit"), "{block}");
    }

    #[test]
    fn per_dimension_block_is_absent_without_dimensions() {
        assert!(per_dimension_block(&HashMap::new(), None).is_empty());
    }

    #[test]
    fn per_dimension_marks_an_ungraded_dimension_as_not_covered() {
        let block = per_dimension_block(&dimension("other", None, 0, 0, 0), None);
        assert!(block.contains("not covered"), "{block}");
        assert!(block.contains("no graded questions"), "{block}");
        assert!(!block.contains("0.0000"), "{block}");
    }
}
