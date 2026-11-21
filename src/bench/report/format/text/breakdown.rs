//! The grouped accuracy tables: per dimension tag, and per dataset-native
//! category.

use std::collections::HashMap;
use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::Write;

use super::values::{missing_repetitions, spread_basis, stability_verdict};
use crate::bench::report::format::honesty::scored_points;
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

/// How a mean score was earned, for the parenthetical beside it.
///
/// A half-credit score cannot be produced by a correct/total fraction, so
/// printing one there invites the reader to conclude the report is wrong.
/// This spells the arithmetic out instead.
fn score_breakdown(correct: usize, partial: usize, incorrect: usize, graded: usize) -> String {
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

/// The heading over the label column, and the floor on that column's width.
const CATEGORY_HEADING: &str = "category";

/// The floor on the per-dimension label column.
///
/// `QuestionType::tag` reaches 17 characters at `context_execution`, so every
/// tag in the closed set fits this width and the column only ever widens.
const DIMENSION_LABEL_FLOOR: usize = 18;

/// The table's label for one category: the dataset's own id, or `untagged`
/// where the dataset gave none, and what that id means in this report.
fn category_label(category: &crate::bench::report::category::CategoryMetrics) -> String {
    format!(
        "{}  {}",
        category.category.as_deref().unwrap_or("untagged"),
        category.meaning
    )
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
    // The label column is measured from the rows, not declared. A category id
    // reaches this table unaltered and so does whatever the loader filed its
    // questions under: `single-session-user  abstention / single_hop` is 44
    // characters, and BEAM passes an ability label this crate has never seen
    // straight through, so no declared width can hold. A label wider than its
    // column pushes that row's numbers right and the table stops lining up.
    let labels: Vec<String> = categories.iter().map(category_label).collect();
    let width = labels
        .iter()
        .map(|label| label.chars().count())
        .chain(std::iter::once(CATEGORY_HEADING.chars().count()))
        .max()
        .unwrap_or_else(|| CATEGORY_HEADING.chars().count());
    let mut out = String::new();
    let _ = writeln!(out, "Per-category accuracy");
    let _ = writeln!(out, "---------------------");
    // `questions` is 9 characters, so its column is declared at 9: a heading
    // wider than its own column pushes the headings after it right of the
    // figures they sit over.
    let _ = writeln!(
        out,
        "  {CATEGORY_HEADING:<width$} {:>9} {:>10} {:>7}",
        "questions", "accuracy", "graded"
    );
    for (label, category) in labels.iter().zip(categories) {
        if category.graded_count == 0 {
            let _ = writeln!(
                out,
                "  {label:<width$} {:>9} {:>10} {:>7}",
                category.count, "not covered", category.graded_count
            );
        } else {
            let _ = writeln!(
                out,
                "  {label:<width$} {:>9} {:>10.4} {:>7}",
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
    // The label column is measured from the tags it holds, floored at
    // `DIMENSION_LABEL_FLOOR`. A tag wider than its column pushes that row's
    // accuracy right while every other row's stays put, and the accuracy
    // column is the only thing holding this table in line.
    let width = entries
        .iter()
        .map(|(tag, _)| tag.chars().count())
        .chain(std::iter::once(DIMENSION_LABEL_FLOOR))
        .max()
        .unwrap_or(DIMENSION_LABEL_FLOOR);
    for (tag, d) in entries {
        let _ = writeln!(
            out,
            "  {tag:<width$} {}  ({})",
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
                "    stability: repetitions {:?}, spread {:.4}, median {:.4}, {}{}, {}",
                metric.repetitions,
                metric.spread,
                metric.median,
                spread_basis(metric),
                missing_repetitions(metric),
                stability_verdict(stability.scope, metric)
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

    /// One category, with a label of a given width.
    fn labelled(id: &str, meaning: &str) -> CategoryMetrics {
        CategoryMetrics {
            category: Some(id.to_owned()),
            meaning: meaning.to_owned(),
            count: 30,
            graded_count: 30,
            correct_count: 15,
            accuracy: Some(0.5),
        }
    }

    /// The rows of the table, header first: every one is the same width, so
    /// the numeric columns line up down the page.
    fn table_rows(block: &str) -> Vec<usize> {
        let lines: Vec<&str> = block.lines().collect();
        let header = lines
            .iter()
            .position(|line| line.contains("questions"))
            .expect("the table has a header row");
        lines[header..]
            .iter()
            .take_while(|line| !line.starts_with("  untagged:") && !line.starts_with("  protocol:"))
            .map(|line| line.chars().count())
            .collect()
    }

    /// A dataset-native label is printed unaltered, and the widest real one —
    /// LongMemEval's `single-session-user  abstention / single_hop`, 44
    /// characters — is wider than any column this crate could declare. At a
    /// declared 34 that row's numbers were pushed right while every other
    /// row's stayed put, which is the alignment the whole renderer rests on.
    ///
    /// The header row counts: a heading wider than its own column moves the
    /// headings after it off the figures they sit over, which is how the
    /// 9-character `questions` in a 7-wide column was found.
    #[test]
    fn a_wide_category_label_keeps_the_numeric_columns_in_line() {
        let wide = vec![
            labelled("single-session-user", "abstention / single_hop"),
            labelled("1", "multi-hop"),
        ];
        let block = category_block(Some(wide.as_slice()), 0);
        assert!(
            block.contains("single-session-user  abstention / single_hop"),
            "the label is printed in full: {block}"
        );
        let rows = table_rows(&block);
        assert_eq!(rows.len(), 3, "a header and two category rows: {block}");
        assert!(
            rows.iter().all(|row| *row == rows[0]),
            "every row of the table is one width, got {rows:?}: {block}"
        );
    }

    /// Measured, not declared: a table of narrow labels is narrower than a
    /// table holding a wide one. A fixed width would make the two identical.
    #[test]
    fn the_label_column_is_measured_from_the_rows_it_holds() {
        let narrow = category_block(Some(&[labelled("1", "multi-hop")]), 0);
        let wide = category_block(
            Some(&[labelled("single-session-user", "abstention / single_hop")]),
            0,
        );
        let narrow_rows = table_rows(&narrow);
        let wide_rows = table_rows(&wide);
        assert!(
            narrow_rows[0] < wide_rows[0],
            "a narrow table must be narrower: {narrow_rows:?} vs {wide_rows:?}"
        );
        // The heading is the floor, so a table of labels shorter than
        // `category` does not shrink below it.
        let tiny = category_block(Some(&[labelled("1", "x")]), 0);
        assert!(
            table_rows(&tiny)[0] >= "  category".chars().count(),
            "the heading is the floor: {tiny}"
        );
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

    /// `QuestionType::tag` reaches 17 characters at `context_execution`, one
    /// short of the width this table declared. A tag past it pushed its own
    /// row's accuracy right while every other row's stayed put, which is the
    /// alignment this table rests on.
    #[test]
    fn a_wide_dimension_tag_keeps_the_accuracy_column_in_line() {
        let mut dimensions = dimension("context_execution", Some(0.42), 8, 0, 2);
        dimensions.extend(dimension(
            "a_much_longer_dimension_tag",
            Some(0.80),
            8,
            0,
            2,
        ));
        let block = per_dimension_block(&dimensions, None);
        let columns: Vec<usize> = block
            .lines()
            .filter(|line| line.ends_with("(8/10 correct, no partial credit)"))
            .map(|line| line.find("0.").expect("the row carries an accuracy"))
            .collect();
        assert_eq!(columns.len(), 2, "two dimension rows: {block}");
        assert_eq!(
            columns[0], columns[1],
            "both rows' accuracy sits in one column, got {columns:?}: {block}"
        );
        assert!(
            block.contains("a_much_longer_dimension_tag 0.8000"),
            "the label is printed in full: {block}"
        );

        // Every real tag fits the floor, so a table of them prints unchanged.
        let narrow =
            per_dimension_block(&dimension("context_execution", Some(0.42), 8, 0, 2), None);
        assert!(
            narrow.contains("  context_execution  0.4200  (8/10 correct, no partial credit)"),
            "the floor keeps the column where it was declared: {narrow}"
        );
    }
}
