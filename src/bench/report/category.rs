//! Report-layer aggregation for dataset-native question categories.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::bench::core::outcome::QuestionResult;

/// Accuracy and coverage for one dataset-native category.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategoryMetrics {
    /// Dataset-provided category identifier.
    pub category: Option<String>,
    /// Benchmark-published meaning of the category, when known.
    pub meaning: String,
    /// Questions represented in this report for the category.
    pub count: usize,
    /// Questions with a judge verdict.
    pub graded_count: usize,
    /// Correct questions among the graded questions.
    pub correct_count: usize,
    /// Mean judge score over graded questions.
    pub accuracy: Option<f64>,
}

/// Aggregate observed dataset-native categories without changing the scoring layer.
#[must_use]
pub fn aggregate_categories(
    results: &[QuestionResult],
    _declared: &BTreeMap<String, usize>,
) -> Option<Vec<CategoryMetrics>> {
    let mut keys = BTreeMap::new();
    for result in results {
        if let Some(category) = &result.dataset_category {
            keys.insert(Some(category.clone()), ());
        }
    }
    if keys.is_empty() {
        return None;
    }
    if results
        .iter()
        .any(|result| result.dataset_category.is_none())
    {
        keys.insert(None, ());
    }

    Some(
        keys.into_keys()
            .map(|category| {
                let scores: Vec<f64> = results
                    .iter()
                    .filter(|result| {
                        result.dataset_category.as_ref() == category.as_ref()
                            && result.verdict.is_graded()
                    })
                    .map(|result| result.score)
                    .collect();
                let count = results
                    .iter()
                    .filter(|result| result.dataset_category.as_ref() == category.as_ref())
                    .count();
                let graded_count = scores.len();
                let correct_count = results
                    .iter()
                    .filter(|result| {
                        result.dataset_category.as_ref() == category.as_ref()
                            && result.verdict == crate::bench::core::outcome::Verdict::Correct
                    })
                    .count();
                let accuracy = if graded_count == 0 {
                    None
                } else {
                    Some(scores.iter().sum::<f64>() / graded_count as f64)
                };
                CategoryMetrics {
                    category: category.clone(),
                    meaning: if category.is_none() {
                        "not tagged".to_owned()
                    } else {
                        category_meaning(category.as_deref().unwrap_or("unknown")).to_owned()
                    },
                    count,
                    graded_count,
                    correct_count,
                    accuracy,
                }
            })
            .collect(),
    )
}

/// Return the benchmark-published meaning for the LoCoMo category number.
#[must_use]
pub fn category_meaning(category: &str) -> &'static str {
    match category {
        "1" => "single-hop",
        "2" => "multi-hop",
        "3" => "temporal",
        "4" => "open-domain",
        "5" => "adversarial / unanswerable",
        _ => "unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::aggregate_categories;
    use crate::bench::core::instance::QuestionType;
    use crate::bench::core::outcome::{AnswerKind, QuestionResult, Verdict};
    use std::collections::BTreeMap;

    fn result(category: Option<&str>, verdict: Verdict, score: f64) -> QuestionResult {
        QuestionResult {
            question_id: "q".to_owned(),
            dataset_category: category.map(str::to_owned),
            question_type: QuestionType::SingleHop,
            question: String::new(),
            ground_truth: String::new(),
            system_answer: String::new(),
            answer_kind: AnswerKind::None,
            verdict,
            score,
            write_latency_ms: 0,
            read_latency_ms: 0,
            tokens_write: 0,
            tokens_read: 0,
            memories_retrieved: 0,
            retrieved_memory_contents: Vec::new(),
            judge_reasoning: String::new(),
            context_supported: None,
            context_support_reasoning: String::new(),
            ingestion_failed: false,
            retrieval_failed: false,
            write_attempted: 0,
            write_stored: 0,
            write_deduplicated: 0,
        }
    }

    #[test]
    fn declared_but_unobserved_categories_do_not_produce_a_section() {
        let declared = BTreeMap::from([(String::from("1"), 2), (String::from("5"), 0)]);
        assert!(aggregate_categories(&[result(None, Verdict::Correct, 1.0)], &declared).is_none());
    }

    #[test]
    fn no_categories_produce_no_section() {
        assert!(
            aggregate_categories(&[result(None, Verdict::Correct, 1.0)], &BTreeMap::new())
                .is_none()
        );
    }

    #[test]
    fn uncategorized_rows_reconcile_only_a_categorized_dataset() {
        let categories = aggregate_categories(
            &[
                result(Some("1"), Verdict::Correct, 1.0),
                result(None, Verdict::Correct, 1.0),
            ],
            &BTreeMap::new(),
        )
        .expect("observed category produces a section");

        assert_eq!(categories.len(), 2);
        assert!(categories
            .iter()
            .any(|category| { category.category.as_deref() == Some("1") && category.count == 1 }));
        assert!(categories
            .iter()
            .any(|category| category.category.is_none() && category.count == 1));

        assert!(aggregate_categories(
            &[
                result(None, Verdict::Correct, 1.0),
                result(None, Verdict::Incorrect, 0.0)
            ],
            &BTreeMap::new(),
        )
        .is_none());
    }

    #[test]
    fn counts_and_accuracy_are_aggregated_per_category() {
        let categories = aggregate_categories(
            &[
                result(Some("1"), Verdict::Correct, 1.0),
                result(Some("1"), Verdict::Partial, 0.5),
                result(Some("2"), Verdict::Incorrect, 0.0),
                result(Some("2"), Verdict::NotJudged, 0.0),
            ],
            &BTreeMap::new(),
        )
        .expect("observed categories produce a section");
        let one = categories
            .iter()
            .find(|category| category.category.as_deref() == Some("1"))
            .expect("category 1");
        let two = categories
            .iter()
            .find(|category| category.category.as_deref() == Some("2"))
            .expect("category 2");
        assert_eq!(one.count, 2);
        assert_eq!(one.graded_count, 2);
        assert_eq!(one.correct_count, 1);
        assert!((one.accuracy.expect("graded") - 0.75).abs() < f64::EPSILON);
        assert_eq!(two.count, 2);
        assert_eq!(two.graded_count, 1);
        assert_eq!(two.accuracy, Some(0.0));
    }

    #[test]
    fn questions_without_graded_verdicts_have_unknown_accuracy() {
        let categories = aggregate_categories(
            &[result(Some("2"), Verdict::NotJudged, 0.0)],
            &BTreeMap::new(),
        )
        .expect("observed category produces a section");
        let category = categories
            .iter()
            .find(|category| category.category.as_deref() == Some("2"))
            .expect("category 2");
        assert_eq!(category.count, 1);
        assert_eq!(category.graded_count, 0);
        assert_eq!(category.accuracy, None);
    }

    #[test]
    fn literal_uncategorized_is_distinct_from_missing_category() {
        let categories = aggregate_categories(
            &[
                result(Some("uncategorized"), Verdict::Correct, 1.0),
                result(None, Verdict::Correct, 1.0),
            ],
            &BTreeMap::new(),
        )
        .expect("observed categories produce a section");
        assert_eq!(categories.len(), 2);
        assert_eq!(
            categories.iter().filter(|c| c.category.is_none()).count(),
            1
        );
        assert_eq!(
            categories
                .iter()
                .filter(|c| c.category.as_deref() == Some("uncategorized"))
                .count(),
            1
        );
    }
}
