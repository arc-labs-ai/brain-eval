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
///
/// WHY THIS RESTATES THE LOADER. [`crate::bench::datasets::locomo`] maps the
/// same five ids in its own `map_category`, and for as long as both existed the
/// two disagreed: this table read 1 as single-hop and 4 as open-domain, while
/// the loader read 1 as multi-hop and 4 as single-hop. The loader is right —
/// in `locomo10.json` category 1 cites a mean of 3.13 evidence turns with 97.9%
/// of its questions citing more than one, and category 4 a mean of 1.07 with
/// 94.5% citing exactly one. So one report printed the 282 multi-hop questions
/// under `single-hop` in its per-category table while its per-dimension table,
/// fed by the loader, had them right.
///
/// The duplicate cannot simply be deleted from here. `map_category` is private
/// to its module, and it returns a
/// [`QuestionType`](crate::bench::core::instance::QuestionType), which is lossy
/// in the direction this function needs: LoCoMo's open-domain class and an
/// unrecognized id both land on `Other`, so a question type does not identify
/// the published label. `locomo_category_labels_agree_with_the_loader` instead
/// drives the public loader and fails if either table moves.
#[must_use]
pub fn category_meaning(category: &str) -> &'static str {
    match category {
        "1" => "multi-hop",
        "2" => "temporal",
        "3" => "open-domain",
        "4" => "single-hop",
        "5" => "adversarial / unanswerable",
        _ => "unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::{aggregate_categories, category_meaning};
    use crate::bench::core::benchmark::Benchmark;
    use crate::bench::core::instance::QuestionType;
    use crate::bench::core::outcome::{AnswerKind, QuestionResult, Verdict};
    use crate::bench::datasets::locomo::LocomoBenchmark;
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
            synth_tokens: None,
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

    /// The per-category table's labels and the loader's question-type mapping
    /// are two statements about the same five LoCoMo ids, and they disagreed:
    /// this module called 1 single-hop and 4 open-domain, the loader called 1
    /// multi-hop and 4 single-hop. One report then printed two breakdowns of
    /// the same 1,986 questions under different headings.
    ///
    /// Driving the public loader is the only way to compare the two —
    /// `map_category` is private to its module — and it is enough: the loader
    /// stamps each instance with both the raw id and the question type it
    /// chose, so one fixture carrying one question per category pins both
    /// sides. This test fails if either table is edited alone.
    #[test]
    fn locomo_category_labels_agree_with_the_loader() {
        let root = std::env::temp_dir().join(format!(
            "brain-eval-category-meaning-{}",
            std::process::id()
        ));
        let dir = root.join("locomo");
        std::fs::create_dir_all(&dir).expect("create fixture dir");
        std::fs::write(
            dir.join("locomo10.json"),
            r#"[
                {
                    "sample_id": "sample-0",
                    "conversation": {
                        "speaker_a": "Alice",
                        "speaker_b": "Bob",
                        "session_1": [
                            {"speaker": "Alice", "text": "Hi Bob.", "date_time": "2024-01-01"}
                        ]
                    },
                    "qa": [
                        {"question": "q1", "answer": "a1", "category": 1},
                        {"question": "q2", "answer": "a2", "category": 2},
                        {"question": "q3", "answer": "a3", "category": 3},
                        {"question": "q4", "answer": "a4", "category": 4},
                        {"question": "q5", "answer": "a5", "category": 5}
                    ]
                }
            ]"#,
        )
        .expect("write fixture");

        let instances = LocomoBenchmark.load(&root).expect("fixture loads");
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(
            instances.len(),
            5,
            "the fixture must exercise every category, or the check is partial"
        );

        for instance in &instances {
            let id = instance
                .dataset_category
                .as_deref()
                .expect("the fixture tags every question");
            let published = category_meaning(id);
            let tag = instance.question_type.tag();
            if id == "3" {
                // The one id where the two surfaces legitimately differ.
                // LoCoMo names this class "open-domain"; this crate has no
                // such dimension, so the loader files it under the `Other`
                // catch-all. Asserting the pair keeps that a decision rather
                // than drift.
                assert_eq!((published, tag), ("open-domain", "other"));
                continue;
            }
            // Everywhere else the published label IS the dimension tag spelled
            // for a reader: hyphens for underscores, and the qualifier after
            // " / " dropped.
            let normalized = published
                .split(" / ")
                .next()
                .expect("split yields at least one piece")
                .replace('-', "_");
            assert_eq!(
                normalized, tag,
                "category {id}: the per-category table prints {published:?} \
                 while the loader files it as {tag:?}",
            );
        }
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
