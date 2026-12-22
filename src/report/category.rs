//! Report-layer aggregation for dataset-native question categories.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::bench::core::outcome::QuestionResult;

/// Accuracy and coverage for one dataset-native category.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategoryMetrics {
    /// Dataset-provided category identifier.
    pub category: Option<String>,
    /// What the category means in this report: the benchmark-published label
    /// where the dataset publishes one for an otherwise opaque id, else the
    /// evaluation dimension(s) its questions were filed under. Empty for a
    /// declared category this report observed no question for.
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

/// Aggregate dataset-native categories without changing the scoring layer.
///
/// Every category the loader declared in `declared` gets a row, whether or not
/// a result carried it. A declared category with no result is a question the
/// corpus holds and this report does not — the same thing
/// `TaskCompleteness::missing` counts — so it is published as a `count` of
/// zero rather than left out, which would make the table silently disagree
/// with `meta.question_counts.by_dataset_category`.
#[must_use]
pub fn aggregate_categories(
    results: &[QuestionResult],
    declared: &BTreeMap<String, usize>,
) -> Option<Vec<CategoryMetrics>> {
    let mut keys = BTreeMap::new();
    for category in declared.keys() {
        keys.insert(Some(category.clone()), ());
    }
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
                let in_category = |result: &&QuestionResult| {
                    result.dataset_category.as_ref() == category.as_ref()
                };
                let scores: Vec<f64> = results
                    .iter()
                    .filter(|result| in_category(result) && result.verdict.is_graded())
                    .map(|result| result.score)
                    .collect();
                let count = results.iter().filter(in_category).count();
                let graded_count = scores.len();
                let correct_count = results
                    .iter()
                    .filter(|result| {
                        in_category(result)
                            && result.verdict == crate::bench::core::outcome::Verdict::Correct
                    })
                    .count();
                let accuracy = if graded_count == 0 {
                    None
                } else {
                    Some(scores.iter().sum::<f64>() / graded_count as f64)
                };
                // The dimensions the loader filed this category's questions
                // under, deduplicated and ordered so one corpus always
                // renders one string.
                let dimensions: Vec<&str> = results
                    .iter()
                    .filter(in_category)
                    .map(|result| result.question_type.tag())
                    .collect::<std::collections::BTreeSet<_>>()
                    .into_iter()
                    .collect();
                let meaning = match category.as_deref() {
                    Some(id) => category_meaning(id, &dimensions),
                    None => "not tagged".to_owned(),
                };
                CategoryMetrics {
                    category: category.clone(),
                    meaning,
                    count,
                    graded_count,
                    correct_count,
                    accuracy,
                }
            })
            .collect(),
    )
}

/// What a dataset-native category id means in this report.
///
/// Three loaders populate `dataset_category`, and they publish it in two
/// different kinds. LoCoMo publishes bare integers, which say nothing on their
/// own, so the release's own label for each of the five is spelled out below.
/// LongMemEval publishes its `question_type` strings and BEAM its ability
/// labels, and those labels already *are* the names their releases give those
/// classes — there is nothing further to spell out, and no table for either
/// exists here. What a report can add for them is which evaluation dimension
/// the loader filed the category's questions under, which `dimensions` carries
/// straight from those questions. So a label this crate has never seen still
/// gets a meaning, and a release that adds or renames a class needs no edit
/// here.
///
/// WHY THE LOCOMO TABLE RESTATES THE LOADER.
/// [`crate::bench::datasets::locomo`] maps the same five ids in its own
/// `map_category`, and for as long as both existed the two disagreed: this
/// table read 1 as single-hop and 4 as open-domain, while the loader read 1 as
/// multi-hop and 4 as single-hop. The loader is right — in `locomo10.json`
/// category 1 cites a mean of 3.13 evidence turns with 97.9% of its questions
/// citing more than one, and category 4 a mean of 1.07 with 94.5% citing
/// exactly one. So one report printed the 282 multi-hop questions under
/// `single-hop` in its per-category table while its per-dimension table, fed
/// by the loader, had them right.
///
/// The duplicate cannot be replaced by `dimensions` either. `map_category` is
/// private to its module, and it returns a
/// [`QuestionType`](crate::domain::QuestionType), which is lossy
/// in the direction this function needs: LoCoMo's open-domain class and an
/// unrecognized id both land on `Other`, so category 3's published name does
/// not survive the trip. `locomo_category_labels_agree_with_the_loader` drives
/// the public loader and fails if either table moves;
/// `string_labelled_categories_take_their_meaning_from_the_loader` drives the
/// other two and fails if a label of theirs ever collides with a LoCoMo id.
#[must_use]
pub fn category_meaning(category: &str, dimensions: &[&str]) -> String {
    locomo_published_label(category).map_or_else(|| dimensions.join(" / "), str::to_owned)
}

/// The label the LoCoMo release publishes for one of its five category
/// numbers; `None` for any other id, which no LoCoMo corpus carries.
fn locomo_published_label(category: &str) -> Option<&'static str> {
    Some(match category {
        "1" => "multi-hop",
        "2" => "temporal",
        "3" => "open-domain",
        "4" => "single-hop",
        "5" => "adversarial / unanswerable",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::{aggregate_categories, category_meaning, locomo_published_label};
    use crate::bench::core::benchmark::Benchmark;
    use crate::bench::core::outcome::{AnswerKind, QuestionResult, Verdict};
    use crate::bench::datasets::locomo::LocomoBenchmark;
    use crate::domain::QuestionType;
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
            recall_degraded: None,
            evidence_ranks: None,
        }
    }

    /// A category the loader declared and no result carried is a question the
    /// corpus holds and this report does not — what `TaskCompleteness::missing`
    /// counts. It gets a row at a count of zero, so the per-category table
    /// reconciles with `meta.question_counts.by_dataset_category` rather than
    /// dropping the class and leaving the gap invisible.
    #[test]
    fn declared_but_unobserved_categories_still_get_a_row() {
        let declared = BTreeMap::from([(String::from("1"), 2), (String::from("5"), 1)]);
        let categories = aggregate_categories(&[result(None, Verdict::Correct, 1.0)], &declared)
            .expect("declared categories produce a section");
        assert_eq!(
            categories.len(),
            3,
            "two declared ids plus the untagged row"
        );
        for id in ["1", "5"] {
            let row = categories
                .iter()
                .find(|category| category.category.as_deref() == Some(id))
                .unwrap_or_else(|| {
                    panic!("category {id} was declared and must appear in the table")
                });
            assert_eq!(row.count, 0);
            assert_eq!(row.graded_count, 0);
            assert_eq!(row.accuracy, None);
            assert_eq!(row.correct_count, 0);
        }
        // A declared LoCoMo id keeps its published label with no question to
        // read a dimension off.
        assert_eq!(
            categories
                .iter()
                .find(|category| category.category.as_deref() == Some("1"))
                .expect("category 1")
                .meaning,
            "multi-hop"
        );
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
            let tag = instance.question_type.tag();
            let published = category_meaning(id, &[tag]);
            let published = published.as_str();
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

    fn typed_result(category: Option<&str>, question_type: QuestionType) -> QuestionResult {
        QuestionResult {
            question_type,
            ..result(category, Verdict::Correct, 1.0)
        }
    }

    /// LongMemEval sets `dataset_category` to its raw `question_type` string
    /// and BEAM to its raw ability label — six labels and ten labels — and
    /// every one of those rows printed `"unknown"`, because the only table
    /// here was LoCoMo's five integers.
    ///
    /// There is still no table for either. A string label's meaning is the
    /// evaluation dimension the loader filed that category's questions under,
    /// read off the questions themselves, so it cannot drift from the loader
    /// and a label this crate has never seen still gets a meaning. This drives
    /// both public loaders through the whole aggregation and fails if a label
    /// loses its meaning, if a meaning stops matching the loader's dimension,
    /// or if a label ever collides with a LoCoMo category number — the one
    /// thing that would let the published table hijack a string label.
    #[test]
    fn string_labelled_categories_take_their_meaning_from_the_loader() {
        use crate::bench::datasets::beam::BeamBenchmark;
        use crate::bench::datasets::longmemeval::LongMemEvalS;

        let root = std::env::temp_dir().join(format!(
            "brain-eval-string-category-meaning-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(root.join("longmemeval")).expect("create longmemeval dir");
        std::fs::create_dir_all(root.join("beam")).expect("create beam dir");

        // One row per LongMemEval `question_type`, plus the `_abs` row the
        // release marks only in the question id — its native label stays
        // `single-session-user` while its dimension is abstention, so that
        // one label legitimately carries two.
        let lme_rows = [
            ("lme-1", "multi-session"),
            ("lme-2", "temporal-reasoning"),
            ("lme-3", "knowledge-update"),
            ("lme-4", "single-session-user"),
            ("lme-5", "single-session-assistant"),
            ("lme-6", "single-session-preference"),
            ("lme-7_abs", "single-session-user"),
        ]
        .iter()
        .map(|(id, question_type)| {
            serde_json::json!({
                "question_id": id,
                "question_type": question_type,
                "question": "q",
                "answer": "a",
                "haystack_dates": ["2023/05/20 (Sat) 02:21"],
                "haystack_sessions": [[{"role": "user", "content": "turn"}]]
            })
        })
        .collect::<Vec<_>>();
        std::fs::write(
            root.join("longmemeval").join("longmemeval_s.json"),
            serde_json::to_string(&lme_rows).expect("serialize longmemeval fixture"),
        )
        .expect("write longmemeval fixture");

        // Every BEAM ability label, plus one the mapping has never seen.
        let beam_labels = [
            "abstention",
            "contradiction_resolution",
            "knowledge_update",
            "event_ordering",
            "temporal_reasoning",
            "information_extraction",
            "multi_session_reasoning",
            "instruction_following",
            "preference_following",
            "summarization",
            "an_ability_added_after_this_crate_was_written",
        ];
        std::fs::write(
            root.join("beam").join("beam-100K.jsonl"),
            serde_json::to_string(&serde_json::json!({
                "conversation_id": "c",
                "sessions": [[{"role": "user", "content": "turn", "time_anchor": "March-15-2024"}]],
                "questions": beam_labels
                    .iter()
                    .map(|label| serde_json::json!({
                        "category": label,
                        "question": "q",
                        "ideal_response": "a"
                    }))
                    .collect::<Vec<_>>()
            }))
            .expect("serialize beam fixture"),
        )
        .expect("write beam fixture");

        let mut instances = LongMemEvalS.load(&root).expect("longmemeval fixture loads");
        instances.extend(BeamBenchmark.load(&root).expect("beam fixture loads"));
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(
            instances.len(),
            lme_rows.len() + beam_labels.len(),
            "the fixture must exercise every label of both loaders, or the check is partial"
        );

        let results = instances
            .iter()
            .map(|instance| {
                typed_result(instance.dataset_category.as_deref(), instance.question_type)
            })
            .collect::<Vec<_>>();
        let categories = aggregate_categories(&results, &BTreeMap::new())
            .expect("both loaders tag every question");
        let meanings = categories
            .iter()
            .filter_map(|category| Some((category.category.as_deref()?, category.meaning.as_str())))
            .collect::<BTreeMap<_, _>>();

        for (label, expected) in [
            // LongMemEval.
            ("multi-session", "multi_hop"),
            ("temporal-reasoning", "temporal"),
            ("knowledge-update", "knowledge_update"),
            ("single-session-user", "abstention / single_hop"),
            ("single-session-assistant", "single_hop"),
            ("single-session-preference", "preference"),
            // BEAM. Its `knowledge_update` and LongMemEval's
            // `knowledge-update` are different labels of the same dimension
            // and must stay separate rows.
            ("abstention", "abstention"),
            ("contradiction_resolution", "knowledge_update"),
            ("knowledge_update", "knowledge_update"),
            ("event_ordering", "temporal"),
            ("temporal_reasoning", "temporal"),
            ("information_extraction", "single_hop"),
            ("multi_session_reasoning", "multi_hop"),
            ("instruction_following", "context_execution"),
            ("preference_following", "preference"),
            ("summarization", "other"),
            ("an_ability_added_after_this_crate_was_written", "other"),
        ] {
            let meaning = meanings
                .get(label)
                .unwrap_or_else(|| panic!("a loader emitted {label:?} and no row carries it"));
            assert_eq!(
                *meaning, expected,
                "category {label:?} must report the dimension its loader chose",
            );
            assert!(
                locomo_published_label(label).is_none(),
                "{label:?} collides with a LoCoMo category number, so the published table \
                 overrides the dimension its own loader chose",
            );
        }
        assert_eq!(
            meanings.len(),
            lme_rows.len() - 1 + beam_labels.len(),
            "one row per distinct label, with the `_abs` row folded into its own label"
        );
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
