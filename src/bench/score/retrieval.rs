//! Retrieval-quality metrics.
//!
//! - [`RetrievalStats`] — shape carried inside [`crate::bench::score::EvalMetrics`].
//! - [`recall_at_k`] / [`ndcg_at_k`] / [`reciprocal_rank`] — pure functions
//!   for any caller that wants the underlying primitives.
//! - [`compute_retrieval_stats`] — aggregate over the full run.
//!
//! LoCoMo relevance uses annotated evidence turns. Other benchmarks use a
//! case-insensitive match against the reference answer.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::bench::core::outcome::QuestionResult;
use crate::bench::lanes::LanesConversation;

/// Relevance rule used to compute the retrieval metrics.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RetrievalScoring {
    /// Relevant memories contain the reference answer.
    #[default]
    AnswerSubstring,
    /// Relevant memories match annotated evidence turns.
    EvidenceTurns,
}

impl RetrievalScoring {
    /// Full heading for the text report.
    #[must_use]
    pub fn heading(self) -> &'static str {
        match self {
            Self::AnswerSubstring => {
                "Substring recall@k (DEPRECATED diagnostic — Kamalloo 2023 / NoLiMa)"
            }
            Self::EvidenceTurns => {
                "Evidence-turn recall@k (annotated evidence turns found in top K)"
            }
        }
    }

    /// Recall table title for the HTML report.
    #[must_use]
    pub fn title(self) -> &'static str {
        match self {
            Self::AnswerSubstring => "substring recall@k",
            Self::EvidenceTurns => "Evidence-turn recall@k",
        }
    }

    /// Deprecation note shown beside the HTML title for substring scoring.
    #[must_use]
    pub fn deprecation_note(self) -> Option<&'static str> {
        match self {
            Self::AnswerSubstring => Some("(deprecated diagnostic — Kamalloo 2023 / NoLiMa)"),
            Self::EvidenceTurns => None,
        }
    }
}

/// Retrieval-quality metrics at K=1, 5, and 10.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RetrievalStats {
    /// Relevance rule used for these metrics.
    pub scoring: RetrievalScoring,
    /// Recall@1: mean fraction of resolved evidence turns found at rank 1
    /// for evidence scoring. Answer-based scoring measures the fraction of
    /// questions with a relevant rank-1 hit.
    pub recall_at_1: f64,
    /// Recall@5: mean fraction of resolved evidence turns found in the top
    /// five for evidence scoring. Answer-based scoring measures the fraction
    /// of questions with a relevant hit in the top five.
    pub recall_at_5: f64,
    /// Recall@10: mean fraction of resolved evidence turns found in the top
    /// ten for evidence scoring. Answer-based scoring measures the fraction
    /// of questions with a relevant hit in the top ten.
    pub recall_at_10: f64,
    /// NDCG@5, absent when no query has a relevant item.
    pub ndcg_at_5: Option<f64>,
    /// NDCG@10, absent when no query has a relevant item.
    pub ndcg_at_10: Option<f64>,
    /// Number of queries contributing to NDCG@5.
    pub ndcg_at_5_count: usize,
    /// Number of queries contributing to NDCG@10.
    pub ndcg_at_10_count: usize,
    /// Number of queries in the recall/NDCG population.
    pub query_count: usize,
    /// Mean Reciprocal Rank over the whole ranked list.
    ///
    /// WHY THIS IS HERE AND NOT JUST ANOTHER RECALL CUT. Recall@K is a step
    /// function: it cannot tell a hit at rank 2 from a hit at rank 5, and
    /// both land in recall@5 as a flat 1.0. Most retrieval changes worth
    /// making — a wider HNSW beam, a different fusion method, a reranker —
    /// move the relevant memory *within* the top-K far more often than they
    /// move it across a K boundary. Measured only by recall@K those changes
    /// read as no-ops.
    ///
    /// MRR is the companion that sees that movement: 1.0 at rank 1, 0.5 at
    /// rank 2, 0.2 at rank 5. It is also the metric that stays informative on
    /// a corpus small enough that recall@10 is saturated at 1.0, which is
    /// where this eval currently sits.
    ///
    /// Unranked (0.0) when no relevant memory appears anywhere in the list.
    pub mrr: f64,
}

/// LoCoMo evidence indexed by question, using the text of each annotated turn.
pub struct EvidenceTurns(BTreeMap<String, BTreeSet<String>>);

impl EvidenceTurns {
    /// Retain evidence for the selected questions in the benchmark section.
    pub fn for_questions<'a>(
        conversations: Vec<LanesConversation>,
        selected_ids: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        let selected_ids: BTreeSet<_> = selected_ids.into_iter().collect();
        Self(
            conversations
                .into_iter()
                .flat_map(|conversation| {
                    let turns = conversation.turns;
                    let selected_ids = &selected_ids;
                    conversation
                        .questions
                        .into_iter()
                        .filter(move |question| {
                            selected_ids.contains(question.question_id.as_str())
                        })
                        .map(move |question| {
                            let evidence = question
                                .evidence
                                .iter()
                                .filter_map(|id| turns.get(id).cloned())
                                .collect();
                            (question.question_id, evidence)
                        })
                })
                .collect(),
        )
    }

    /// Score the ranked memories against the annotated turns for each question.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn score(&self, results: &[QuestionResult]) -> Option<RetrievalStats> {
        let mut stats = RetrievalStats {
            scoring: RetrievalScoring::EvidenceTurns,
            ..RetrievalStats::default()
        };
        let mut ndcg_5 = 0.0;
        let mut ndcg_10 = 0.0;
        for result in results {
            if result.retrieval_failed
                || result.ingestion_failed
                || result.retrieved_memory_contents.is_empty()
            {
                continue;
            }
            let Some(evidence) = self
                .0
                .get(&result.question_id)
                .filter(|turns| !turns.is_empty())
            else {
                continue;
            };
            stats.query_count += 1;
            let mut seen = BTreeSet::new();
            let mut first_rank = None;
            let mut hits_1 = 0;
            let mut hits_5 = 0;
            let mut hits_10 = 0;
            let mut dcg_5 = 0.0;
            let mut dcg_10 = 0.0;
            for (index, text) in result.retrieved_memory_contents.iter().enumerate() {
                if evidence.contains(text) && seen.insert(text) {
                    let rank = index + 1;
                    first_rank.get_or_insert(rank);
                    if rank == 1 {
                        hits_1 += 1;
                    }
                    if rank <= 5 {
                        hits_5 += 1;
                        dcg_5 += rank_discount(rank);
                    }
                    if rank <= 10 {
                        hits_10 += 1;
                        dcg_10 += rank_discount(rank);
                    }
                }
            }
            let evidence_count = evidence.len() as f64;
            stats.recall_at_1 += f64::from(hits_1) / evidence_count;
            stats.recall_at_5 += f64::from(hits_5) / evidence_count;
            stats.recall_at_10 += f64::from(hits_10) / evidence_count;
            if let Some(rank) = first_rank {
                stats.mrr += 1.0 / rank as f64;
            }
            ndcg_5 += dcg_5 / ideal_discount(evidence.len(), 5);
            ndcg_10 += dcg_10 / ideal_discount(evidence.len(), 10);
        }
        if stats.query_count == 0 {
            return None;
        }
        let count = stats.query_count as f64;
        if stats.recall_at_10 > 0.0 {
            stats.ndcg_at_5 = Some(ndcg_5 / count);
            stats.ndcg_at_10 = Some(ndcg_10 / count);
        }
        stats.ndcg_at_5_count = stats.query_count;
        stats.ndcg_at_10_count = stats.query_count;
        stats.recall_at_1 /= count;
        stats.recall_at_5 /= count;
        stats.recall_at_10 /= count;
        stats.mrr /= count;
        Some(stats)
    }
}

#[allow(clippy::cast_precision_loss)]
fn rank_discount(rank: usize) -> f64 {
    1.0 / (rank as f64 + 1.0).log2()
}

fn ideal_discount(relevant_count: usize, k: usize) -> f64 {
    (1..=k.min(relevant_count)).map(rank_discount).sum()
}

/// Aggregate retrieval stats over the run. Returns `None` when no question
/// belongs to the scoreable retrieval population.
#[must_use]
pub fn compute_retrieval_stats(results: &[QuestionResult]) -> Option<RetrievalStats> {
    if retrieval_query_count(results) == 0 {
        return None;
    }
    let recall_at_10 = mean_recall_at_k(results, 10);
    let (mut ndcg_at_5, ndcg_at_5_count) = mean_ndcg_at_k(results, 5);
    let (mut ndcg_at_10, ndcg_at_10_count) = mean_ndcg_at_k(results, 10);
    // A zero recall@10 means this group produced no successful retrieval at
    // the widest reported cut. Publishing NDCG beside it would turn an
    // undefined no-hit comparison into a claim about ranking quality.
    #[allow(clippy::float_cmp)]
    if recall_at_10 == 0.0 {
        ndcg_at_5 = None;
        ndcg_at_10 = None;
    }
    Some(RetrievalStats {
        scoring: RetrievalScoring::AnswerSubstring,
        recall_at_1: mean_recall_at_k(results, 1),
        recall_at_5: mean_recall_at_k(results, 5),
        recall_at_10,
        ndcg_at_5,
        ndcg_at_10,
        ndcg_at_5_count,
        ndcg_at_10_count,
        query_count: retrieval_query_count(results),
        mrr: mean_reciprocal_rank(results),
    })
}

fn retrieval_query_count(results: &[QuestionResult]) -> usize {
    results
        .iter()
        .filter(|r| {
            !r.retrieval_failed
                && !r.ingestion_failed
                && !r.retrieved_memory_contents.is_empty()
                && !r.ground_truth.is_empty()
        })
        .count()
}

fn mean_recall_at_k(results: &[QuestionResult], k: usize) -> f64 {
    let mut total = 0.0_f64;
    let mut count = 0_usize;
    for r in results {
        if r.retrieval_failed || r.ingestion_failed {
            continue;
        }
        // Episodic-only diagnostic: grounded / abstention answers carry
        // no ranked memory list, so they don't belong in recall@K.
        if r.retrieved_memory_contents.is_empty() {
            continue;
        }
        let ground = r.ground_truth.to_lowercase();
        if ground.is_empty() {
            continue;
        }
        let found = r
            .retrieved_memory_contents
            .iter()
            .take(k)
            .any(|c| c.to_lowercase().contains(&ground));
        total += f64::from(u8::from(found));
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        #[allow(clippy::cast_precision_loss)]
        let denom = count as f64;
        total / denom
    }
}

fn mean_ndcg_at_k(results: &[QuestionResult], k: usize) -> (Option<f64>, usize) {
    let mut total = 0.0_f64;
    let mut count = 0_usize;
    for r in results {
        if r.retrieval_failed || r.ingestion_failed {
            continue;
        }
        if r.retrieved_memory_contents.is_empty() {
            continue;
        }
        let ground = r.ground_truth.to_lowercase();
        if ground.is_empty() {
            continue;
        }
        let retrieved_ids: Vec<String> = r
            .retrieved_memory_contents
            .iter()
            .map(|c| c.to_lowercase())
            .collect();
        let relevant: Vec<String> = retrieved_ids
            .iter()
            .filter(|c| c.contains(&ground))
            .cloned()
            .collect();
        if let Some(score) = ndcg_at_k(&retrieved_ids, &relevant, k) {
            total += score;
            count += 1;
        }
    }
    if count == 0 {
        (None, 0)
    } else {
        #[allow(clippy::cast_precision_loss)]
        let denom = count as f64;
        (Some(total / denom), count)
    }
}

/// Mean Reciprocal Rank across the run.
///
/// Scored over the same population as recall and NDCG — a question is counted
/// only when it produced a ranked list and carries a ground truth, so grounded
/// and abstention answers stay excluded exactly as they are above.
fn mean_reciprocal_rank(results: &[QuestionResult]) -> f64 {
    let mut total = 0.0_f64;
    let mut count = 0_usize;
    for r in results {
        if r.retrieval_failed || r.ingestion_failed {
            continue;
        }
        if r.retrieved_memory_contents.is_empty() {
            continue;
        }
        let ground = r.ground_truth.to_lowercase();
        if ground.is_empty() {
            continue;
        }
        let ranked: Vec<String> = r
            .retrieved_memory_contents
            .iter()
            .map(|c| c.to_lowercase())
            .collect();
        total += reciprocal_rank(&ranked, |c| c.contains(&ground));
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        #[allow(clippy::cast_precision_loss)]
        let denom = count as f64;
        total / denom
    }
}

/// Reciprocal rank of the FIRST item satisfying `is_relevant`.
///
/// `1 / (1-based rank)`, or `0.0` when nothing in the list is relevant. Takes
/// a predicate rather than a slice of ids because relevance here is a
/// substring test against ground truth, not set membership — see the module
/// note about the approximation.
#[must_use]
pub fn reciprocal_rank<T, F>(ranked: &[T], is_relevant: F) -> f64
where
    F: Fn(&T) -> bool,
{
    ranked.iter().position(is_relevant).map_or(0.0, |i| {
        #[allow(clippy::cast_precision_loss)]
        let rank = (i + 1) as f64;
        1.0 / rank
    })
}

/// Recall@K — fraction of `relevant` items present in the top-K of
/// `retrieved`. Returns `1.0` vacuously when `relevant` is empty.
#[must_use]
pub fn recall_at_k(retrieved: &[String], relevant: &[String], k: usize) -> f64 {
    if relevant.is_empty() {
        return 1.0;
    }
    let top_k: Vec<&String> = retrieved.iter().take(k).collect();
    let found = relevant.iter().filter(|r| top_k.contains(r)).count();
    #[allow(clippy::cast_precision_loss)]
    let denom = relevant.len() as f64;
    found as f64 / denom
}

/// NDCG@K with binary relevance. Returns `None` when `relevant` is empty:
/// there is no ideal ranking to compare against for that query.
#[must_use]
pub fn ndcg_at_k(retrieved: &[String], relevant: &[String], k: usize) -> Option<f64> {
    if relevant.is_empty() {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let dcg: f64 = retrieved
        .iter()
        .take(k)
        .enumerate()
        .map(|(i, id)| {
            let rel = f64::from(u8::from(relevant.contains(id)));
            rel / (i as f64 + 2.0).log2()
        })
        .sum();
    let idcg = ideal_discount(relevant.len(), k);
    if idcg == 0.0 {
        None
    } else {
        Some(dcg / idcg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::core::instance::QuestionType;
    use crate::bench::core::outcome::{AnswerKind, Verdict};

    fn question(retrieved: &str, ground_truth: &str) -> QuestionResult {
        QuestionResult {
            question_id: "q".into(),
            question_type: QuestionType::SingleHop,
            question: "question".into(),
            ground_truth: ground_truth.into(),
            system_answer: String::new(),
            answer_kind: AnswerKind::Single,
            verdict: Verdict::NotJudged,
            score: 0.0,
            write_latency_ms: 0,
            read_latency_ms: 0,
            tokens_write: 0,
            tokens_read: 0,
            synth_tokens: None,
            memories_retrieved: if retrieved.is_empty() { 0 } else { 1 },
            retrieved_memory_contents: if retrieved.is_empty() {
                Vec::new()
            } else {
                vec![retrieved.into()]
            },
            judge_reasoning: String::new(),
            context_supported: None,
            context_support_reasoning: String::new(),
            ingestion_failed: false,
            retrieval_failed: false,
            write_attempted: 0,
            write_stored: 0,
            write_deduplicated: 0,
            dataset_category: None,
        }
    }

    #[test]
    fn ingest_and_evidence_render_turns_identically() {
        use crate::bench::core::benchmark::Benchmark;
        use crate::bench::datasets::locomo::LocomoBenchmark;
        use crate::bench::lanes::gold::load_conversations;
        use std::fs;

        let root = std::env::temp_dir().join(format!(
            "brain-eval-locomo-turn-rendering-{}",
            std::process::id()
        ));
        let dataset_dir = root.join("locomo");
        fs::create_dir_all(&dataset_dir).expect("create fixture directory");
        let path = dataset_dir.join("locomo10.json");
        fs::write(
            &path,
            r#"[{
                "sample_id": "test-conversation",
                "conversation": {
                    "session_1_date_time": "1:00 pm on 7 May, 2023",
                    "session_1": [
                        {"dia_id": "D1:1", "speaker": "Alice", "text": "Hello"},
                        {"dia_id": "D1:2", "speaker": "Bob", "text": "Let's meet at the café."}
                    ],
                    "session_2_date_time": "2:00 pm on 8 May, 2023",
                    "session_2": [
                        {"dia_id": "D2:1", "speaker": "Alice", "text": "I reserved a table."}
                    ]
                },
                "qa": [{
                    "question": "What did they arrange?",
                    "answer": "Lunch together",
                    "category": 1,
                    "evidence": ["D1:2", "D2:1"]
                }]
            }]"#,
        )
        .expect("write LoCoMo fixture");
        let instances = LocomoBenchmark.load(&root);
        let conversations = load_conversations(&path);
        fs::remove_file(&path).expect("remove LoCoMo fixture");
        fs::remove_dir(dataset_dir).expect("remove fixture dataset directory");
        fs::remove_dir(root).expect("remove fixture root");

        let instances = instances.expect("load ingest instances");
        let [instance] = instances.as_slice() else {
            panic!("expected one ingest instance");
        };
        let evidence = EvidenceTurns::for_questions(
            conversations.expect("load evidence conversations"),
            [instance.question_id.as_str()],
        );
        let ranked = [
            instance.sessions[0].turns[1].content.clone(),
            instance.sessions[1].turns[0].content.clone(),
        ];
        assert_eq!(
            evidence.0[&instance.question_id],
            BTreeSet::from(ranked.clone())
        );

        let mut result = question("", &instance.answer);
        result.question_id.clone_from(&instance.question_id);
        result.memories_retrieved = ranked.len();
        result.retrieved_memory_contents = ranked.into();
        let stats = evidence.score(&[result]).expect("score ranked evidence");
        assert_eq!(stats.scoring, RetrievalScoring::EvidenceTurns);
        assert!((stats.recall_at_10 - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn ack_ingest_evidence_at_rank_one_counts_without_the_literal_answer() {
        use crate::bench::datasets::locomo::turn_content;
        use crate::bench::lanes::{parse_evidence_refs, GoldQuestion};
        use crate::bench::score::metrics::compute_evidence_metrics;

        let turn = turn_content(
            Some("1:56 pm on 8 May, 2023"),
            "Caroline",
            "I went to a LGBTQ support group yesterday.",
        );
        let mut result = question(&turn, "7 May 2023");
        result.write_attempted = 1;
        result.write_stored = 1;

        let refs = parse_evidence_refs(&["D1:3".into()]);
        let evidence = EvidenceTurns::for_questions(
            vec![LanesConversation {
                sample_id: "conv-26".into(),
                turns: BTreeMap::from([(refs[0], turn)]),
                questions: vec![GoldQuestion {
                    question_id: result.question_id.clone(),
                    question: result.question.clone(),
                    category: Some(2),
                    evidence: refs,
                }],
            }],
            [result.question_id.as_str()],
        );

        let metrics = compute_evidence_metrics(&[result], &[], &evidence);
        let headline = metrics.retrieval.expect("ranked evidence");
        let capability = metrics
            .per_capability
            .iter()
            .find_map(|row| row.retrieval.as_ref())
            .expect("ranked capability evidence");
        for stats in [&headline, capability] {
            assert!((stats.recall_at_1 - 1.0).abs() < f64::EPSILON);
            assert!((stats.recall_at_5 - 1.0).abs() < f64::EPSILON);
            assert!((stats.recall_at_10 - 1.0).abs() < f64::EPSILON);
            assert!((stats.mrr - 1.0).abs() < f64::EPSILON);
            assert_eq!(stats.ndcg_at_5, Some(1.0));
            assert_eq!(stats.ndcg_at_10, Some(1.0));
        }
    }

    #[test]
    fn ack_ingest_conv_26_scores_fraction_of_annotated_turns() {
        use crate::bench::lanes::{DiaId, GoldQuestion};

        let turns: BTreeMap<_, _> = (1..=14)
            .map(|turn| {
                let id = DiaId { session: 1, turn };
                (id, format!("Caroline: Conversation turn {id}"))
            })
            .collect();
        let cases = [
            (
                "conv-26-0000",
                "7 May 2023",
                &[3][..],
                [3, 1, 2, 4, 5, 6, 7, 8, 10, 13],
                [1.0, 1.0, 1.0, 1.0],
            ),
            (
                "conv-26-0001",
                "Sunrise at the lake",
                &[12][..],
                [1, 14, 2, 3, 4, 5, 6, 7, 8, 10],
                [0.0, 0.0, 0.0, 0.0],
            ),
            (
                "conv-26-0002",
                "A literal answer absent from the ranked turns",
                &[9, 11][..],
                [1, 2, 3, 11, 4, 5, 6, 7, 8, 10],
                [0.0, 0.5, 0.5, 0.25],
            ),
        ];
        let mut results = Vec::new();
        let mut questions = Vec::new();
        for (id, answer, annotated, ranked, _) in cases {
            let mut result = question("", answer);
            result.question_id = id.into();
            result.write_attempted = 419;
            result.write_stored = 419;
            result.memories_retrieved = ranked.len();
            result.retrieved_memory_contents = ranked
                .map(|turn| turns[&DiaId { session: 1, turn }].clone())
                .into();
            questions.push(GoldQuestion {
                question_id: id.into(),
                question: result.question.clone(),
                category: None,
                evidence: annotated
                    .iter()
                    .map(|&turn| DiaId { session: 1, turn })
                    .collect(),
            });
            results.push(result);
        }
        let evidence = EvidenceTurns::for_questions(
            vec![LanesConversation {
                sample_id: "conv-26".into(),
                turns,
                questions,
            }],
            results.iter().map(|result| result.question_id.as_str()),
        );
        let assert_scores = |stats: RetrievalStats, expected: [f64; 4]| {
            let actual = [
                stats.recall_at_1,
                stats.recall_at_5,
                stats.recall_at_10,
                stats.mrr,
            ];
            for (actual, expected) in actual.into_iter().zip(expected) {
                assert!((actual - expected).abs() < f64::EPSILON);
            }
        };
        for (result, (_, _, _, _, expected)) in results.iter().zip(cases) {
            let stats = evidence.score(std::slice::from_ref(result)).unwrap();
            assert_scores(stats, expected);
        }
        let stats = evidence.score(&results).unwrap();
        assert_eq!(stats.query_count, 3);
        assert_scores(stats, [1.0 / 3.0, 0.5, 0.5, 5.0 / 12.0]);
        assert_scores(compute_retrieval_stats(&results).unwrap(), [0.0; 4]);
    }

    #[test]
    fn recall_at_k_perfect() {
        let retrieved = vec!["a".to_owned(), "b".to_owned(), "c".to_owned()];
        let relevant = vec!["a".to_owned(), "b".to_owned()];
        assert!((recall_at_k(&retrieved, &relevant, 3) - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn recall_at_k_partial() {
        let retrieved = vec!["a".to_owned(), "x".to_owned(), "y".to_owned()];
        let relevant = vec!["a".to_owned(), "b".to_owned()];
        assert!((recall_at_k(&retrieved, &relevant, 3) - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn recall_at_k_empty_relevant_is_vacuously_one() {
        assert!(
            (recall_at_k(&["x".to_owned()], &[], 5) - 1.0).abs() < f64::EPSILON,
            "no relevant items => trivially perfect"
        );
    }

    #[test]
    fn ndcg_at_k_perfect_ordering() {
        let retrieved = vec!["a".to_owned(), "b".to_owned(), "c".to_owned()];
        let relevant = vec!["a".to_owned(), "b".to_owned()];
        assert!(
            (ndcg_at_k(&retrieved, &relevant, 3).expect("scoreable") - 1.0).abs() < f64::EPSILON
        );
    }

    #[test]
    fn ndcg_at_k_empty_relevant_is_absent() {
        assert_eq!(ndcg_at_k(&["a".to_owned()], &[], 3), None);
    }

    #[test]
    fn no_relevant_item_is_absent_from_aggregate_ndcg() {
        let result = question("unrelated", "missing");
        let stats = compute_retrieval_stats(&[result]).expect("retrieval population");
        assert_eq!(stats.ndcg_at_5, None);
        assert_eq!(stats.ndcg_at_10, None);
        assert_eq!(stats.ndcg_at_5_count, 0);
        assert_eq!(stats.ndcg_at_10_count, 0);
    }

    #[test]
    fn mixed_group_ndcg_uses_only_scoreable_queries_and_reports_count() {
        let scoreable = question("hit", "hit");
        let unscoreable = question("unrelated", "missing");
        let stats =
            compute_retrieval_stats(&[scoreable, unscoreable]).expect("retrieval population");
        assert_eq!(stats.ndcg_at_5, Some(1.0));
        assert_eq!(stats.ndcg_at_5_count, 1);
        assert_eq!(stats.query_count, 2);
    }

    #[test]
    fn zero_recall_at_largest_cut_implies_absent_ndcg() {
        let result = question("unrelated", "missing");
        let stats = compute_retrieval_stats(&[result]).expect("retrieval population");
        assert_eq!(stats.recall_at_10, 0.0);
        assert!(stats.ndcg_at_5.is_none());
        assert!(stats.ndcg_at_10.is_none());
    }

    #[test]
    fn retrieved_contents_without_ground_truth_are_not_a_measurement_population() {
        let result = question("answer", "");
        assert!(compute_retrieval_stats(&[result]).is_none());
    }

    // ── MRR ───────────────────────────────────────────────────────────────

    /// Every field of `RetrievalStats` must appear in every reporter.
    ///
    /// `mrr` was computed for a whole release and printed by none of them —
    /// the one rank-based metric in the struct, invisible on exactly the
    /// corpus its own doc comment says it exists for. Listing the fields by
    /// hand would repeat the mistake, so they are read out of this file's own
    /// source: add a field to the struct and this fails until all three
    /// reporters show it.
    #[test]
    fn every_retrieval_stat_reaches_every_reporter() {
        let own = include_str!("retrieval.rs");
        let body = own
            .split_once("pub struct RetrievalStats {")
            .expect("struct RetrievalStats")
            .1
            .split_once("\n}")
            .expect("end of struct")
            .0;
        let fields: Vec<&str> = body
            .lines()
            .filter_map(|l| l.trim().strip_prefix("pub "))
            .filter_map(|l| l.split_once(':'))
            .map(|(name, _)| name)
            .collect();
        assert!(fields.len() >= 6, "parsed too few fields: {fields:?}");

        // The two file reporters are the complete record and must carry
        // every stat. The CLI summary is a deliberate one-screen subset (it
        // prints recall@k and MRR, not nDCG), so it is not held to this.
        // The text reporter is a module of per-block files, so the record it
        // must carry is all of them together: the retrieval cuts are rendered
        // in two of them today. A new block file must be added to this list or
        // this test silently stops covering it.
        let text_src = concat!(
            include_str!("../report/format/text/mod.rs"),
            include_str!("../report/format/text/breakdown.rs"),
            include_str!("../report/format/text/capability.rs"),
            include_str!("../report/format/text/comparability.rs"),
            include_str!("../report/format/text/competitors.rs"),
            include_str!("../report/format/text/meta.rs"),
            include_str!("../report/format/text/retrieval.rs"),
            include_str!("../report/format/text/summary.rs"),
            include_str!("../report/format/text/values.rs"),
        );
        for (reporter, src) in [
            ("text", text_src),
            ("html", include_str!("../report/format/html.rs")),
        ] {
            for field in &fields {
                assert!(
                    src.contains(&format!("r.{field}")),
                    "{reporter} reporter never shows RetrievalStats::{field}",
                );
            }
        }
    }

    #[test]
    fn reciprocal_rank_is_one_over_the_first_hit() {
        let ranked = vec!["x".to_owned(), "y".to_owned(), "hit".to_owned()];
        let rr = reciprocal_rank(&ranked, |c| c == "hit");
        assert!((rr - 1.0 / 3.0).abs() < 1e-12, "rank 3 => 1/3, got {rr}");
    }

    #[test]
    fn reciprocal_rank_rewards_rank_one() {
        let ranked = vec!["hit".to_owned(), "x".to_owned()];
        assert!((reciprocal_rank(&ranked, |c| c == "hit") - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn reciprocal_rank_is_zero_when_nothing_is_relevant() {
        let ranked = vec!["x".to_owned(), "y".to_owned()];
        assert!(reciprocal_rank(&ranked, |c| c == "hit").abs() < f64::EPSILON);
    }

    #[test]
    fn reciprocal_rank_takes_only_the_first_hit() {
        // Two relevant items: MRR is defined on the FIRST, so a second hit
        // further down must not raise the score.
        let ranked = vec!["x".to_owned(), "hit".to_owned(), "hit".to_owned()];
        let rr = reciprocal_rank(&ranked, |c| c == "hit");
        assert!((rr - 0.5).abs() < f64::EPSILON, "rank 2 => 0.5, got {rr}");
    }

    /// THE REASON MRR IS HERE. Two runs where the relevant memory moves from
    /// rank 5 to rank 1 are IDENTICAL under recall@5 — both 1.0 — and that is
    /// exactly the movement a wider HNSW beam or a reranker produces. MRR is
    /// the metric that can see it.
    #[test]
    fn mrr_separates_runs_that_recall_at_k_cannot() {
        let worse = vec![
            "x".to_owned(),
            "x".to_owned(),
            "x".to_owned(),
            "x".to_owned(),
            "hit".to_owned(),
        ];
        let better = vec![
            "hit".to_owned(),
            "x".to_owned(),
            "x".to_owned(),
            "x".to_owned(),
            "x".to_owned(),
        ];
        let relevant = vec!["hit".to_owned()];

        // Recall@5 cannot tell them apart.
        let r_worse = recall_at_k(&worse, &relevant, 5);
        let r_better = recall_at_k(&better, &relevant, 5);
        assert!(
            (r_worse - r_better).abs() < f64::EPSILON,
            "recall@5 should be blind to the reordering"
        );

        // MRR can: 1/5 against 1/1.
        let m_worse = reciprocal_rank(&worse, |c| c == "hit");
        let m_better = reciprocal_rank(&better, |c| c == "hit");
        assert!((m_worse - 0.2).abs() < 1e-12);
        assert!((m_better - 1.0).abs() < f64::EPSILON);
        assert!(m_better > m_worse);
    }
}
