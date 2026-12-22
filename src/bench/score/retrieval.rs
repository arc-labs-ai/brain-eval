//! Retrieval-quality metrics.
//!
//! - [`RetrievalStats`] — shape carried inside [`crate::bench::score::EvalMetrics`].
//! - [`recall_at_k`] / [`ndcg_at_k`] / [`reciprocal_rank`] — pure functions
//!   over ranked ids and a relevant set, for any caller that has one.
//! - [`compute_retrieval_stats`] — rank-sensitive aggregates over the full run.
//!
//! In the run aggregate a question that cites its evidence turns is scored
//! by where the memories holding those turns ranked ([`EvidenceRanks`]):
//! relevance is the memory's identity. A question without cited evidence
//! falls back to the gold string: a retrieved memory is relevant when it
//! contains the ground truth (case-insensitive), so those figures measure
//! where a memory holding the gold string ranks, never whether the gold
//! string appears.

use serde::{Deserialize, Serialize};

use crate::bench::core::outcome::QuestionResult;
use crate::bench::score::EvidenceRanks;

/// Rank-sensitive retrieval quality: NDCG at 5 and 10 results, and MRR.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RetrievalStats {
    /// NDCG@5, absent when no query has a relevant item.
    pub ndcg_at_5: Option<f64>,
    /// NDCG@10, absent when no query has a relevant item.
    pub ndcg_at_10: Option<f64>,
    /// Number of queries contributing to NDCG@5.
    pub ndcg_at_5_count: usize,
    /// Number of queries contributing to NDCG@10.
    pub ndcg_at_10_count: usize,
    /// Number of queries in the retrieval population: questions with
    /// neither ingestion nor retrieval failed that either cite ingested
    /// evidence turns, or returned a ranked list and carry a ground truth.
    pub query_count: usize,
    /// Queries in the population scored by their cited evidence turns; the
    /// rest are scored by the gold string.
    pub evidence_query_count: usize,
    /// Mean Reciprocal Rank over the whole ranked list: 1.0 at rank 1, 0.5 at
    /// rank 2, 0.2 at rank 5, so it separates runs that move the relevant
    /// memory within the top results.
    ///
    /// Unranked (0.0) when no relevant memory appears anywhere in the list.
    pub mrr: f64,
}

/// How one question's retrieval is scored.
enum Relevance<'a> {
    /// The memories holding its cited evidence turns.
    Evidence(&'a EvidenceRanks),
    /// Memories whose text contains the lowercased ground truth.
    GoldString { ranked: Vec<String>, ground: String },
}

impl<'a> Relevance<'a> {
    /// The question's relevance, or `None` when it is outside the
    /// retrieval population.
    fn of(result: &'a QuestionResult) -> Option<Self> {
        if result.retrieval_failed || result.ingestion_failed {
            return None;
        }
        if let Some(ranks) = &result.evidence_ranks {
            return Some(Self::Evidence(ranks));
        }
        let ground = result.ground_truth.to_lowercase();
        if result.retrieved_memory_contents.is_empty() || ground.is_empty() {
            return None;
        }
        Some(Self::GoldString {
            ranked: result
                .retrieved_memory_contents
                .iter()
                .map(|content| content.to_lowercase())
                .collect(),
            ground,
        })
    }

    /// NDCG@k; `None` for a gold-string question with no relevant memory,
    /// whose ideal ranking is undefined.
    fn ndcg_at(&self, k: usize) -> Option<f64> {
        match self {
            Self::Evidence(ranks) => Some(ranks.ndcg_at(k)),
            Self::GoldString { ranked, ground } => {
                let relevant: Vec<String> = ranked
                    .iter()
                    .filter(|content| content.contains(ground.as_str()))
                    .cloned()
                    .collect();
                ndcg_at_k(ranked, &relevant, k)
            }
        }
    }

    fn reciprocal_rank(&self) -> f64 {
        match self {
            Self::Evidence(ranks) => ranks.reciprocal_rank(),
            Self::GoldString { ranked, ground } => {
                reciprocal_rank(ranked, |content| content.contains(ground.as_str()))
            }
        }
    }
}

/// Aggregate retrieval stats over the run. Returns `None` when no question
/// belongs to the scoreable retrieval population.
#[must_use]
pub fn compute_retrieval_stats(results: &[QuestionResult]) -> Option<RetrievalStats> {
    let population: Vec<Relevance<'_>> = results.iter().filter_map(Relevance::of).collect();
    if population.is_empty() {
        return None;
    }
    let (mut ndcg_at_5, ndcg_at_5_count) = mean_ndcg_at_k(&population, 5);
    let (mut ndcg_at_10, ndcg_at_10_count) = mean_ndcg_at_k(&population, 10);
    // An NDCG@10 of exactly zero means no query ranked a relevant memory in
    // its top 10. Publishing NDCG then would turn an undefined no-hit
    // comparison into a claim about ranking quality.
    #[allow(clippy::float_cmp)]
    if ndcg_at_10 == Some(0.0) {
        ndcg_at_5 = None;
        ndcg_at_10 = None;
    }
    #[allow(clippy::cast_precision_loss)]
    let mrr = population
        .iter()
        .map(Relevance::reciprocal_rank)
        .sum::<f64>()
        / population.len() as f64;
    Some(RetrievalStats {
        ndcg_at_5,
        ndcg_at_10,
        ndcg_at_5_count,
        ndcg_at_10_count,
        query_count: population.len(),
        evidence_query_count: population
            .iter()
            .filter(|relevance| matches!(relevance, Relevance::Evidence(_)))
            .count(),
        mrr,
    })
}

fn mean_ndcg_at_k(population: &[Relevance<'_>], k: usize) -> (Option<f64>, usize) {
    let scores: Vec<f64> = population
        .iter()
        .filter_map(|relevance| relevance.ndcg_at(k))
        .collect();
    if scores.is_empty() {
        (None, 0)
    } else {
        #[allow(clippy::cast_precision_loss)]
        let denom = scores.len() as f64;
        (Some(scores.iter().sum::<f64>() / denom), scores.len())
    }
}

/// Reciprocal rank of the FIRST item satisfying `is_relevant`.
///
/// `1 / (1-based rank)`, or `0.0` when nothing in the list is relevant. Takes
/// a predicate rather than a slice of ids because relevance here is a
/// substring test against ground truth, not set membership — see the module
/// note.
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
    let ideal_k = k.min(relevant.len());
    #[allow(clippy::cast_precision_loss)]
    let idcg: f64 = (0..ideal_k)
        .map(|i| 1.0_f64 / (i as f64 + 2.0).log2())
        .sum();
    if idcg == 0.0 {
        None
    } else {
        Some(dcg / idcg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::core::outcome::{AnswerKind, Verdict};
    use crate::domain::QuestionType;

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
            recall_degraded: None,
            evidence_ranks: None,
            dataset_category: None,
        }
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
    fn a_relevant_memory_only_below_the_top_ten_withholds_ndcg() {
        let mut result = question("x", "gold");
        result.retrieved_memory_contents = (0..10)
            .map(|_| "x".to_owned())
            .chain(std::iter::once("gold".to_owned()))
            .collect();
        let stats = compute_retrieval_stats(&[result]).expect("retrieval population");
        assert!((stats.mrr - 1.0 / 11.0).abs() < 1e-12, "{}", stats.mrr);
        assert!(stats.ndcg_at_5.is_none());
        assert!(stats.ndcg_at_10.is_none());
    }

    fn cited(relevant: &[u128], recalled: &[u128]) -> Option<EvidenceRanks> {
        EvidenceRanks::rank(
            &relevant.iter().copied().collect(),
            recalled.iter().copied(),
        )
    }

    /// A temporal answer ("2019") is never spelled by the memory that grounds
    /// it ("around 3 years ago"); its cited evidence at rank 1 is a perfect
    /// retrieval, not an unranked one.
    #[test]
    fn a_question_citing_evidence_is_ranked_by_its_evidence_not_the_gold_string() {
        let mut result = question("I first watched it around 3 years ago", "2019");
        result.evidence_ranks = cited(&[7], &[7, 8]);
        let stats = compute_retrieval_stats(&[result]).expect("retrieval population");
        assert!((stats.mrr - 1.0).abs() < f64::EPSILON, "{}", stats.mrr);
        assert_eq!(stats.ndcg_at_5, Some(1.0));
        assert_eq!(stats.ndcg_at_5_count, 1);
        assert_eq!(stats.query_count, 1);
        assert_eq!(stats.evidence_query_count, 1);
    }

    /// Cited evidence that did not come back is a known miss: it stays in
    /// the NDCG population and scores zero beside a hit.
    #[test]
    fn missed_cited_evidence_scores_zero_inside_the_population() {
        let mut hit = question("x", "gold");
        hit.evidence_ranks = cited(&[1], &[1]);
        let mut miss = question("gold", "gold");
        miss.evidence_ranks = cited(&[2], &[3]);
        let stats = compute_retrieval_stats(&[hit, miss]).expect("retrieval population");
        assert_eq!(stats.ndcg_at_10_count, 2);
        assert_eq!(stats.ndcg_at_10, Some(0.5));
        assert!((stats.mrr - 0.5).abs() < f64::EPSILON);
    }

    /// A question citing evidence whose recall came back empty is still
    /// measured: the evidence was not retrieved.
    #[test]
    fn an_empty_recall_against_cited_evidence_is_a_measured_miss() {
        let mut result = question("", "gold");
        result.evidence_ranks = cited(&[2], &[]);
        let stats = compute_retrieval_stats(&[result]).expect("retrieval population");
        assert_eq!(stats.query_count, 1);
        assert!(stats.mrr.abs() < f64::EPSILON);
    }

    /// Questions with and without cited evidence share one population, each
    /// scored by its own relevance.
    #[test]
    fn questions_without_cited_evidence_fall_back_to_the_gold_string() {
        let mut evidence = question("unrelated", "missing");
        evidence.evidence_ranks = cited(&[4], &[9, 4]);
        let gold = question("the gold string", "gold");
        let stats = compute_retrieval_stats(&[evidence, gold]).expect("retrieval population");
        assert_eq!(stats.query_count, 2);
        assert_eq!(stats.evidence_query_count, 1);
        assert!((stats.mrr - 0.75).abs() < 1e-12, "{}", stats.mrr);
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
        assert!(
            !fields.iter().any(|field| field.starts_with("recall_at")),
            "substring recall@k is not a reported retrieval figure: {fields:?}"
        );

        // The two file reporters are the complete record and must carry
        // every stat. The CLI summary is a deliberate one-screen subset (it
        // prints MRR, not nDCG), so it is not held to this.
        // The text reporter is a module of per-block files, so the record it
        // must carry is all of them together: the retrieval cuts are rendered
        // in two of them today. The HTML reporter is likewise split by page
        // section. A new block or section file must be added to its list or
        // this test silently stops covering it.
        let text_src = concat!(
            include_str!("../../report/format/text/mod.rs"),
            include_str!("../../report/format/text/breakdown.rs"),
            include_str!("../../report/format/text/capability.rs"),
            include_str!("../../report/format/text/comparability.rs"),
            include_str!("../../report/format/text/competitors.rs"),
            include_str!("../../report/format/text/meta.rs"),
            include_str!("../../report/format/text/retrieval.rs"),
            include_str!("../../report/format/text/summary.rs"),
            include_str!("../../report/format/text/values.rs"),
        );
        let html_src = concat!(
            include_str!("../../report/format/html.rs"),
            include_str!("../../report/format/html/capability.rs"),
            include_str!("../../report/format/html/cells.rs"),
            include_str!("../../report/format/html/integrity.rs"),
            include_str!("../../report/format/html/page.rs"),
            include_str!("../../report/format/html/spread.rs"),
            include_str!("../../report/format/html/style.rs"),
        );
        for (reporter, src) in [("text", text_src), ("html", html_src)] {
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
