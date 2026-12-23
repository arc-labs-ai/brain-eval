//! Folding per-question observations into the run report.

use std::collections::BTreeMap;

use super::{LanesConfig, LanesReport, QuestionObservation, ScoredList};
use crate::bench::lanes::metrics::{metric_spread, LaneMetrics, MetricSpread};

#[allow(clippy::cast_precision_loss)]
/// How much of the conversation could be labelled at all, which bounds every
/// figure computed from it.
pub struct Coverage {
    /// Turns whose text was found verbatim among the space's memories.
    pub matched: usize,
    /// Distinct memories enumerated in the space.
    pub memories: usize,
    /// Evidence references naming no turn in the conversation.
    pub unresolved: usize,
    /// Evidence turns whose text matched no memory in the space.
    pub unmatched: usize,
    /// Questions with at least one gold memory id.
    pub scoreable: usize,
}

pub fn aggregate(
    config: &LanesConfig,
    conversation: &crate::bench::lanes::gold::LanesConversation,
    coverage: &Coverage,
    observations: &[QuestionObservation],
) -> LanesReport {
    let noise_floor = ScoredList::ALL
        .into_iter()
        .map(|list| {
            (
                list.id().to_owned(),
                list_noise_floor(list, config.repetitions, observations),
            )
        })
        .collect();
    let mut by_category = BTreeMap::new();
    for list in ScoredList::ALL {
        let mut categories: BTreeMap<String, Vec<LaneMetrics>> = BTreeMap::new();
        for observation in observations {
            if let Some(metric) = observation.metrics.get(list.id()) {
                categories
                    .entry(
                        observation
                            .category
                            .map_or_else(|| "unknown".to_owned(), |category| category.to_string()),
                    )
                    .or_default()
                    .push(*metric);
            }
        }
        by_category.insert(
            list.id().to_owned(),
            categories
                .into_iter()
                .map(|(category, values)| (category, mean_metrics(&values)))
                .collect(),
        );
    }
    let mut gold_dropped_by = BTreeMap::new();
    for observation in observations {
        for (step, ids) in &observation.gold_dropped_by {
            *gold_dropped_by.entry(step.clone()).or_insert(0) += ids.len();
        }
    }
    let gold_in_some_lane = if observations.is_empty() {
        0.0
    } else {
        observations
            .iter()
            .filter(|observation| observation.gold_in_some_lane)
            .count() as f64
            / observations.len() as f64
    };
    LanesReport {
        label: config.label.clone(),
        conversation_id: conversation.sample_id.clone(),
        turns_in_conversation: conversation.turns.len(),
        turns_matched_to_memories: coverage.matched,
        memories_in_space: coverage.memories,
        questions_total: conversation.questions.len(),
        questions_scoreable: coverage.scoreable,
        unresolved_evidence_refs: coverage.unresolved,
        unmatched_evidence_turns: coverage.unmatched,
        repetitions: config.repetitions,
        top_k: config.top_k,
        question_time: config.question_time,
        noise_floor,
        by_category,
        gold_in_some_lane,
        gold_dropped_by,
        observations: observations.len(),
    }
}

#[allow(clippy::cast_precision_loss)]
pub fn list_noise_floor(
    list: ScoredList,
    repetitions: usize,
    observations: &[QuestionObservation],
) -> BTreeMap<String, MetricSpread> {
    let mut metrics = BTreeMap::new();
    for name in ["recall_at_1", "recall_at_5", "recall_at_10", "mrr"] {
        let values = (0..repetitions)
            .filter_map(|repetition| {
                let rows = observations
                    .iter()
                    .filter(|observation| observation.repetition == repetition);
                let values = rows
                    .filter_map(|observation| {
                        observation
                            .metrics
                            .get(list.id())
                            .map(|metric| metric_value(metric, name))
                    })
                    .collect::<Vec<_>>();
                if values.is_empty() {
                    None
                } else {
                    Some(values.iter().sum::<f64>() / values.len() as f64)
                }
            })
            .collect::<Vec<_>>();
        if let Some(spread) = metric_spread(&values) {
            metrics.insert(name.to_owned(), spread);
        }
    }
    metrics
}

fn metric_value(metric: &LaneMetrics, name: &str) -> f64 {
    match name {
        "recall_at_1" => metric.recall_at_1,
        "recall_at_5" => metric.recall_at_5,
        "recall_at_10" => metric.recall_at_10,
        "mrr" => metric.mrr,
        _ => 0.0,
    }
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn mean_metrics(values: &[LaneMetrics]) -> LaneMetrics {
    let n = values.len() as f64;
    LaneMetrics {
        recall_at_1: values.iter().map(|v| v.recall_at_1).sum::<f64>() / n,
        recall_at_5: values.iter().map(|v| v.recall_at_5).sum::<f64>() / n,
        recall_at_10: values.iter().map(|v| v.recall_at_10).sum::<f64>() / n,
        mrr: values.iter().map(|v| v.mrr).sum::<f64>() / n,
        ranked_len: (values.iter().map(|v| v.ranked_len as f64).sum::<f64>() / n).round() as usize,
    }
}
