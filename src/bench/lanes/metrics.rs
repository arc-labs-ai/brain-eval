//! Pure per-lane retrieval metrics.

use std::collections::BTreeSet;

use crate::bench::score::retrieval::{recall_at_k, reciprocal_rank};

/// Retrieval quality of one ranked list against one question's gold set.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LaneMetrics {
    /// Fraction of the gold set present in the top 1.
    pub recall_at_1: f64,
    /// Fraction of the gold set present in the top 5.
    pub recall_at_5: f64,
    /// Fraction of the gold set present in the top 10.
    pub recall_at_10: f64,
    /// Reciprocal rank of the first gold item, scored to the same depth for
    /// every lane. A lane's raw candidate list runs hundreds deep while the
    /// fused list is capped at the requested `k`, so an untruncated reciprocal
    /// rank would compare the two over different depths.
    pub mrr: f64,
    /// Length of the ranked list this was scored over.
    pub ranked_len: usize,
}

/// Score one ranked list of memory ids against one gold set, truncating the
/// reciprocal rank at `depth`.
///
/// `None` when the gold set is empty: that question is not a retrieval
/// measurement, and recall over no relevant item is vacuously perfect, so
/// scoring it would raise every figure it was averaged into.
#[must_use]
pub fn lane_metrics(ranked: &[u128], gold: &BTreeSet<u128>, depth: usize) -> Option<LaneMetrics> {
    if gold.is_empty() {
        return None;
    }
    let ranked_strings: Vec<String> = ranked.iter().map(ToString::to_string).collect();
    let gold_strings: Vec<String> = gold.iter().map(ToString::to_string).collect();
    let scored = &ranked[..depth.min(ranked.len())];
    Some(LaneMetrics {
        recall_at_1: recall_at_k(&ranked_strings, &gold_strings, 1),
        recall_at_5: recall_at_k(&ranked_strings, &gold_strings, 5),
        recall_at_10: recall_at_k(&ranked_strings, &gold_strings, 10),
        mrr: reciprocal_rank(scored, |id| gold.contains(id)),
        ranked_len: ranked.len(),
    })
}

/// The spread of one metric over repeated observations on fixed inputs.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MetricSpread {
    /// Mean over the observations.
    pub mean: f64,
    /// Smallest observation.
    pub min: f64,
    /// Largest observation.
    pub max: f64,
    /// `max - min`: the width a later claim must clear to be a result.
    pub spread: f64,
    /// Number of observations.
    pub observations: usize,
}

/// Summarise repeated observations of one metric. `None` for an empty slice.
#[must_use]
pub fn metric_spread(values: &[f64]) -> Option<MetricSpread> {
    let (&first, rest) = values.split_first()?;
    let (min, max, sum) = rest
        .iter()
        .copied()
        .fold((first, first, first), |(min, max, sum), value| {
            (min.min(value), max.max(value), sum + value)
        });
    #[allow(clippy::cast_precision_loss)]
    let mean = sum / values.len() as f64;
    Some(MetricSpread {
        mean,
        min,
        max,
        spread: max - min,
        observations: values.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gold(ids: &[u128]) -> BTreeSet<u128> {
        ids.iter().copied().collect()
    }

    #[test]
    fn recall_counts_the_gold_items_inside_the_cut() {
        let metrics = lane_metrics(&[1, 2, 3, 4, 5, 6], &gold(&[3, 6]), 10).expect("scoreable");
        assert_eq!(metrics.recall_at_1, 0.0);
        assert_eq!(metrics.recall_at_5, 0.5);
        assert_eq!(metrics.recall_at_10, 1.0);
    }

    #[test]
    fn mrr_is_one_over_the_first_gold_rank() {
        let metrics = lane_metrics(&[9, 9, 4], &gold(&[4]), 10).expect("scoreable");
        assert!((metrics.mrr - 1.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn mrr_is_truncated_at_the_depth() {
        let ranked = [9, 9, 9, 9, 9, 4];
        assert_eq!(
            lane_metrics(&ranked, &gold(&[4]), 5)
                .expect("scoreable")
                .mrr,
            0.0
        );
        assert!(
            (lane_metrics(&ranked, &gold(&[4]), 10)
                .expect("scoreable")
                .mrr
                - 1.0 / 6.0)
                .abs()
                < 1e-12
        );
    }

    #[test]
    fn nothing_relevant_scores_zero() {
        let metrics = lane_metrics(&[1, 2], &gold(&[99]), 10).expect("scoreable");
        assert_eq!(metrics.recall_at_1, 0.0);
        assert_eq!(metrics.recall_at_5, 0.0);
        assert_eq!(metrics.recall_at_10, 0.0);
        assert_eq!(metrics.mrr, 0.0);
        assert_eq!(metrics.ranked_len, 2);
    }

    #[test]
    fn ranked_len_is_recorded() {
        assert_eq!(
            lane_metrics(&[1, 2, 3], &gold(&[1]), 10)
                .expect("scoreable")
                .ranked_len,
            3
        );
    }

    /// Recall over no relevant item is vacuously perfect, so an unscoreable
    /// question must not produce a figure at all.
    #[test]
    fn an_empty_gold_set_is_not_scoreable() {
        assert_eq!(lane_metrics(&[1, 2, 3], &BTreeSet::new(), 10), None);
    }

    #[test]
    fn spread_is_the_width_between_the_extremes() {
        assert_eq!(metric_spread(&[0.5, 0.5, 0.5]).expect("spread").spread, 0.0);
        let spread = metric_spread(&[0.4, 0.6]).expect("spread");
        assert_eq!(spread.mean, 0.5);
        assert_eq!(spread.min, 0.4);
        assert_eq!(spread.max, 0.6);
        assert!((spread.spread - 0.2).abs() < 1e-12);
        assert_eq!(spread.observations, 2);
    }

    #[test]
    fn an_empty_observation_set_has_no_spread() {
        assert_eq!(metric_spread(&[]), None);
    }
}
