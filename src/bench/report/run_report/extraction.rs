//! Server-side extraction health, scraped from the extractor metrics.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::client::metrics::PrometheusMetrics;

/// Server-side extraction health, scraped from the extractor metrics.
///
/// The tier / drop counters are cumulative and server-wide: exact for a
/// fresh single-conversation run, a coarse upper bound across many
/// conversations in one process. Computed from a single `/metrics` scrape.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExtractionHealth {
    /// Memories the pattern tier ran on.
    pub tier_ran_pattern: u64,
    /// Memories the classifier tier ran on.
    pub tier_ran_classifier: u64,
    /// Memories the LLM tier ran on.
    pub tier_ran_llm: u64,
    /// Tier runs that failed (any tier).
    pub tier_failed: u64,
    /// Candidates dropped: the sum of three unrelated families —
    /// `apply_dropped_total` (an extracted item the apply pass refused to
    /// persist, keyed by `reason`), `drops_total` (a memory shed at
    /// encode-side enqueue because the extractor channel was full), and
    /// `schema_filtered_total`.
    ///
    /// The third term is **always zero today**: the server defines
    /// `inc_schema_filtered` but calls it from nothing but its own tests, so
    /// no production path increments it. It stays in the sum so that wiring it
    /// up server-side starts counting without a change here, and is named
    /// explicitly because the previous one-line doc read as though all three
    /// contributed.
    ///
    /// A non-zero `dropped` beside `tier_failed: 0` is not a contradiction:
    /// a drop is downstream of the tiers. All three tiers ran clean and
    /// emitted candidates, and the apply pass then refused some of them. It
    /// is a filter decision, not a failure — which is why [`Self::dropped_by_reason`]
    /// matters more than this total.
    pub dropped: u64,
    /// `apply_dropped_total` broken out by the server's `reason` label.
    ///
    /// The scalar above cannot distinguish a corpus the schema rejects from
    /// one a new normalisation rule prunes. Two July 2026 runs of the same
    /// 419-turn conversation reported 15 and 65 dropped, and establishing
    /// that the difference was a new clause-object gate (not
    /// nondeterminism, not a cumulative counter) took a forensic
    /// reconstruction from the stored graph rows. The reasons were on the
    /// metric the whole time and the scrape discarded them.
    ///
    /// Empty when the family is absent.
    #[serde(default)]
    pub dropped_by_reason: BTreeMap<String, u64>,
    /// Entity rows persisted.
    pub entities: u64,
    /// Statement rows persisted.
    pub statements: u64,
    /// Relation rows persisted.
    pub relations: u64,
}

impl ExtractionHealth {
    const TIER_RUNS: &'static str = "brain_extractor_tier_runs_total";
    const ITEMS_WRITTEN: &'static str = "brain_extractor_items_written_total";

    /// Compute health from a parsed `/metrics` scrape. The single shared
    /// helper both the dataset runner and the staged probe read from, so a
    /// change to which counters count "health" lives in one place.
    #[must_use]
    pub fn from_metrics(m: &PrometheusMetrics) -> Self {
        let ran = |tier: &str| {
            m.sum_where(Self::TIER_RUNS, &format!("tier=\"{tier}\",status=\"ran\""))
                .unwrap_or(0.0) as u64
        };
        let item = |kind: &str| {
            m.sum_where(Self::ITEMS_WRITTEN, &format!("item_kind=\"{kind}\""))
                .unwrap_or(0.0) as u64
        };
        let tier_failed = m
            .sum_where(Self::TIER_RUNS, "status=\"failed\"")
            .unwrap_or(0.0) as u64;
        let dropped = (m.sum("brain_extractor_apply_dropped_total").unwrap_or(0.0)
            + m.sum("brain_extractor_drops_total").unwrap_or(0.0)
            + m.sum("brain_extractor_schema_filtered_total")
                .unwrap_or(0.0)) as u64;
        // Keep the `reason` label the scalar above collapses. Only the
        // apply-dropped family carries one; the other two terms are a single
        // unlabeled line each, so there is nothing to break out for them.
        let dropped_by_reason = m
            .sum_by_label("brain_extractor_apply_dropped_total", "reason")
            .into_iter()
            .map(|(reason, count)| (reason, count as u64))
            .collect();
        Self {
            dropped_by_reason,
            tier_ran_pattern: ran("pattern"),
            tier_ran_classifier: ran("classifier"),
            tier_ran_llm: ran("llm"),
            tier_failed,
            dropped,
            entities: item("entity"),
            statements: item("statement"),
            relations: item("relation"),
        }
    }

    /// The one-line health tag the staged probe appends to a WRITE row.
    #[must_use]
    pub fn health_tag(&self) -> String {
        format!(
            " | tiers ran pattern={} classifier={} llm={}; failed={} | dropped={}",
            self.tier_ran_pattern,
            self.tier_ran_classifier,
            self.tier_ran_llm,
            self.tier_failed,
            self.dropped,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{ExtractionHealth, PrometheusMetrics};

    #[test]
    fn extraction_health_reads_labeled_counters() {
        let text = "\
brain_extractor_tier_runs_total{shard=\"0\",tier=\"pattern\",status=\"ran\"} 4
brain_extractor_tier_runs_total{shard=\"0\",tier=\"classifier\",status=\"ran\"} 2
brain_extractor_tier_runs_total{shard=\"0\",tier=\"llm\",status=\"ran\"} 3
brain_extractor_tier_runs_total{shard=\"0\",tier=\"llm\",status=\"failed\"} 1
brain_extractor_apply_dropped_total{shard=\"0\",reason=\"subject_unresolved\"} 2
brain_extractor_items_written_total{shard=\"0\",item_kind=\"entity\"} 7
brain_extractor_items_written_total{shard=\"0\",item_kind=\"statement\"} 5
brain_extractor_items_written_total{shard=\"0\",item_kind=\"relation\"} 1
";
        let m = PrometheusMetrics::parse(text);
        let h = ExtractionHealth::from_metrics(&m);
        assert_eq!(h.tier_ran_pattern, 4);
        assert_eq!(h.tier_ran_classifier, 2);
        assert_eq!(h.tier_ran_llm, 3);
        assert_eq!(h.tier_failed, 1);
        assert_eq!(h.dropped, 2);
        assert_eq!(h.entities, 7);
        assert_eq!(h.statements, 5);
        assert_eq!(h.relations, 1);
    }
}
