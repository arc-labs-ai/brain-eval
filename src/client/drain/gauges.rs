//! The scheduler queue-depth gauge the barrier reads, and the workers whose
//! queue must be empty before a read sees a settled graph.

use crate::client::metrics::PrometheusMetrics;

/// Workers whose queue must be empty before a read sees a settled graph.
///
/// The write pipeline is: ENCODE acks, then the extractor builds the typed
/// graph, then statement embedding makes it matchable, then the derived-edge
/// workers link it. Anything else on the scheduler (decay, GC, snapshots) is
/// background housekeeping that never gates a read, so waiting on it would
/// only add dead time.
pub const DRAIN_WORKERS: [&str; 5] = [
    "extractor",
    "statement_embed",
    "auto_edge",
    "temporal_edge",
    "causal_edge",
];

/// Activity gauges shared by extraction, provider calls, and space writes.
pub const WRITE_ACTIVITY: [&str; 4] = [
    "brain_extraction_queue_depth",
    "brain_llm_calls_in_flight",
    "brain_derivation_prep_holds_in_flight",
    "brain_space_write_queue_depth_max",
];

/// Total queued work across the write-path workers, or `None` when the
/// server publishes no `brain_worker_pending_work` gauge at all.
///
/// The `None` case is the one that matters for safety. An absent family and
/// an empty queue are both "no samples", and conflating them would make the
/// barrier declare a settling pipeline flushed — every read would then race
/// the extractor and the benchmark would silently measure a half-built
/// graph. So absence is reported as absence, and the caller falls back to
/// the slower counter plateau rather than guessing.
#[must_use]
pub fn pending_write_work(m: &PrometheusMetrics) -> Option<f64> {
    let mut total: Option<f64> = None;
    for w in DRAIN_WORKERS {
        if let Some(v) = m.sum_where("brain_worker_pending_work", w) {
            *total.get_or_insert(0.0) += v;
        }
    }
    total
}

/// Per-worker queued work, for the workers whose series the scrape carries.
///
/// The total alone cannot say WHICH stage was still working, and that is the
/// question a give-up leaves open: `tier_ran_* = 419` on the LoCoMo runs in
/// `reports/` says every extraction tier completed, so the residue that held
/// those barriers open for the full cap was most likely the derived-edge
/// workers — a thing the artifacts cannot settle, because only the boolean
/// was recorded.
#[must_use]
pub fn pending_by_worker(m: &PrometheusMetrics) -> Vec<(&'static str, f64)> {
    DRAIN_WORKERS
        .iter()
        .filter_map(|w| m.sum_where("brain_worker_pending_work", w).map(|v| (*w, v)))
        .collect()
}

/// Workers with work still queued, rendered for a message or a log field.
pub fn busy_label(busy: &[(&'static str, f64)]) -> String {
    busy.iter()
        .map(|(w, v)| format!("{w} {v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod drain_barrier_tests {
    use super::{pending_write_work, DRAIN_WORKERS};
    use crate::client::metrics::PrometheusMetrics;

    fn metrics(body: &str) -> PrometheusMetrics {
        PrometheusMetrics::parse(body)
    }

    #[test]
    fn an_idle_pipeline_reports_zero_queued_work() {
        let text = DRAIN_WORKERS
            .iter()
            .map(|w| format!("brain_worker_pending_work{{shard=\"0\",worker=\"{w}\"}} 0\n"))
            .collect::<String>();
        assert_eq!(pending_write_work(&metrics(&text)), Some(0.0));
    }

    #[test]
    fn queued_work_on_any_write_worker_is_counted() {
        for w in DRAIN_WORKERS {
            let text = format!("brain_worker_pending_work{{shard=\"0\",worker=\"{w}\"}} 7\n");
            assert_eq!(
                pending_write_work(&metrics(&text)),
                Some(7.0),
                "{w} must gate the barrier"
            );
        }
    }

    #[test]
    fn an_absent_gauge_is_none_not_zero() {
        // The safety property. If absence collapsed to `Some(0.0)` the
        // barrier would declare a settling pipeline flushed and every read
        // in the benchmark would race the extractor — the measurement would
        // silently be of a half-built graph.
        let text = "brain_extractor_items_written_total{shard=\"0\"} 58\n";
        assert_eq!(pending_write_work(&metrics(text)), None);
    }

    #[test]
    fn housekeeping_workers_do_not_gate_the_barrier() {
        // decay / GC / snapshots run forever on their own cadence; waiting
        // for them would mean waiting for a queue that is never reliably
        // empty, which is how a barrier turns into a timeout.
        let text = "brain_worker_pending_work{shard=\"0\",worker=\"decay\"} 500\n\
                    brain_worker_pending_work{shard=\"0\",worker=\"snapshot\"} 12\n";
        assert_eq!(
            pending_write_work(&metrics(text)),
            None,
            "only write-path workers may gate a read"
        );
    }

    /// Which worker is behind is the question a give-up leaves open, so the
    /// breakdown must survive the summing the total does.
    #[test]
    fn queued_work_is_also_reported_per_worker() {
        let text = "brain_worker_pending_work{shard=\"0\",worker=\"extractor\"} 0\n\
                    brain_worker_pending_work{shard=\"0\",worker=\"causal_edge\"} 412\n";
        assert_eq!(
            super::pending_by_worker(&metrics(text)),
            vec![("extractor", 0.0), ("causal_edge", 412.0)]
        );
        assert_eq!(pending_write_work(&metrics(text)), Some(412.0));
    }

    #[test]
    fn queued_work_sums_across_shards() {
        let text = "brain_worker_pending_work{shard=\"0\",worker=\"extractor\"} 3\n\
                    brain_worker_pending_work{shard=\"1\",worker=\"extractor\"} 4\n";
        assert_eq!(pending_write_work(&metrics(text)), Some(7.0));
    }
}
