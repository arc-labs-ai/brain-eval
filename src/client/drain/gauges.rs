//! The scheduler queue-depth gauge the barrier reads, and the workers whose
//! queue must be empty before a read sees a settled graph.

use crate::client::metrics::PrometheusMetrics;

const PENDING_WORK: &str = "brain_worker_pending_work";

/// ENCODE enqueues extraction, auto, temporal, and causal edges, and space
/// links on these workers. Other scheduler workers handle housekeeping such as
/// decay, garbage collection, snapshots, and reclamation. Their work never
/// gates a read, so the barrier does not wait on them.
pub const DRAIN_WORKERS: [&str; 5] = [
    "extractor",
    "auto_edge",
    "temporal_edge",
    "causal_edge",
    "space_link",
];

/// A write-path worker without a queue-depth sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissingWorker {
    worker: &'static str,
}

impl MissingWorker {
    /// The worker the gauge carried no sample for.
    #[must_use]
    pub fn worker(&self) -> &'static str {
        self.worker
    }
}

impl std::fmt::Display for MissingWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the queue-depth gauge carries no sample for write-path worker `{}`",
            self.worker
        )
    }
}

impl std::error::Error for MissingWorker {}

/// Total queued work across the write-path workers.
///
/// An absent gauge family yields `Ok(None)`. The caller falls back to the
/// counter plateau so an absent gauge cannot mark a settling pipeline flushed.
///
/// # Errors
///
/// Returns the first expected worker without a sample when the gauge is present.
pub fn pending_write_work(m: &PrometheusMetrics) -> Result<Option<f64>, MissingWorker> {
    if m.sum(PENDING_WORK).is_none() {
        return Ok(None);
    }

    let by_worker = m.sum_by_label(PENDING_WORK, "worker");
    let mut total = 0.0;
    for worker in DRAIN_WORKERS {
        total += by_worker.get(worker).ok_or(MissingWorker { worker })?;
    }
    Ok(Some(total))
}

/// Per-worker queued work for the write-path workers present in the scrape.
#[must_use]
pub fn pending_by_worker(m: &PrometheusMetrics) -> Vec<(&'static str, f64)> {
    let by_worker = m.sum_by_label(PENDING_WORK, "worker");
    DRAIN_WORKERS
        .into_iter()
        .filter_map(|worker| by_worker.get(worker).map(|&value| (worker, value)))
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

    fn worker_samples(mut depth: impl FnMut(&str) -> Option<u32>) -> String {
        DRAIN_WORKERS
            .into_iter()
            .filter_map(|worker| {
                depth(worker).map(|value| {
                    format!(
                        "brain_worker_pending_work{{shard=\"0\",worker=\"{worker}\"}} {value}\n"
                    )
                })
            })
            .collect()
    }

    #[test]
    fn missing_expected_worker_is_an_error() {
        let omitted = "space_link";
        let mut text = worker_samples(|worker| (worker != omitted).then_some(0));
        text.push_str("brain_worker_pending_work{other_worker=\"space_link\"} 0\n");
        text.push_str("brain_worker_pending_work{worker=\"space_link_extra\"} 0\n");
        let error = pending_write_work(&PrometheusMetrics::parse(&text)).unwrap_err();
        assert_eq!(error.worker(), omitted);
        assert!(error.to_string().contains(omitted));
    }

    #[test]
    fn all_present_and_zero_is_settled() {
        let text = worker_samples(|_| Some(0));
        assert_eq!(
            pending_write_work(&PrometheusMetrics::parse(&text)),
            Ok(Some(0.0))
        );
    }

    #[test]
    fn absent_family_is_none() {
        let text = "brain_extractor_items_written_total{shard=\"0\"} 58\n";
        assert_eq!(
            pending_write_work(&PrometheusMetrics::parse(text)),
            Ok(None)
        );
    }

    #[test]
    fn queued_work_on_any_write_worker_is_counted() {
        for worker in DRAIN_WORKERS {
            let text = worker_samples(|name| Some(if name == worker { 7 } else { 0 }));
            assert_eq!(
                pending_write_work(&PrometheusMetrics::parse(&text)),
                Ok(Some(7.0)),
                "{worker} must gate the barrier"
            );
        }
    }

    #[test]
    fn housekeeping_workers_do_not_gate_the_barrier() {
        let mut text = worker_samples(|_| Some(0));
        text.push_str("brain_worker_pending_work{shard=\"0\",worker=\"decay\"} 500\n");
        text.push_str("brain_worker_pending_work{shard=\"0\",worker=\"snapshot\"} 12\n");
        assert_eq!(
            pending_write_work(&PrometheusMetrics::parse(&text)),
            Ok(Some(0.0))
        );
    }

    #[test]
    fn queued_work_is_also_reported_per_worker() {
        let text = worker_samples(|name| Some(if name == "causal_edge" { 412 } else { 0 }));
        assert_eq!(
            super::pending_by_worker(&PrometheusMetrics::parse(&text)),
            vec![
                ("extractor", 0.0),
                ("auto_edge", 0.0),
                ("temporal_edge", 0.0),
                ("causal_edge", 412.0),
                ("space_link", 0.0),
            ]
        );
    }

    #[test]
    fn queued_work_sums_across_shards() {
        let mut text = worker_samples(|name| Some(if name == "extractor" { 3 } else { 0 }));
        text.push_str("brain_worker_pending_work{shard=\"1\",worker=\"extractor\"} 4\n");
        assert_eq!(
            pending_write_work(&PrometheusMetrics::parse(&text)),
            Ok(Some(7.0))
        );
    }
}
