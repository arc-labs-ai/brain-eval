use serde::{Deserialize, Serialize};

/// An independent serial RECALL pass over deterministic dataset positions.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct LatencyPass {
    concurrency: usize,
    accuracy_read_concurrency: usize,
    samples: Vec<LatencySample>,
    p50_ms: Option<u64>,
    p95_ms: Option<u64>,
    p99_ms: Option<u64>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct LatencySample {
    question_id: String,
    recall_ms: Option<u64>,
}

impl LatencyPass {
    /// Record the accuracy pass concurrency alongside the serial observations.
    pub fn new(accuracy_read_concurrency: usize) -> Self {
        Self {
            concurrency: 1,
            accuracy_read_concurrency,
            samples: Vec::new(),
            p50_ms: None,
            p95_ms: None,
            p99_ms: None,
        }
    }

    /// Record a successful or failed serial recall.
    pub fn record(&mut self, question_id: String, recall_ms: Option<u64>) {
        self.samples.push(LatencySample {
            question_id,
            recall_ms,
        });
    }

    /// Finalize percentiles from successful serial measurements.
    pub fn summarize(mut self) -> Self {
        let mut samples = self
            .samples
            .iter()
            .filter_map(|sample| sample.recall_ms)
            .collect::<Vec<_>>();
        samples.sort_unstable();
        let percentile = |percent: usize| {
            let rank = samples
                .len()
                .saturating_mul(percent)
                .div_ceil(100)
                .saturating_sub(1);
            samples.get(rank).copied()
        };
        self.p50_ms = percentile(50);
        self.p95_ms = percentile(95);
        self.p99_ms = percentile(99);
        self
    }
}

/// Select evenly spaced input ordinals without depending on completion order.
pub fn sample_questions(questions: usize, samples: usize) -> impl Iterator<Item = usize> {
    let samples = samples.min(questions);
    (0..samples)
        .map(move |sample| ((sample as u128 * questions as u128) / samples as u128) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_sampling_spans_the_dataset_and_handles_empty_selection() {
        assert_eq!(sample_questions(9, 3).collect::<Vec<_>>(), [0, 3, 6]);
        assert_eq!(sample_questions(2, 20).collect::<Vec<_>>(), [0, 1]);
        assert_eq!(sample_questions(0, 20).count(), 0);
        assert_eq!(sample_questions(9, 0).count(), 0);
    }
}
