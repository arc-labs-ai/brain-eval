//! Performance & scale pillar.
//!
//! Drives a load through a running `brain-server` over the SDK and
//! measures the per-verb latency distribution, checking it against the
//! warm-shard targets the substrate commits to.
//!
//! Pipeline:
//! 1. [`LoadGenerator`] ingests N synthetic, structured memories.
//! 2. Latency probes time M individual ENCODE / RECALL ops → p50/p99.
//! 3. [`ScaleReport`] collects everything with a pass/fail per metric.
//!
//! Sustained throughput is **not** measured here. A sequential probe can
//! only ever report `1 / mean_latency`, which restates the latency it
//! already reports and cannot observe group commit at all; the achievable
//! ops/s per shard comes from the concurrent probe in
//! [`throughput`].
//!
//! The absolute numbers are only meaningful on quiet reference hardware;
//! under an emulated dev container they're a smoke signal (the harness,
//! the math, and the report shape are what's exercised). The acceptance
//! orchestrator decides whether a threshold miss is fatal.

use std::time::Instant;

use brain_db_sdk::{BrainClient, EncodeBuilder, RecallBuilder};

use crate::client::harness::HarnessError;

pub mod recall;
mod targets;
pub mod throughput;
pub use recall::{no_regression, run_recall_quality, RecallQualityReport, RecallTargets};
pub use targets::{Targets, VerbTarget};
pub use throughput::{
    run_concurrent_throughput, ConcurrentConfig, ConcurrentReport, TputVerb, VerbThroughput,
};

/// What to run.
#[derive(Debug, Clone)]
pub struct ScaleConfig {
    /// Number of memories to ingest before probing.
    pub ingest_n: usize,
    /// Number of individual ops to time per latency probe.
    pub probe_n: usize,
    /// `top_k` for RECALL probes.
    pub top_k: u32,
}

impl Default for ScaleConfig {
    fn default() -> Self {
        Self {
            ingest_n: 1_000,
            probe_n: 200,
            top_k: 10,
        }
    }
}

/// Latency outcome for one verb, in milliseconds, against its target.
#[derive(Debug, Clone)]
pub struct LatencyResult {
    /// The verb measured (`encode` / `recall`).
    pub verb: &'static str,
    /// Number of timed samples.
    pub samples: usize,
    /// Measured median latency.
    pub p50_ms: f64,
    /// Measured 99th-percentile latency.
    pub p99_ms: f64,
    /// Target median budget.
    pub target_p50_ms: f64,
    /// Target 99th-percentile budget.
    pub target_p99_ms: f64,
}

impl LatencyResult {
    /// True iff both p50 and p99 met their targets.
    #[must_use]
    pub fn pass(&self) -> bool {
        self.p50_ms <= self.target_p50_ms && self.p99_ms <= self.target_p99_ms
    }
}

/// The full result of a scale run.
#[derive(Debug, Clone)]
pub struct ScaleReport {
    /// Memories successfully ingested before probing.
    pub ingested: usize,
    /// Per-verb latency results.
    pub latency: Vec<LatencyResult>,
}

impl ScaleReport {
    /// True iff every latency metric met its target.
    #[must_use]
    pub fn all_pass(&self) -> bool {
        self.latency.iter().all(LatencyResult::pass)
    }

    /// Human-readable summary.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "=== scale report — {} memories ingested ===\n",
            self.ingested
        ));
        s.push_str("latency (ms):\n");
        for l in &self.latency {
            s.push_str(&format!(
                "  {:<8} p50 {:>8.3} (≤ {:>6.1})  p99 {:>8.3} (≤ {:>6.1})  [{}]  n={}\n",
                l.verb,
                l.p50_ms,
                l.target_p50_ms,
                l.p99_ms,
                l.target_p99_ms,
                verdict(l.pass()),
                l.samples,
            ));
        }
        s.push_str(&format!("overall: {}\n", verdict(self.all_pass())));
        s
    }
}

fn verdict(pass: bool) -> &'static str {
    if pass {
        "PASS"
    } else {
        "FAIL"
    }
}

/// Generate N deterministic, structured memory strings. Structured (not
/// random) so recall has real signal and runs are reproducible.
pub struct LoadGenerator;

impl LoadGenerator {
    /// The i-th synthetic memory.
    #[must_use]
    pub fn memory(i: usize) -> String {
        const TOPICS: &[&str] = &[
            "billing", "search", "auth", "ingest", "planner", "indexer", "embedder", "gateway",
        ];
        const FEATURES: &[&str] = &[
            "rate limiting",
            "fuzzy matching",
            "token rotation",
            "batch upserts",
            "cost caps",
            "warm caches",
        ];
        const MONTHS: &[&str] = &[
            "January",
            "March",
            "June",
            "September",
            "November",
            "December",
        ];
        let topic = TOPICS[i % TOPICS.len()];
        let feature = FEATURES[(i / TOPICS.len()) % FEATURES.len()];
        let month = MONTHS[(i / (TOPICS.len() * FEATURES.len())) % MONTHS.len()];
        format!("Fact {i}: the {topic} team shipped {feature} in {month}.")
    }

    /// A cue that should match the i-th memory.
    #[must_use]
    pub fn cue(i: usize) -> String {
        const TOPICS: &[&str] = &[
            "billing", "search", "auth", "ingest", "planner", "indexer", "embedder", "gateway",
        ];
        const FEATURES: &[&str] = &[
            "rate limiting",
            "fuzzy matching",
            "token rotation",
            "batch upserts",
            "cost caps",
            "warm caches",
        ];
        let topic = TOPICS[i % TOPICS.len()];
        let feature = FEATURES[(i / TOPICS.len()) % FEATURES.len()];
        format!("what did the {topic} team ship about {feature}")
    }
}

/// Ingest `cfg.ingest_n` memories, then probe ENCODE + RECALL latency
/// against `targets`. The client must already be connected.
pub async fn run_scale(
    client: &BrainClient,
    cfg: &ScaleConfig,
    targets: &Targets,
) -> Result<ScaleReport, HarnessError> {
    // --- ingest -------------------------------------------------------
    let mut ingested = 0usize;
    for i in 0..cfg.ingest_n {
        let req = EncodeBuilder::new(LoadGenerator::memory(i).as_str()).build();
        client.encode(&req).await?;
        ingested += 1;
    }

    // --- ENCODE latency ----------------------------------------------
    let mut encode_ms = Vec::with_capacity(cfg.probe_n);
    for i in 0..cfg.probe_n {
        // Fresh content per probe so we time a real write, not a dedup hit.
        let text = format!(
            "probe encode {i}: {}",
            LoadGenerator::memory(cfg.ingest_n + i)
        );
        let req = EncodeBuilder::new(text.as_str()).build();
        let start = Instant::now();
        client.encode(&req).await?;
        encode_ms.push(ms(start));
    }

    // --- RECALL latency ----------------------------------------------
    let mut recall_ms = Vec::with_capacity(cfg.probe_n);
    for i in 0..cfg.probe_n {
        let req = RecallBuilder::new(LoadGenerator::cue(i).as_str())
            .max_results(cfg.top_k)
            .include_text(false)
            .build();
        let start = Instant::now();
        client.recall(&req).await?;
        recall_ms.push(ms(start));
    }

    Ok(ScaleReport {
        ingested,
        latency: vec![
            latency("encode", &mut encode_ms, &targets.encode),
            latency("recall", &mut recall_ms, &targets.recall),
        ],
    })
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

/// Nearest-rank percentile over a slice (sorts in place).
fn percentile(samples: &mut [f64], q: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = (((samples.len() as f64) * q).ceil() as usize)
        .saturating_sub(1)
        .min(samples.len() - 1);
    samples[idx]
}

fn latency(verb: &'static str, samples: &mut [f64], target: &VerbTarget) -> LatencyResult {
    LatencyResult {
        verb,
        samples: samples.len(),
        p50_ms: percentile(samples, 0.50),
        p99_ms: percentile(samples, 0.99),
        target_p50_ms: target.p50_ms,
        target_p99_ms: target.p99_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_nearest_rank() {
        let mut v: Vec<f64> = (1..=100).map(|x| x as f64).collect();
        assert_eq!(percentile(&mut v, 0.50), 50.0);
        assert_eq!(percentile(&mut v, 0.99), 99.0);
        assert_eq!(percentile(&mut v.clone(), 1.0), 100.0);
    }

    #[test]
    fn percentile_empty_is_zero() {
        let mut v: Vec<f64> = vec![];
        assert_eq!(percentile(&mut v, 0.5), 0.0);
    }

    #[test]
    fn latency_pass_requires_both_p50_and_p99() {
        let t = VerbTarget {
            p50_ms: 10.0,
            p99_ms: 50.0,
        };
        let mut ok = vec![1.0, 2.0, 3.0];
        let r = latency("recall", &mut ok, &t);
        assert!(r.pass());

        let mut slow = vec![100.0; 10];
        let r2 = latency("recall", &mut slow, &t);
        assert!(!r2.pass());
    }

    #[test]
    fn generator_is_deterministic_and_structured() {
        assert_eq!(LoadGenerator::memory(0), LoadGenerator::memory(0));
        assert!(LoadGenerator::memory(0).contains("billing"));
        assert!(LoadGenerator::cue(0).contains("billing"));
    }

    /// The scale report gates latency only. A sequential ops/s figure is
    /// `1 / mean_latency` by construction — it restates the latency already
    /// reported and cannot observe group commit — so the sustained-ops/s
    /// number belongs to the concurrent probe and must not reappear here
    /// under a second, disagreeing floor.
    #[test]
    fn report_text_gates_latency_only() {
        let mut encode = vec![1.0, 2.0, 3.0];
        let mut recall = vec![1.0, 2.0, 3.0];
        let targets = Targets::default();
        let report = ScaleReport {
            ingested: 200,
            latency: vec![
                latency("encode", &mut encode, &targets.encode),
                latency("recall", &mut recall, &targets.recall),
            ],
        };
        let text = report.to_text();
        assert!(text.contains("latency (ms):"), "{text}");
        assert!(
            !text.contains("ops/s"),
            "the sequential probe must not report a throughput floor:\n{text}"
        );
        assert!(report.all_pass());
    }
}
