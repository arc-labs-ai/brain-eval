//! Scoring layer — judges, metric shapes, and aggregation.
//!
//! - [`judge`]          — heuristic answer judge (always available).
//! - [`judge_prompt`]   — pinned judge prompts and version.
//! - `llm_judge`         — LLM-as-judge (behind the `live-llm` feature).
//! - [`meta_judge`]      — meta-evaluation of a judge against a gold set.
//! - [`metrics`]         — aggregate `EvalMetrics` + `compute_full_metrics`.
//! - [`context_recall`]  — answer-supporting context recall (headline).
//! - [`evidence`]        — where a question's cited evidence ranked in recall.
//! - [`retrieval`]       — rank-sensitive retrieval quality: NDCG@K, MRR.
//! - [`latency`]         — `LatencyStats` + percentile computation.
//! - [`stats`]           — bootstrap CIs + run-to-run noise-band regression.

pub mod context_recall;
pub mod evidence;
pub mod judge;
pub mod judge_prompt;
pub mod latency;
#[cfg(feature = "live-llm")]
pub mod llm_judge;
pub mod meta_judge;
pub mod metrics;
pub mod retrieval;
pub mod stats;

pub use context_recall::{compute_context_recall, ContextRecallStats};
pub use evidence::{EvidenceRanks, TurnMemories};
pub use judge::judge_answer_heuristic;
pub use latency::{compute_latency_stats, LatencyStats};
pub use meta_judge::{disagreement_rate, meta_evaluate, JudgeMetaReport, LabeledVerdict};
pub use metrics::{
    compute_full_metrics, ConversationWriteCounts, DimensionMetrics, EvalMetrics, TokenStats,
    WriteQualityMetrics,
};
pub use retrieval::{ndcg_at_k, recall_at_k, RetrievalStats};
pub use stats::{
    aggregate_stage_latency, bootstrap_ci, bootstrap_ci_seeded, metric_stability, noise_band,
    regressed, ConfidenceInterval, MetricStability, NoiseBand, SpreadBasis, StabilityReport,
    StabilityVerdict, StageLatencySample, StageLatencyStats, BAND_Z, MIN_BAND_REPETITIONS,
};
