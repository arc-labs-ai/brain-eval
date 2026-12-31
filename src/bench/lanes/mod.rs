//! The retrieval-only instrument's offline half.
//!
//! Ground truth is derived from LoCoMo's own evidence arrays, and per-lane
//! metrics are computed over ranked lists of memory ids. No answer is
//! synthesised and no judge is called anywhere in this module.

pub mod gold;
pub mod metrics;
pub mod runner;

pub use gold::{load_conversations, GoldQuestion, GoldSet, LanesConversation};
pub use metrics::{lane_metrics, metric_spread, LaneMetrics, MetricSpread};
pub use runner::{
    memories_by_text, run_lanes, LaneTrace, LanesConfig, LanesReport, QuestionObservation,
    ScoredList,
};
