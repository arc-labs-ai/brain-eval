//! The control-arm score brackets: one aggregate per retrieval arm, and the
//! floor / measured / ceiling presentation per capability axis.

use serde::{Deserialize, Serialize};

use crate::bench::config::EvalArm;
use crate::bench::score::metrics::EvalMetrics;

/// Aggregate score and per-capability brackets for one retrieval arm.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmReport {
    /// Arm identity (`measured`, `none`, `oracle`, or `shuffled`).
    pub arm: EvalArm,
    /// The ordinary aggregate metrics for this arm.
    pub metrics: EvalMetrics,
    /// Per-capability floor/measured/ceiling presentation data.
    #[serde(default)]
    pub brackets: Vec<CapabilityBracket>,
}

impl ArmReport {
    /// The measured headline when available, otherwise the first configured arm.
    /// An empty arm list uses the direct question aggregate.
    pub fn headline(arms: &[Self]) -> Option<&Self> {
        arms.iter()
            .find(|arm| arm.arm == EvalArm::Measured)
            .or_else(|| arms.first())
    }

    /// Record the completed floor/measured/ceiling observations for this arm.
    pub fn record_capability_brackets(&mut self, brackets: Vec<CapabilityBracket>) {
        self.brackets = brackets;
    }
}

/// The score bracket for one capability axis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapabilityBracket {
    /// Which of the seven memory axes this bracket describes.
    pub capability: crate::bench::capability::Capability,
    /// The metric used for all values in this bracket.
    pub metric: Option<CapabilityBracketMetric>,
    /// The no-memory score: what the run achieves when retrieval returns nothing, and thus the dataset-contamination reading. `None` when that arm did not run or the metric was unavailable; it must never be treated as zero.
    pub floor: Option<f64>,
    /// The real score from live retrieval.
    pub measured: Option<f64>,
    /// The oracle-arm score, where retrieval is handed the gold evidence; it bounds what better retrieval could ever buy on this axis. `None` when that arm did not run.
    pub ceiling: Option<f64>,
    /// Where `measured` sits between `floor` and `ceiling`, as a fraction. `None` when either bound is missing because the fraction is undefined without both.
    pub position: Option<f64>,
    /// Whether the measured score failed to clear the no-memory floor, meaning memory contributed nothing on this axis. This is the report's most important single signal.
    pub at_or_below_floor: bool,
}

/// Metric used to compare the control arms on a capability axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityBracketMetric {
    /// Accuracy from judged answers.
    Accuracy,
    /// Lexical retrieval Recall@1 from the ranked memories.
    RetrievalRecallAt1,
}

/// Whether the measured score has failed to clear the no-memory floor.
#[must_use]
pub const fn measured_at_or_below_floor(measured: f64, floor: f64) -> bool {
    measured <= floor
}

#[cfg(test)]
mod bracket_tests {
    use super::measured_at_or_below_floor;

    #[test]
    fn measured_at_or_below_floor_is_flagged() {
        assert!(measured_at_or_below_floor(0.4, 0.4));
        assert!(measured_at_or_below_floor(0.2, 0.4));
        assert!(!measured_at_or_below_floor(0.5, 0.4));
    }
}

#[cfg(test)]
mod headline_tests {
    use super::*;
    use crate::bench::score::metrics::compute_full_metrics;
    fn arm(arm: EvalArm) -> ArmReport {
        ArmReport {
            arm,
            metrics: compute_full_metrics(&[], &[]),
            brackets: Vec::new(),
        }
    }
    #[test]
    fn measured_precedes_fallback_and_empty_uses_direct_metrics() {
        assert_eq!(
            ArmReport::headline(&[arm(EvalArm::Oracle), arm(EvalArm::Measured)])
                .unwrap()
                .arm,
            EvalArm::Measured
        );
        assert_eq!(
            ArmReport::headline(&[arm(EvalArm::Oracle), arm(EvalArm::None)])
                .unwrap()
                .arm,
            EvalArm::Oracle
        );
        assert!(ArmReport::headline(&[]).is_none());
    }
}
