//! Memory capabilities measured by the benchmark taxonomy.

use serde::{Deserialize, Serialize};

use crate::bench::core::instance::QuestionType;

/// A stable capability axis for comparing distinct memory-system abilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    /// Measures recall of facts, attributes, sources, and entities.
    FactRecall,
    /// Measures inference across evidence fragments and relation chains.
    CompositionalInference,
    /// Measures reasoning over dates, intervals, ordering, and trajectory changes.
    TemporalReasoning,
    /// Measures updates, conflict resolution, deletion, and forgetting.
    MemoryGovernance,
    /// Measures preferences, background, and long-run individual context.
    Personalization,
    /// Measures rule and workflow following plus format constraints.
    /// Measures applying remembered rules, workflows, and format constraints.
    ContextExecution,
    /// Measures abstention when evidence is absent and minimal disclosure.
    SafetyPrivacy,
}

impl Capability {
    /// Stable identifier used by machine-readable reports.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::FactRecall => "fact_recall",
            Self::CompositionalInference => "compositional_inference",
            Self::TemporalReasoning => "temporal_reasoning",
            Self::MemoryGovernance => "memory_governance",
            Self::Personalization => "personalization",
            Self::ContextExecution => "context_execution",
            Self::SafetyPrivacy => "safety_privacy",
        }
    }

    /// Human-readable label used by the text report.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::FactRecall => "Fact recall",
            Self::CompositionalInference => "Compositional inference",
            Self::TemporalReasoning => "Temporal reasoning",
            Self::MemoryGovernance => "Memory governance",
            Self::Personalization => "Personalization",
            Self::ContextExecution => "Context execution",
            Self::SafetyPrivacy => "Safety / privacy",
        }
    }

    /// Every report uses this order, including axes absent from a dataset.
    pub const ALL: [Self; 7] = [
        Self::FactRecall,
        Self::CompositionalInference,
        Self::TemporalReasoning,
        Self::MemoryGovernance,
        Self::Personalization,
        Self::ContextExecution,
        Self::SafetyPrivacy,
    ];
}

impl From<QuestionType> for Capability {
    fn from(question_type: QuestionType) -> Self {
        match question_type {
            QuestionType::SingleHop | QuestionType::Other => Self::FactRecall,
            QuestionType::MultiHop => Self::CompositionalInference,
            QuestionType::Temporal => Self::TemporalReasoning,
            QuestionType::KnowledgeUpdate => Self::MemoryGovernance,
            QuestionType::Preference => Self::Personalization,
            QuestionType::ContextExecution => Self::ContextExecution,
            QuestionType::Abstention | QuestionType::Adversarial => Self::SafetyPrivacy,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn question_types_map_to_capabilities() {
        assert_eq!(
            Capability::from(QuestionType::SingleHop),
            Capability::FactRecall
        );
        assert_eq!(
            Capability::from(QuestionType::MultiHop),
            Capability::CompositionalInference
        );
        assert_eq!(
            Capability::from(QuestionType::Temporal),
            Capability::TemporalReasoning
        );
        assert_eq!(
            Capability::from(QuestionType::KnowledgeUpdate),
            Capability::MemoryGovernance
        );
        assert_eq!(
            Capability::from(QuestionType::Preference),
            Capability::Personalization
        );
        assert_eq!(
            Capability::from(QuestionType::ContextExecution),
            Capability::ContextExecution
        );
        assert_eq!(
            Capability::from(QuestionType::Abstention),
            Capability::SafetyPrivacy
        );
        assert_eq!(
            Capability::from(QuestionType::Adversarial),
            Capability::SafetyPrivacy
        );
        assert_eq!(
            Capability::from(QuestionType::Other),
            Capability::FactRecall
        );
    }

    #[test]
    fn ids_and_order_are_stable() {
        let ids: Vec<_> = Capability::ALL.into_iter().map(Capability::id).collect();
        assert_eq!(
            ids,
            vec![
                "fact_recall",
                "compositional_inference",
                "temporal_reasoning",
                "memory_governance",
                "personalization",
                "context_execution",
                "safety_privacy",
            ]
        );
    }
}
