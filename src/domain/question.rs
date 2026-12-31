//! The evaluation dimension a question targets.

use serde::{Deserialize, Serialize};

/// Evaluation dimension — used to break down accuracy by question
/// kind. The variants cover the common dimensions across LongMemEval,
/// LoCoMo, DMR, and BEAM; benchmarks map their per-question type tags
/// onto one of these.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuestionType {
    /// Recall of a single fact stated once in a single session.
    SingleHop,
    /// Synthesis across multiple sessions or turns.
    MultiHop,
    /// Time-aware queries ("what did I say last week?").
    Temporal,
    /// Returning the latest value after an update ("I moved to Berlin").
    KnowledgeUpdate,
    /// Correctly refusing when information was never mentioned.
    Abstention,
    /// Preference recall (likes / dislikes / favorites).
    Preference,
    /// Applying a remembered rule or workflow to a concrete case.
    ContextExecution,
    /// Adversarial / unanswerable (LoCoMo category 5).
    Adversarial,
    /// Catch-all for benchmark types that don't map cleanly.
    Other,
}

impl QuestionType {
    /// Lower-case stable tag used in JSON output and report tables.
    #[must_use]
    pub fn tag(self) -> &'static str {
        match self {
            Self::SingleHop => "single_hop",
            Self::MultiHop => "multi_hop",
            Self::Temporal => "temporal",
            Self::KnowledgeUpdate => "knowledge_update",
            Self::Abstention => "abstention",
            Self::Preference => "preference",
            Self::ContextExecution => "context_execution",
            Self::Adversarial => "adversarial",
            Self::Other => "other",
        }
    }
}
