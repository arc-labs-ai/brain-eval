//! Which stage a non-correct answer was lost at, per question and rolled up.

use serde::{Deserialize, Serialize};

use super::read::QuestionRecord;

/// The stage a non-correct answer was lost at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailStage {
    /// Candidates were retrieved and the router answered, but the support
    /// judge found the gold was NOT in the retrieved context.
    RetrievalMissedGold,
    /// The gold WAS retrieved but the answer dropped it (a synthesis loss).
    AnswerDroppedIt,
    /// The router returned nothing on an answerable question.
    Abstention,
    /// Wrong answer, support unknown (no LLM support judge to attribute).
    WrongAnswerSupportUnknown,
}

impl FailStage {
    /// Attribute a non-correct verdict to a stage. A pure function of the
    /// fields the runner already computes: whether the answer was correct,
    /// whether any memory came back, and whether the support judge found the
    /// gold in the retrieved context. `None` when the answer was correct
    /// (nothing to attribute).
    ///
    /// - correct                       ⇒ `None`
    /// - no memories retrieved         ⇒ [`FailStage::Abstention`]
    /// - support judge said "yes"      ⇒ [`FailStage::AnswerDroppedIt`]
    /// - support judge said "no"       ⇒ [`FailStage::RetrievalMissedGold`]
    /// - no support verdict            ⇒ [`FailStage::WrongAnswerSupportUnknown`]
    #[must_use]
    pub fn attribute(
        correct: bool,
        memories_retrieved: usize,
        context_supported: Option<bool>,
    ) -> Option<Self> {
        if correct {
            return None;
        }
        if memories_retrieved == 0 {
            return Some(Self::Abstention);
        }
        Some(match context_supported {
            Some(true) => Self::AnswerDroppedIt,
            Some(false) => Self::RetrievalMissedGold,
            None => Self::WrongAnswerSupportUnknown,
        })
    }
}

/// Roll-up of per-question failure stages, mirroring the staged probe's
/// `read failures by stage` line.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FailureAttribution {
    /// Retrieval never surfaced the gold.
    pub fail_retrieval: usize,
    /// Gold was retrieved but the answer dropped it.
    pub fail_answer_drop: usize,
    /// Router returned nothing on an answerable question.
    pub fail_abstention: usize,
    /// Wrong answer, support unattributed.
    pub fail_wrong: usize,
}

impl FailureAttribution {
    /// Fold one question's fail stage in.
    pub fn record(&mut self, stage: Option<FailStage>) {
        match stage {
            Some(FailStage::RetrievalMissedGold) => self.fail_retrieval += 1,
            Some(FailStage::AnswerDroppedIt) => self.fail_answer_drop += 1,
            Some(FailStage::Abstention) => self.fail_abstention += 1,
            Some(FailStage::WrongAnswerSupportUnknown) => self.fail_wrong += 1,
            None => {}
        }
    }

    /// Build the roll-up from a slice of question records.
    #[must_use]
    pub fn from_records(records: &[QuestionRecord]) -> Self {
        let mut attribution = Self::default();
        for r in records {
            attribution.record(r.fail_stage);
        }
        attribution
    }
}

#[cfg(test)]
mod tests {
    use super::{FailStage, FailureAttribution};

    #[test]
    fn fail_stage_attribution_covers_every_branch() {
        assert_eq!(FailStage::attribute(true, 5, Some(true)), None);
        assert_eq!(
            FailStage::attribute(false, 0, None),
            Some(FailStage::Abstention)
        );
        assert_eq!(
            FailStage::attribute(false, 3, Some(true)),
            Some(FailStage::AnswerDroppedIt)
        );
        assert_eq!(
            FailStage::attribute(false, 3, Some(false)),
            Some(FailStage::RetrievalMissedGold)
        );
        assert_eq!(
            FailStage::attribute(false, 3, None),
            Some(FailStage::WrongAnswerSupportUnknown)
        );
    }

    #[test]
    fn failure_attribution_folds_each_stage() {
        let mut a = FailureAttribution::default();
        a.record(Some(FailStage::Abstention));
        a.record(Some(FailStage::Abstention));
        a.record(Some(FailStage::RetrievalMissedGold));
        a.record(Some(FailStage::AnswerDroppedIt));
        a.record(Some(FailStage::WrongAnswerSupportUnknown));
        a.record(None);
        assert_eq!(a.fail_abstention, 2);
        assert_eq!(a.fail_retrieval, 1);
        assert_eq!(a.fail_answer_drop, 1);
        assert_eq!(a.fail_wrong, 1);
    }
}
