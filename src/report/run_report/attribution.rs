//! Which stage a non-correct answer was lost at, per question and rolled up.

use serde::{Deserialize, Serialize};

use super::read::QuestionRecord;
use crate::bench::score::EvidenceRanks;

/// The stage a non-correct answer was lost at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailStage {
    /// Candidates were retrieved and the router answered, but a cited
    /// evidence memory was not among them.
    RetrievalMissedGold,
    /// Every cited evidence memory was retrieved but the answer dropped it
    /// (a synthesis loss).
    AnswerDroppedIt,
    /// The router returned nothing on an answerable question.
    Abstention,
    /// Wrong answer to a question with no evidence memory to place: the
    /// dataset cites none, or none of its cited turns was ingested.
    Unattributed,
}

impl FailStage {
    /// Attribute a non-correct verdict to a stage. A pure function of the
    /// fields the runner already computes: whether the answer was correct,
    /// whether any memory came back, and where the cited evidence ranked.
    /// `None` when the answer was correct (nothing to attribute).
    ///
    /// Only the dataset's own record of where the answer lies places a loss
    /// at retrieval or at the answer; a model's reading of the context never
    /// does:
    ///
    /// - correct                          ⇒ `None`
    /// - no memories retrieved            ⇒ [`FailStage::Abstention`]
    /// - every evidence memory recalled   ⇒ [`FailStage::AnswerDroppedIt`]
    /// - an evidence memory not recalled  ⇒ [`FailStage::RetrievalMissedGold`]
    /// - no evidence memory to place      ⇒ [`FailStage::Unattributed`]
    #[must_use]
    pub fn attribute(
        correct: bool,
        memories_retrieved: usize,
        evidence: Option<&EvidenceRanks>,
    ) -> Option<Self> {
        if correct {
            return None;
        }
        if memories_retrieved == 0 {
            return Some(Self::Abstention);
        }
        Some(match evidence {
            Some(ranks) if ranks.all_recalled() => Self::AnswerDroppedIt,
            Some(_) => Self::RetrievalMissedGold,
            None => Self::Unattributed,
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
    /// Wrong answer with no evidence memory to place it.
    pub fail_unattributed: usize,
}

impl FailureAttribution {
    /// Fold one question's fail stage in.
    pub fn record(&mut self, stage: Option<FailStage>) {
        match stage {
            Some(FailStage::RetrievalMissedGold) => self.fail_retrieval += 1,
            Some(FailStage::AnswerDroppedIt) => self.fail_answer_drop += 1,
            Some(FailStage::Abstention) => self.fail_abstention += 1,
            Some(FailStage::Unattributed) => self.fail_unattributed += 1,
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
    use std::collections::BTreeSet;

    use super::{FailStage, FailureAttribution};
    use crate::bench::score::EvidenceRanks;

    #[test]
    fn a_question_without_evidence_is_unattributed_rather_than_placed_by_a_judge() {
        assert_eq!(FailStage::attribute(true, 5, None), None);
        assert_eq!(
            FailStage::attribute(false, 0, None),
            Some(FailStage::Abstention)
        );
        assert_eq!(
            FailStage::attribute(false, 3, None),
            Some(FailStage::Unattributed)
        );
    }

    /// A wrong answer whose cited evidence all came back was lost by the
    /// answer; evidence that did not all come back was lost by retrieval.
    #[test]
    fn cited_evidence_places_the_stage_that_lost_the_answer() {
        let recalled = EvidenceRanks::rank(&BTreeSet::from([7]), [3, 7]).expect("cited");
        let missed = EvidenceRanks::rank(&BTreeSet::from([7, 8]), [3, 7]).expect("cited");
        assert_eq!(
            FailStage::attribute(false, 2, Some(&recalled)),
            Some(FailStage::AnswerDroppedIt)
        );
        assert_eq!(
            FailStage::attribute(false, 2, Some(&missed)),
            Some(FailStage::RetrievalMissedGold)
        );
        assert_eq!(FailStage::attribute(true, 2, Some(&missed)), None);
    }

    #[test]
    fn failure_attribution_folds_each_stage() {
        let mut a = FailureAttribution::default();
        a.record(Some(FailStage::Abstention));
        a.record(Some(FailStage::Abstention));
        a.record(Some(FailStage::RetrievalMissedGold));
        a.record(Some(FailStage::AnswerDroppedIt));
        a.record(Some(FailStage::Unattributed));
        a.record(None);
        assert_eq!(a.fail_abstention, 2);
        assert_eq!(a.fail_retrieval, 1);
        assert_eq!(a.fail_answer_drop, 1);
        assert_eq!(a.fail_unattributed, 1);
    }
}
