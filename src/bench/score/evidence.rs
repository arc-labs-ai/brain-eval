//! Where a question's cited evidence ranked in what recall returned.
//!
//! A dataset that cites the turns an answer is grounded in names its gold
//! exactly. [`TurnMemories`] records which memory each ingested turn became,
//! and [`EvidenceRanks`] places the memories holding a question's cited
//! turns in the ranked recall. Relevance is then a matter of identity, not of
//! whether a memory's text happens to spell the gold answer.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::bench::datasets::TurnRef;

/// The memory each ingested, dataset-identified turn of one conversation
/// became, ordered by turn.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnMemories {
    memories: Vec<(TurnRef, u128)>,
}

impl TurnMemories {
    /// No turn ingested.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that `turn` was acknowledged as `memory`. A deduplicated
    /// acknowledgement names the memory that already held the text.
    pub fn record(&mut self, turn: TurnRef, memory: u128) {
        match self
            .memories
            .binary_search_by_key(&turn, |(known, _)| *known)
        {
            Ok(at) => self.memories[at].1 = memory,
            Err(at) => self.memories.insert(at, (turn, memory)),
        }
    }

    /// The distinct memories holding any of `turns`; turns never ingested
    /// hold none.
    #[must_use]
    pub fn holding(&self, turns: &[TurnRef]) -> BTreeSet<u128> {
        turns
            .iter()
            .filter_map(|turn| {
                self.memories
                    .binary_search_by_key(turn, |(known, _)| *known)
                    .ok()
                    .map(|at| self.memories[at].1)
            })
            .collect()
    }
}

/// The ranks at which the memories holding a question's cited turns came
/// back, against how many such memories exist.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceRanks {
    /// Distinct memories holding a cited turn.
    relevant: usize,
    /// 1-based ranks of those memories in the recall, ascending.
    ranks: Vec<usize>,
}

impl EvidenceRanks {
    /// Rank `relevant` memories within `recalled`, in recall order. `None`
    /// when no cited turn was ingested, so there is nothing to rank.
    #[must_use]
    pub fn rank(
        relevant: &BTreeSet<u128>,
        recalled: impl IntoIterator<Item = u128>,
    ) -> Option<Self> {
        if relevant.is_empty() {
            return None;
        }
        let mut seen = BTreeSet::new();
        let ranks = recalled
            .into_iter()
            .enumerate()
            .filter(|(_, memory)| relevant.contains(memory) && seen.insert(*memory))
            .map(|(at, _)| at + 1)
            .collect();
        Some(Self {
            relevant: relevant.len(),
            ranks,
        })
    }

    /// Distinct memories holding a cited turn.
    #[must_use]
    pub const fn relevant(&self) -> usize {
        self.relevant
    }

    /// Ranks of the recalled evidence memories, ascending.
    #[must_use]
    pub fn ranks(&self) -> &[usize] {
        &self.ranks
    }

    /// Whether recall returned every evidence memory.
    #[must_use]
    pub fn all_recalled(&self) -> bool {
        self.ranks.len() == self.relevant
    }

    /// `1 / rank` of the best-ranked evidence memory; 0 when none came back.
    #[must_use]
    pub fn reciprocal_rank(&self) -> f64 {
        self.ranks.first().map_or(0.0, |&rank| {
            #[allow(clippy::cast_precision_loss)]
            let rank = rank as f64;
            1.0 / rank
        })
    }

    /// Binary-relevance NDCG over the first `k` ranks. The ideal ranking
    /// places every evidence memory first, so evidence that did not come
    /// back scores zero rather than leaving the question unscored.
    #[must_use]
    pub fn ndcg_at(&self, k: usize) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let gain = |rank: usize| 1.0 / (rank as f64 + 1.0).log2();
        let dcg: f64 = self
            .ranks
            .iter()
            .take_while(|&&rank| rank <= k)
            .fold(0.0, |total, &rank| total + gain(rank));
        let idcg: f64 = (1..=k.min(self.relevant)).fold(0.0, |total, rank| total + gain(rank));
        if idcg == 0.0 {
            0.0
        } else {
            dcg / idcg
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(session: u32, at: u32) -> TurnRef {
        TurnRef::new(session, at)
    }

    #[test]
    fn a_cited_turn_resolves_to_the_memory_it_was_written_as() {
        let mut memories = TurnMemories::new();
        memories.record(turn(1, 18), 7);
        memories.record(turn(1, 20), 9);
        memories.record(turn(2, 1), 7);
        assert_eq!(
            memories.holding(&[turn(1, 18), turn(2, 1), turn(3, 3)]),
            BTreeSet::from([7])
        );
        assert!(memories.holding(&[turn(9, 9)]).is_empty());
    }

    /// The map survives the run's JSON checkpoint, which keys nothing by a
    /// structured turn reference.
    #[test]
    fn turn_memories_round_trip_through_json() {
        let mut memories = TurnMemories::new();
        memories.record(turn(2, 1), u128::MAX);
        memories.record(turn(1, 3), 5);
        let json = serde_json::to_string(&memories).expect("serialize");
        let back: TurnMemories = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, memories);
        assert_eq!(back.holding(&[turn(2, 1)]), BTreeSet::from([u128::MAX]));
    }

    #[test]
    fn evidence_recalled_second_ranks_second_and_counts_as_recalled() {
        let ranks = EvidenceRanks::rank(&BTreeSet::from([5]), [1, 5, 3]).expect("cited");
        assert_eq!(ranks.ranks(), [2]);
        assert!(ranks.all_recalled());
        assert!((ranks.reciprocal_rank() - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn evidence_split_across_two_memories_is_recalled_only_when_both_return() {
        let both = EvidenceRanks::rank(&BTreeSet::from([4, 5]), [5, 4, 1]).expect("cited");
        assert!(both.all_recalled());
        assert!((both.ndcg_at(10) - 1.0).abs() < 1e-12);
        let one = EvidenceRanks::rank(&BTreeSet::from([4, 5]), [5, 1, 2]).expect("cited");
        assert!(!one.all_recalled());
        assert!((one.reciprocal_rank() - 1.0).abs() < f64::EPSILON);
        assert!(one.ndcg_at(10) < 1.0);
    }

    #[test]
    fn evidence_that_never_returns_scores_zero_instead_of_leaving_the_question_unscored() {
        let missed = EvidenceRanks::rank(&BTreeSet::from([4]), [1, 2, 3]).expect("cited");
        assert!(!missed.all_recalled());
        assert!(missed.reciprocal_rank().abs() < f64::EPSILON);
        assert!(missed.ndcg_at(10).abs() < f64::EPSILON);
    }

    #[test]
    fn evidence_below_the_cut_does_not_count_toward_that_cut() {
        let ranks =
            EvidenceRanks::rank(&BTreeSet::from([9]), [1, 2, 3, 4, 5, 6, 9]).expect("cited");
        assert_eq!(
            ranks.ndcg_at(5).to_bits(),
            0.0_f64.to_bits(),
            "a miss is +0, never -0"
        );
        assert!(ranks.ndcg_at(10) > 0.0);
    }

    #[test]
    fn a_question_whose_cited_turns_were_never_ingested_has_nothing_to_rank() {
        assert_eq!(EvidenceRanks::rank(&BTreeSet::new(), [1, 2]), None);
    }

    #[test]
    fn a_memory_returned_twice_ranks_once_at_its_first_position() {
        let ranks = EvidenceRanks::rank(&BTreeSet::from([2]), [2, 2, 1]).expect("cited");
        assert_eq!(ranks.ranks(), [1]);
    }
}
