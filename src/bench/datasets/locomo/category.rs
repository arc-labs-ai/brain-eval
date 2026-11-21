//! LoCoMo's numeric QA categories, and the grading target for the
//! adversarial class.

use crate::bench::core::instance::QuestionType;

/// The ground truth for a LoCoMo category-5 question.
///
/// Phrased as a statement of unavailability because the judge's rule for this
/// type reads "the reference indicates the information is unavailable, mark
/// correct ONLY if the system declined or said it does not know".
pub(super) const ADVERSARIAL_REFUSAL: &str =
    "No information available: the conversation does not support this question.";

pub(super) fn map_category(cat: Option<u8>) -> QuestionType {
    match cat {
        Some(1) => QuestionType::MultiHop,
        Some(2) => QuestionType::Temporal,
        Some(3) => QuestionType::Other,
        Some(4) => QuestionType::SingleHop,
        Some(5) => QuestionType::Adversarial,
        _ => QuestionType::Other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mapping that was wrong, pinned so it cannot drift back.
    ///
    /// 1 and 4 are the pair that reads backwards: the low id is the multi-hop
    /// set and the high id the single-hop one. Getting it wrong does not fail
    /// anything at run time — every per-dimension number simply reports under
    /// the wrong heading, which is how it survived a full 1,986-question run
    /// and was published.
    #[test]
    fn category_ids_follow_locomo_semantics() {
        assert_eq!(map_category(Some(1)), QuestionType::MultiHop);
        assert_eq!(map_category(Some(2)), QuestionType::Temporal);
        assert_eq!(map_category(Some(3)), QuestionType::Other);
        assert_eq!(map_category(Some(4)), QuestionType::SingleHop);
        assert_eq!(map_category(Some(5)), QuestionType::Adversarial);
        assert_eq!(map_category(None), QuestionType::Other);
        assert_eq!(map_category(Some(9)), QuestionType::Other);
    }

    #[test]
    fn unknown_category_maps_to_other() {
        assert_eq!(map_category(Some(99)), QuestionType::Other);
        assert_eq!(map_category(None), QuestionType::Other);
    }
}
