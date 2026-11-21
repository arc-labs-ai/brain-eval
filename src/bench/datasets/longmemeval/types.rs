//! Mapping a LongMemEval row to the evaluation dimension it tests.

use crate::bench::core::instance::QuestionType;

/// How the release marks an abstention question: a `question_id` suffix, not a
/// `question_type`. See the module docs — `"abstention"` never appears as a
/// `question_type` in `longmemeval_s.json`.
const ABSTENTION_SUFFIX: &str = "_abs";

/// Map a row to its evaluation dimension.
///
/// `question_id` comes first because it is the only place the release records
/// abstention; the `question_type` of an abstention row is the dimension the
/// question *would* have had, and taking that at face value files 30 results
/// under four wrong headings.
pub(super) fn map_question_type(question_id: &str, raw: &str) -> QuestionType {
    if question_id.ends_with(ABSTENTION_SUFFIX) {
        return QuestionType::Abstention;
    }
    match raw {
        "single-session-user" | "single-session-assistant" => QuestionType::SingleHop,
        "single-session-preference" => QuestionType::Preference,
        "multi-session" => QuestionType::MultiHop,
        "temporal-reasoning" => QuestionType::Temporal,
        "knowledge-update" => QuestionType::KnowledgeUpdate,
        // Kept for a derivative release that labels the class outright; the
        // `_s` file this loader reads never does.
        "abstention" => QuestionType::Abstention,
        _ => QuestionType::Other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The type mapping, pinned. It is the one LoCoMo got backwards, so it was
    /// checked against `longmemeval_s.json` rather than against the paper:
    /// distinct `answer_session_ids` average 2.61 for `multi-session` (100%
    /// cite more than one) and exactly 1.00 for all three `single-session-*`
    /// types (none cite more than one). The module docs carry the full table.
    #[test]
    fn maps_each_known_question_type() {
        assert_eq!(
            map_question_type("q", "single-session-user"),
            QuestionType::SingleHop
        );
        assert_eq!(
            map_question_type("q", "single-session-assistant"),
            QuestionType::SingleHop
        );
        assert_eq!(
            map_question_type("q", "single-session-preference"),
            QuestionType::Preference
        );
        assert_eq!(
            map_question_type("q", "multi-session"),
            QuestionType::MultiHop
        );
        assert_eq!(
            map_question_type("q", "temporal-reasoning"),
            QuestionType::Temporal
        );
        assert_eq!(
            map_question_type("q", "knowledge-update"),
            QuestionType::KnowledgeUpdate
        );
        assert_eq!(map_question_type("q", "unknown-tag"), QuestionType::Other);
    }

    /// The release marks abstention with a `question_id` suffix and leaves
    /// `question_type` set to the dimension the question would otherwise have
    /// had. `"abstention"` appears zero times as a `question_type` in
    /// `longmemeval_s.json`, so a loader that reads only that field types all
    /// 30 abstention questions as something else — reporting an empty
    /// `abstention` row while inflating four others. Nothing fails at run
    /// time; the numbers simply land under the wrong headings.
    #[test]
    fn abstention_is_marked_by_the_question_id_suffix() {
        // Every `question_type` that actually carries `_abs` rows in the file.
        for raw in [
            "multi-session",
            "single-session-user",
            "temporal-reasoning",
            "knowledge-update",
        ] {
            assert_eq!(
                map_question_type("0862e8bf_abs", raw),
                QuestionType::Abstention,
                "a `_abs` id is an abstention question whatever its {raw:?} label says",
            );
            assert_ne!(
                map_question_type("0862e8bf", raw),
                QuestionType::Abstention,
                "a plain id must keep its own dimension",
            );
        }
        // A release that does label the class outright is still honoured.
        assert_eq!(
            map_question_type("plain", "abstention"),
            QuestionType::Abstention
        );
    }
}
