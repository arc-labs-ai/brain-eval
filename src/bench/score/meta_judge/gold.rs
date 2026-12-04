//! Gold label files — the JSONL parser for human-graded items, and the
//! template sentinel that refuses a file whose labels are still filler.

use std::collections::BTreeSet;
use std::fmt;

use super::GoldItem;
use crate::bench::core::outcome::Verdict;

// ---------------------------------------------------------------------------
// Gold label files
// ---------------------------------------------------------------------------

/// Sentinel stamped into every text field of every line of the shipped
/// template, and refused by [`parse_gold_set`] wherever it appears.
///
/// A template that parses is a template someone eventually runs and quotes a
/// number from, and a meta-eval against invented labels is worse than no
/// meta-eval: it manufactures confidence in a judge nobody checked.
///
/// The guard used to be a per-field prefix scan over `question`,
/// `system_answer` and `reference_answer` — the three fields step 2 of the
/// template's instructions tells a labeler to replace. That is precisely the
/// wrong three to check, because they are the ones a half-edited template no
/// longer has: a reviewer did step 2, skipped step 3 (the grading), and ran a
/// file whose every line still read `"id":"PLACEHOLDER-1"` and whose `gold`
/// was the template's filler verdict. It reported 1.0000 agreement and
/// κ 1.0000 over three verdicts nobody graded, with no warning.
///
/// So the scan is over the item's WHOLE serialized form (see
/// [`template_sentinel_field`]), not a list of field names: the sentinel is
/// the thing being detected, and a field added to [`GoldItem`] later is
/// covered without anyone remembering to extend a list. `gold` and
/// `question_type` are enums and cannot carry it, which is why a sentinel in
/// the free-text fields — `id` and `note` above all — has to be what trips the
/// refusal.
///
/// Matched case-INSENSITIVELY and anywhere in the value, not just at the
/// start. The costs are not symmetric: a false refusal costs one reworded
/// field and the error names it, while a false accept publishes a judge
/// validation that never happened. A genuine gold item that must contain the
/// word has to say it some other way, and that is the cheaper error.
///
/// A longer, less plausible sentinel would shrink the false-positive window
/// further, and it is deliberately not used: an ordinary English word is one
/// a labeler ALSO reaches for when leaving their own line half-finished
/// (`"note":"placeholder - still need to check this one"`), and such a file
/// must not be graded against either. The word being guessable is the point.
const TEMPLATE_SENTINEL: &str = "PLACEHOLDER";

/// Why a gold file was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoldError {
    /// 1-based line number, when the fault belongs to one line.
    pub line: Option<usize>,
    /// What is wrong, phrased so the labeler can fix the file.
    pub message: String,
}

impl fmt::Display for GoldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.line {
            Some(line) => write!(f, "line {line}: {}", self.message),
            None => write!(f, "{}", self.message),
        }
    }
}

impl std::error::Error for GoldError {}

/// Name of the first field of `item` carrying [`TEMPLATE_SENTINEL`], if any.
///
/// Walks the item's own serialized object rather than a hand-written list of
/// fields, so the guard cannot fall behind the struct. Serialization order is
/// `serde_json`'s map order (alphabetical), so the reported field is stable
/// for a given line.
fn template_sentinel_field(item: &GoldItem) -> Option<String> {
    let value = serde_json::to_value(item).ok()?;
    value.as_object()?.iter().find_map(|(field, value)| {
        value
            .as_str()?
            .to_uppercase()
            .contains(TEMPLATE_SENTINEL)
            .then(|| field.clone())
    })
}

impl GoldError {
    fn at(line: usize, message: impl Into<String>) -> Self {
        Self {
            line: Some(line),
            message: message.into(),
        }
    }
}

/// Parse a gold label file: one JSON [`GoldItem`] per line (JSONL), blank
/// lines and `#` comment lines ignored.
///
/// Strict and all-or-nothing on purpose. A malformed line fails the whole file
/// rather than being skipped, because a silently-dropped item moves the
/// denominator of every rate in the report without leaving a trace — the
/// agreement figure would still print, just over a set nobody chose. The same
/// reasoning rejects an unknown field (`deny_unknown_fields`): a misspelled
/// `refrence_answer` would otherwise leave the real field empty and blame the
/// judge for grading against nothing.
///
/// It also refuses any line carrying `TEMPLATE_SENTINEL` in any field, so no
/// descendant of the shipped template can be graded against until every field
/// of it has been replaced — see that constant for what the narrower guard let
/// through.
pub fn parse_gold_set(text: &str) -> Result<Vec<GoldItem>, GoldError> {
    let mut items: Vec<GoldItem> = Vec::new();
    let mut ids: BTreeSet<String> = BTreeSet::new();

    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let item: GoldItem = serde_json::from_str(trimmed)
            .map_err(|error| GoldError::at(line, format!("not a gold item: {error}")))?;

        // First, before any field-level complaint: a half-edited template is
        // not a file with a bad field, it is a file with no labels in it, and
        // saying so is the only message that leads anywhere.
        if let Some(field) = template_sentinel_field(&item) {
            return Err(GoldError::at(
                line,
                format!(
                    "`{field}` contains {TEMPLATE_SENTINEL}: this line is schema-template filler, \
                     not a human label. Replace EVERY field — the real question, the answer the \
                     system produced, and your own verdict — or delete the line. (The check is \
                     case-insensitive and covers every field, so a real item that must contain \
                     the word has to be reworded.)"
                ),
            ));
        }
        if item.id.trim().is_empty() {
            return Err(GoldError::at(line, "`id` is empty"));
        }
        if item.gold == Verdict::NotJudged {
            return Err(GoldError::at(
                line,
                "`gold` is `not_judged`, which is not a label: it records that nobody graded the \
                 item. Grade it, or delete the line.",
            ));
        }
        if item.question.trim().is_empty() {
            return Err(GoldError::at(line, "`question` is empty"));
        }
        if item.reference_answer.trim().is_empty() {
            return Err(GoldError::at(
                line,
                "`reference_answer` is empty; a judge with no reference has nothing to grade \
                 against",
            ));
        }
        if !ids.insert(item.id.clone()) {
            return Err(GoldError::at(
                line,
                format!(
                    "duplicate id `{}`; ids must be unique so a disagreement traces to one item",
                    item.id
                ),
            ));
        }
        items.push(item);
    }

    if items.is_empty() {
        return Err(GoldError {
            line: None,
            message: "no gold items: every line was blank or a `#` comment".to_owned(),
        });
    }
    Ok(items)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::core::instance::QuestionType;
    use Verdict::{Correct, Incorrect, Partial};

    /// One well-formed gold line, with every required field.
    fn gold_line(id: &str, gold: &str) -> String {
        format!(
            r#"{{"id":"{id}","question_type":"single_hop","question":"Where does Ana work?","system_answer":"At a bakery.","reference_answer":"A bakery.","gold":"{gold}"}}"#
        )
    }

    #[test]
    fn parses_well_formed_gold_file() {
        let text = format!(
            "# a comment line is ignored\n\n{}\n{}\n",
            gold_line("g1", "correct"),
            gold_line("g2", "incorrect"),
        );
        let items = parse_gold_set(&text).expect("well-formed");
        assert_eq!(items.len(), 2, "comment and blank line are not items");
        assert_eq!(items[0].id, "g1");
        assert_eq!(items[0].gold, Correct);
        assert_eq!(items[0].question_type, QuestionType::SingleHop);
        assert_eq!(items[1].gold, Incorrect);
        assert_eq!(items[1].note, "", "`note` defaults to empty");
    }

    #[test]
    fn optional_note_round_trips() {
        let line = r#"{"id":"g1","question_type":"temporal","question":"When?","system_answer":"March","reference_answer":"March 2024","gold":"partial","note":"month right, year absent"}"#;
        let items = parse_gold_set(line).expect("well-formed");
        assert_eq!(items[0].gold, Partial);
        assert_eq!(items[0].note, "month right, year absent");
    }

    #[test]
    fn malformed_line_fails_with_its_line_number() {
        let text = format!("{}\nnot json at all\n", gold_line("g1", "correct"));
        let error = parse_gold_set(&text).expect_err("second line is not JSON");
        assert_eq!(error.line, Some(2), "the message must point at the line");
        assert!(error.to_string().contains("line 2"), "{error}");
    }

    #[test]
    fn missing_field_fails_rather_than_defaulting() {
        // No `reference_answer` key at all.
        let line = r#"{"id":"g1","question_type":"single_hop","question":"Where?","system_answer":"Here","gold":"correct"}"#;
        let error = parse_gold_set(line).expect_err("missing reference_answer");
        assert!(
            error.to_string().contains("reference_answer"),
            "the error must name the missing field: {error}"
        );
    }

    #[test]
    fn unknown_field_fails_so_a_typo_is_not_silent() {
        // `refrence_answer` — one letter out. Accepting it would leave the
        // real field empty and blame the judge.
        let line = r#"{"id":"g1","question_type":"single_hop","question":"Where?","system_answer":"Here","refrence_answer":"There","reference_answer":"There","gold":"correct"}"#;
        let error = parse_gold_set(line).expect_err("unknown field");
        assert!(error.to_string().contains("refrence_answer"), "{error}");
    }

    #[test]
    fn empty_required_fields_and_not_judged_are_rejected() {
        let blank_reference = r#"{"id":"g1","question_type":"single_hop","question":"Where?","system_answer":"Here","reference_answer":"   ","gold":"correct"}"#;
        assert!(parse_gold_set(blank_reference)
            .expect_err("blank reference")
            .to_string()
            .contains("reference_answer"));

        let blank_question = r#"{"id":"g1","question_type":"single_hop","question":"","system_answer":"Here","reference_answer":"There","gold":"correct"}"#;
        assert!(parse_gold_set(blank_question)
            .expect_err("blank question")
            .to_string()
            .contains("question"));

        let ungraded = gold_line("g1", "not_judged");
        assert!(parse_gold_set(&ungraded)
            .expect_err("not_judged is not a label")
            .to_string()
            .contains("not_judged"));
    }

    #[test]
    fn empty_system_answer_is_a_valid_item() {
        // An empty answer is a real outcome; how a judge grades it is exactly
        // what a meta-eval is for.
        let line = r#"{"id":"g1","question_type":"single_hop","question":"Where?","system_answer":"","reference_answer":"A bakery","gold":"incorrect"}"#;
        let items = parse_gold_set(line).expect("empty system_answer is allowed");
        assert_eq!(items[0].gold, Incorrect);
    }

    #[test]
    fn duplicate_ids_are_rejected() {
        let text = format!(
            "{}\n{}\n",
            gold_line("g1", "correct"),
            gold_line("g1", "incorrect")
        );
        let error = parse_gold_set(&text).expect_err("duplicate id");
        assert_eq!(error.line, Some(2));
        assert!(error.to_string().contains("duplicate id"), "{error}");
    }

    #[test]
    fn template_placeholder_content_is_refused() {
        let line = r#"{"id":"example-1","question_type":"single_hop","question":"PLACEHOLDER: the real question","system_answer":"PLACEHOLDER: what the system said","reference_answer":"PLACEHOLDER: the reference","gold":"correct"}"#;
        let error = parse_gold_set(line).expect_err("template filler is not a label");
        assert!(error.to_string().contains("PLACEHOLDER"), "{error}");
    }

    /// The template as shipped, so the guard is tested against the real file
    /// rather than a copy of it that can drift.
    const TEMPLATE: &str =
        include_str!("../../../../gold/TEMPLATE.placeholder-not-real-labels.jsonl");

    #[test]
    fn the_shipped_template_does_not_parse() {
        let first_item = TEMPLATE
            .lines()
            .position(|line| line.trim_start().starts_with('{'))
            .expect("the template ships example lines")
            + 1;
        let error = parse_gold_set(TEMPLATE).expect_err("the template carries no labels");
        assert_eq!(error.line, Some(first_item), "fails at its first item");
        assert!(error.to_string().contains("PLACEHOLDER"), "{error}");
    }

    #[test]
    fn template_with_only_the_three_old_fields_edited_is_refused() {
        // The reviewer's reproduction, and the reason the guard is no longer a
        // three-field prefix scan: copy the shipped template, do step 2 of its
        // own instructions (replace question / system_answer /
        // reference_answer), skip step 3 (grade it yourself), run it. That file
        // parsed, and `meta-judge` printed 1.0000 agreement and κ 1.0000 over
        // the template's filler verdicts.
        let mut edited = String::new();
        let mut lines = 0_usize;
        for raw in TEMPLATE.lines() {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut value: serde_json::Value =
                serde_json::from_str(trimmed).expect("every template item is JSON");
            let object = value
                .as_object_mut()
                .expect("every template item is an object");
            object.insert("question".to_owned(), "Where does Ana work?".into());
            object.insert("system_answer".to_owned(), "At a bakery.".into());
            object.insert("reference_answer".to_owned(), "A bakery.".into());
            edited.push_str(&value.to_string());
            edited.push('\n');
            lines += 1;
        }
        assert!(lines >= 3, "the template must ship example lines: {lines}");

        let error = parse_gold_set(&edited)
            .expect_err("a template with only the three old fields edited must not parse");
        assert_eq!(error.line, Some(1));
        // `id` is the cheapest tell the half-edit leaves behind, and the first
        // field alphabetically that still carries the sentinel.
        assert!(error.to_string().contains("`id`"), "{error}");
    }

    #[test]
    fn sentinel_in_any_single_field_is_refused() {
        // Each of these lines is well-formed and would have parsed under the
        // old three-field prefix scan.
        let cases = [
            (
                "id",
                r#"{"id":"PLACEHOLDER-1","question_type":"single_hop","question":"Where?","system_answer":"Here","reference_answer":"There","gold":"correct"}"#,
            ),
            (
                "note",
                r#"{"id":"g1","question_type":"single_hop","question":"Where?","system_answer":"Here","reference_answer":"There","gold":"correct","note":"PLACEHOLDER: schema filler, NOT a human label."}"#,
            ),
            (
                // Not at the start of the field: the old guard was anchored.
                "question",
                r#"{"id":"g1","question_type":"single_hop","question":"Where? (PLACEHOLDER)","system_answer":"Here","reference_answer":"There","gold":"correct"}"#,
            ),
            (
                // Case-insensitive: a lowercased half-edit is still a half-edit.
                "question",
                r#"{"id":"g1","question_type":"single_hop","question":"placeholder: the question","system_answer":"Here","reference_answer":"There","gold":"correct"}"#,
            ),
        ];
        for (field, line) in cases {
            let error = parse_gold_set(line).expect_err("sentinel anywhere is refused");
            assert!(
                error.to_string().contains(&format!("`{field}`")),
                "expected the error to name `{field}`: {error}"
            );
        }
    }

    #[test]
    fn comments_only_file_is_an_error_not_an_empty_report() {
        let error = parse_gold_set("# header\n\n  # indented\n").expect_err("no items");
        assert_eq!(error.line, None);
        assert!(error.to_string().contains("no gold items"), "{error}");
    }
}
