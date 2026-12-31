//! Stage rows, their rendering and the small string helpers both halves share.

use crate::bench::core::outcome::AnswerKind;

/// One checked stage and its observed outcome.
pub struct StageRow {
    stage: String,
    want: String,
    got: String,
    verdict: bool,
}

impl StageRow {
    pub fn check(stage: impl Into<String>, want: impl Into<String>, got: String, ok: bool) -> Self {
        Self {
            stage: stage.into(),
            want: want.into(),
            got,
            verdict: ok,
        }
    }

    pub fn pass(stage: impl Into<String>, want: impl Into<String>, got: impl Into<String>) -> Self {
        Self {
            stage: stage.into(),
            want: want.into(),
            got: got.into(),
            verdict: true,
        }
    }
}

pub fn render_rows(rows: &[StageRow]) {
    for r in rows {
        let mark = if r.verdict { "✓" } else { "✗" };
        println!("  [{mark}] {:<14} want: {}", r.stage, r.want);
        println!("               got : {}", r.got);
    }
}

/// Case-insensitive substring test.
pub fn token_in(haystack: &str, token: &str) -> bool {
    haystack.to_ascii_lowercase().contains(token)
}

/// True iff any string in `names` contains `token` (case-insensitive).
pub fn contains_token(names: &[&str], token: &str) -> bool {
    names.iter().any(|n| token_in(n, token))
}

pub fn answer_kind_name(kind: AnswerKind) -> &'static str {
    match kind {
        AnswerKind::Single => "Single",
        AnswerKind::Many => "Many",
        AnswerKind::Passages => "Passages",
        AnswerKind::None => "None",
        AnswerKind::Error => "Error",
    }
}

pub fn verdict_word(ok: bool) -> &'static str {
    if ok {
        "PASS"
    } else {
        "FAIL"
    }
}

pub fn plural(n: usize) -> &'static str {
    if n == 1 {
        "y"
    } else {
        "ies"
    }
}
