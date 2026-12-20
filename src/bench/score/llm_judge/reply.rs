//! Pinned prompt rendering and tolerant parsing of judge replies.

use crate::bench::core::outcome::{JudgeResult, Verdict};
use crate::bench::score::judge_prompt::{
    verdict_type_guidance, SUPPORT_PROMPT_TEMPLATE, VERDICT_PROMPT_TEMPLATE,
};
use crate::domain::QuestionType;

/// Render the pinned verdict template with this question's data. Kept as
/// plain replacement (not `format!`) so the hashed template in
/// [`crate::bench::score::judge_prompt`] is the single source of the wording.
pub fn render_verdict_prompt(
    qtype: QuestionType,
    question: &str,
    ground_truth: &str,
    system_answer: &str,
) -> String {
    VERDICT_PROMPT_TEMPLATE
        .replace("{type_guidance}", verdict_type_guidance(qtype))
        .replace("{category}", qtype.tag())
        .replace("{question}", question)
        .replace("{ground_truth}", ground_truth)
        .replace("{system_answer}", system_answer)
        // The template's JSON example uses literal `{{`/`}}`; un-escape
        // them now that no `format!` will.
        .replace("{{", "{")
        .replace("}}", "}")
}

/// Render the pinned support template. The retrieved memories are
/// numbered so the judge can reference them and so an empty line can't
/// blur two memories together.
pub fn render_support_prompt(question: &str, ground_truth: &str, retrieved: &[String]) -> String {
    let numbered = retrieved
        .iter()
        .enumerate()
        .map(|(i, m)| format!("[{}] {}", i + 1, m))
        .collect::<Vec<_>>()
        .join("\n");
    SUPPORT_PROMPT_TEMPLATE
        .replace("{question}", question)
        .replace("{ground_truth}", ground_truth)
        .replace("{retrieved}", &numbered)
        .replace("{{", "{")
        .replace("}}", "}")
}

/// A parsed support verdict: did the retrieved context support the gold
/// answer? What the model SAID, with no notion of what saying it cost — the
/// cost belongs to the call, not the reply, and rides on the
/// [`SupportGrade`](crate::bench::core::outcome::SupportGrade) built around this.
#[derive(Debug, Clone)]
pub struct SupportVerdict {
    /// Whether the gold answer is derivable from the retrieved memories.
    pub supported: bool,
    /// One-line rationale from the judge.
    pub reasoning: String,
}

#[derive(serde::Deserialize)]
struct VerdictReply {
    /// Binary verdict from the category-aware judge.
    correct: bool,
    #[serde(default)]
    reasoning: String,
}

#[derive(serde::Deserialize)]
struct SupportReply {
    supported: bool,
    #[serde(default)]
    reasoning: String,
}

/// Parse a `{supported, reasoning}` object out of the model's reply.
/// Mirrors [`parse_verdict`]: tolerate surrounding prose by extracting
/// the first `{ .. }` span. `None` if no usable object is found.
pub fn parse_support(reply: &str) -> Option<SupportVerdict> {
    let start = reply.find('{')?;
    let end = reply.rfind('}')?;
    if end < start {
        return None;
    }
    let parsed: SupportReply = serde_json::from_str(&reply[start..=end]).ok()?;
    Some(SupportVerdict {
        supported: parsed.supported,
        reasoning: parsed.reasoning,
    })
}

/// Parse a binary `{reasoning, correct}` verdict out of the model's reply.
/// Tolerates surrounding prose by extracting the outermost `{ .. }` span.
/// `None` if no usable verdict is found. This judge is binary, so it only
/// ever yields `Correct` / `Incorrect` — `Partial` is reachable only by
/// other grading paths.
///
/// `tokens` is what the call that produced `reply` cost; it is threaded in
/// rather than looked up because the caller has already read it once for the
/// run-level accumulator, and reading it twice is how the two figures drift.
pub fn parse_verdict(question_id: &str, reply: &str, tokens: Option<u64>) -> Option<JudgeResult> {
    let start = reply.find('{')?;
    let end = reply.rfind('}')?;
    if end < start {
        return None;
    }
    let json = &reply[start..=end];
    let parsed: VerdictReply = serde_json::from_str(json).ok()?;
    let verdict = if parsed.correct {
        Verdict::Correct
    } else {
        Verdict::Incorrect
    };
    Some(JudgeResult {
        question_id: question_id.to_owned(),
        verdict,
        score: verdict.score(),
        reasoning: parsed.reasoning,
        grading_tokens: tokens,
    })
}
