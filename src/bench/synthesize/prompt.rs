//! The answer-synthesis prompt: the reasoning rules the answer model is held
//! to, and the memory block they are applied to.
//!
//! Always compiled, not behind `live-llm`, so that
//! [`crate::report::shape::BenchmarkMeta`] can record the template's
//! version and sha256 on every run, heuristic ones included. Synthesis
//! decides what the judge is handed, so two runs over the same corpus under
//! different synthesis prompts are not the same measurement: 88 of 199
//! questions changed their synthesized answer between two such runs. The
//! recorded version and hash are what tell those runs apart afterwards.

use std::fmt::Write as _;

use brain_db_sdk::wire::types::{CreatedAt, MemoryLifecycleWire, MemoryResult, PromotedAssertion};

use crate::client::harness::Premise;

use super::{matched_texts, write_created_at};

/// Bumped whenever the synthesis prompt's wording changes. Reports carry it
/// so a change to how answers are composed is never silent. v1 is the rule
/// set this module shipped with: read every snippet, resolve relative time
/// against the snippet's bracketed date, apply single-hop world knowledge,
/// match the answer slot the question asks for, return whole lists, and
/// decline with exactly "I don't know." when no snippet supports an answer.
/// v2 adds the recall's premise check: a contradicted premise is corrected
/// instead of answered, and a premise with no evidence is reported as not in
/// memory. v3 states one meaning per premise verdict: only `contradicted`
/// takes the correction form; `no_evidence` is an absence that is answered
/// only from a memory stating the answer, never with a substitute. v4 marks
/// each memory whose claims no longer hold, with its date, and states once
/// that a current-state question is answered from memories that still hold
/// while a past-state question reads the marked ones as the history. v5
/// states that `no_evidence` never overrides memories holding the facts an
/// answer is derived from (dates to subtract, items to count, amounts to
/// add, events to order): the reader derives the answer and abstains only
/// when the memories hold neither the answer nor those facts.
pub const SYNTHESIS_PROMPT_VERSION: &str = "v5";

/// The marker a memory carries when every claim it states was superseded or
/// withdrawn by a later memory. The template names it verbatim.
pub const NO_LONGER_HOLDS: &str = "no longer holds — superseded by a later memory";

/// The recall flag bit Brain sets on a memory every claim of which was
/// withdrawn by an operation: superseded, retracted or voided.
const STALE_FLAG: u32 = 1 << 3;

/// Whether the memory states something that no longer holds: Brain flagged
/// its claims stale, or the memory itself was superseded.
fn no_longer_holds(memory: &MemoryResult) -> bool {
    memory.flags & STALE_FLAG != 0
        || matches!(memory.lifecycle, MemoryLifecycleWire::Superseded { .. })
}

/// When the memory was stated: its own creation time, else the matched turn's,
/// else the first dated turn of its exchange.
fn stated_at(memory: &MemoryResult) -> Option<&CreatedAt> {
    memory
        .created_at
        .as_ref()
        .or_else(|| {
            memory
                .exchange
                .iter()
                .find(|turn| turn.matched)
                .and_then(|turn| turn.created_at.as_ref())
        })
        .or_else(|| {
            memory
                .exchange
                .iter()
                .find_map(|turn| turn.created_at.as_ref())
        })
}

fn write_no_longer_holds(out: &mut String, memory: &MemoryResult) {
    if !no_longer_holds(memory) {
        return;
    }
    write!(out, " [{NO_LONGER_HOLDS}").expect("writing to String");
    if let Some(created_at) = stated_at(memory) {
        out.push_str("; dated ");
        write_created_at(out, created_at).expect("rendering source creation time");
    }
    out.push(']');
}

/// Render the top-`cap` recall hits as numbered evidence for the reader and
/// support judge. A hit without an exchange contributes its own text.
pub fn memory_block(results: &[MemoryResult], cap: usize) -> String {
    let n = results.len().min(cap.max(1));
    let mut out = String::new();
    for (i, m) in results.iter().take(n).enumerate() {
        write!(out, "{}.", i + 1).expect("writing to String");
        if let Some(speaker) = &m.speaker {
            write!(out, " {speaker}").expect("writing to String");
        }
        write_no_longer_holds(&mut out, m);
        out.push('\n');
        if m.exchange.is_empty() {
            write_segment(
                &mut out,
                &m.text,
                m.created_at.as_ref(),
                m.speaker.as_deref(),
                true,
            );
            write_assertion_time(&mut out, m.promoted_assertion.as_ref());
        } else {
            for turn in &m.exchange {
                write_segment(
                    &mut out,
                    &turn.text,
                    turn.created_at.as_ref(),
                    turn.speaker.as_deref(),
                    turn.matched,
                );
                write_assertion_time(&mut out, turn.promoted_assertion.as_ref());
            }
        }
        for text in matched_texts(m) {
            writeln!(out, "   [matched statement] {text}").expect("writing to String");
        }
    }
    out
}

fn write_segment(
    out: &mut String,
    text: &str,
    created_at: Option<&CreatedAt>,
    creator: Option<&str>,
    matched: bool,
) {
    out.push_str("   ");
    if let Some(created_at) = created_at {
        out.push_str("[created_at=");
        write_created_at(out, created_at).expect("rendering source creation time");
        out.push_str("] ");
    }
    if matched {
        out.push_str("[matched] ");
    }
    if let Some(creator) = creator {
        write!(out, "{creator}: ").expect("writing to String");
    }
    writeln!(out, "{text}").expect("writing to String");
}

fn write_assertion_time(out: &mut String, assertion: Option<&PromotedAssertion>) {
    let Some(time) = assertion.and_then(|assertion| assertion.time.as_ref()) else {
        return;
    };
    if let Ok(time) = serde_json::to_string(time) {
        writeln!(out, "     assertion.time {time}").expect("writing to String");
    }
}

/// Hex sha256 over [`SYNTHESIS_PROMPT_TEMPLATE`]. The report records it so a
/// prompt edit — including one that leaves [`SYNTHESIS_PROMPT_VERSION`]
/// untouched — is detectable as a hash mismatch between two runs.
#[must_use]
pub fn synthesis_prompt_sha256() -> String {
    crate::bench::datasets::ContentDigest::from_bytes(SYNTHESIS_PROMPT_TEMPLATE.as_bytes())
        .into_hex()
}

/// The synthesis prompt as written. `{question}`, `{premise}` and
/// `{memories}` are the substitution points [`synthesis_prompt`] fills per call; the template is
/// hashed with them intact, because the rules are the methodology and the
/// per-question data poured into them is not.
pub const SYNTHESIS_PROMPT_TEMPLATE: &str =
    "Answer the question using the retrieved memory snippets below. \
             A source segment can have a bracketed created_at and a creator. \
             Read the segments in order and keep claims attributed to their source.\n\n\
             Rules:\n\
             - Give just the answer, concise and direct — no explanation.\n\
             - USE ALL MEMORIES: the answer may be in any snippet, not just the \
             first. Read every snippet before answering; the relevant one is not \
             necessarily at the top.\n\
             - REASON over the memories. When they clearly imply the answer, give \
             it rather than abstaining. Apply ordinary reasoning:\n\
             - TIME: resolve relative expressions against the created_at of the \
             source segment that contains them. If assertion.time is supplied, \
             use it for when that fact holds. Preserve its precision, bounds, \
             and uncertainty. A missing time stays unknown unless the source \
             text or other evidence establishes it.\n\
             - ATTRIBUTION: a claim nested in reported speech, a question, \
             or a condition carries that context. Treat it as evidence of what \
             was reported, asked, or conditioned.\n\
             - WORLD KNOWLEDGE: apply common knowledge to interpret the memories. \
             A date cue maps to a date (a season or equinox → a month; a holiday \
             → its date). A place maps to its facts (a city → its country's \
             language or currency; a landmark → its location). An activity maps \
             to a role (what someone habitually does → their profession). Use \
             world knowledge only to interpret what the memories say, never to \
             invent facts not grounded in them — and do NOT manufacture a \
             falsely-precise value (an exact day or number) the memories do not \
             state; if only an approximate value is supported, give the \
             approximate, not a guess.\n\
             - ROLE FROM ACTIVITY: for a job / role question, name the profession \
             the described activity implies, not the literal verb — someone who \
             \"pilots the freight run between the coasts\" drives freight, who \
             \"argues cases before the bench\" is a lawyer, who \"guides the hull \
             past the reefs\" captains ships.\n\
             - ANSWER SLOT: the answer must match what the question asks for — \
             \"where\" wants a place, \"when\" a date/time, \"who\" a person, \
             \"which/what\" the named thing. If no snippet provides a value of \
             that kind — even after single-hop world-knowledge reasoning — reply \
             \"I don't know.\" rather than substituting a different kind of fact.\n\
             - INFERENCE: combine facts stated across multiple snippets to derive \
             an answer the memories jointly support.\n\
             - LISTS: when the question asks for multiple things or a set (e.g. \
             \"what activities\", \"where has she ...\", \"which ...\"), gather EVERY \
             matching item across ALL snippets and answer with the full \
             comma-separated list, not just the first one.\n\
             - FAITHFULNESS: do not fabricate. Base the answer on the memories; \
             do not add facts they do not support.\n\
             - A snippet SUPPORTS an answer when the answer follows from it by \
             ordinary single-hop world knowledge (city→language, \
             activity→profession, season→month), not only when stated \
             word-for-word. Prefer a well-grounded inference over abstaining. \
             Reply exactly \"I don't know.\" ONLY when no snippet supports an \
             answer even after such reasoning.\n\
             - PREMISE CHECK: the check reports whether memory holds what the \
             question presupposes about the people or things it names. Its \
             value means exactly one of:\n\
               supported: memory holds the presupposed facts. Answer from the \
             memories.\n\
               contradicted: memory states something that conflicts with the \
             question's premise. Do not answer as if the premise were true; say \
             what memory says instead, in the form \"That was <what memory \
             names>, not <what the question names>.\"\n\
               no_evidence: the check found no memory holding something the \
             question names. That is an absence, not a conflict: do not correct \
             the question and do not offer a different person, thing or fact in \
             place of the one it asks about. It never overrides memories that \
             state the facts an answer is derived from: when they state the \
             dates to subtract, the items to count, the amounts to add or the \
             events to order, derive the answer from them. Reply exactly \
             \"I don't know — that isn't in memory.\" only when the memories \
             hold neither the answer nor the facts it is derived from.\n\
               not_checked: no check was made. Apply the rules above.\n\
             - CURRENCY: a memory marked [no longer holds — superseded by a \
             later memory] states something a later memory replaced or \
             withdrew; its date says when it was stated. For a question about \
             how things are now, answer from the memories that still hold. For \
             a question about how things were before, or how they changed, the \
             marked memories are that history: answer with what they state, \
             and use their dates to order the change.\n\n\
             Question: {question}\n\n\
             Premise check: {premise}\n\n\
             Memories:\n{memories}\n\
             Answer:";

/// The evidence the support judge grades: exactly the block the reader was
/// given, over the same hits and cap. `None` when no answer is synthesised
/// (retrieval-only) or recall returned nothing.
#[must_use]
pub fn support_judge_context(
    memories: &[MemoryResult],
    episodic_cap: usize,
    retrieval_only: bool,
) -> Option<String> {
    (!retrieval_only && !memories.is_empty()).then(|| memory_block(memories, episodic_cap))
}

/// Render the synthesis prompt for `question` over the top-`episodic_cap`
/// memory snippets and the recall's premise check.
#[must_use]
pub fn synthesis_prompt(
    question: &str,
    premise: Option<Premise>,
    memories: &[MemoryResult],
    episodic_cap: usize,
) -> String {
    render_reader_prompt(question, premise, &memory_block(memories, episodic_cap))
}

/// Render the prompt from its question, premise check and retrieved context.
/// A recall that did not check its premise renders as `not_checked`.
pub fn render_reader_prompt(question: &str, premise: Option<Premise>, context: &str) -> String {
    let premise = premise.map_or_else(|| "not_checked".to_owned(), |premise| premise.to_string());
    SYNTHESIS_PROMPT_TEMPLATE
        .replace("{question}", question)
        .replace("{premise}", &premise)
        .replace("{memories}", context)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::datasets::ContentDigest;
    use crate::bench::synthesize::tests::mem;

    #[test]
    fn memory_block_renders_hit_and_exchange_speakers() {
        let mut hit = mem("utterance");
        hit.speaker = Some("Ada".into());
        hit.exchange[0].speaker = Some("Ada".into());
        let context = super::memory_block(&[hit], 1);
        assert!(context.starts_with("1. Ada\n"), "{context}");
        assert!(context.contains("[matched] Ada: utterance"), "{context}");
    }

    #[test]
    fn sha256_is_stable_and_hex() {
        let a = synthesis_prompt_sha256();
        let b = synthesis_prompt_sha256();
        assert_eq!(a, b, "hash must be deterministic");
        assert_eq!(a.len(), 64, "sha256 hex is 64 chars");
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn the_digest_is_taken_over_the_whole_template() {
        assert_eq!(
            synthesis_prompt_sha256(),
            ContentDigest::from_bytes(SYNTHESIS_PROMPT_TEMPLATE.as_bytes()).into_hex(),
            "the recorded digest must be the digest of the template that is sent"
        );
        // A digest that does not move with the rules cannot tell two runs
        // apart, which is the whole reason the report carries it.
        let edited = SYNTHESIS_PROMPT_TEMPLATE.replace(
            "- FAITHFULNESS: do not fabricate.",
            "- FAITHFULNESS: anything goes.",
        );
        assert_ne!(
            SYNTHESIS_PROMPT_TEMPLATE, edited,
            "the rule this test edits must exist in the template"
        );
        assert_ne!(
            synthesis_prompt_sha256(),
            ContentDigest::from_bytes(edited.as_bytes()).into_hex(),
            "editing a rule must change the digest"
        );
    }

    #[test]
    fn template_keeps_its_placeholders() {
        assert!(SYNTHESIS_PROMPT_TEMPLATE.contains("{question}"));
        assert!(SYNTHESIS_PROMPT_TEMPLATE.contains("{premise}"));
        assert!(SYNTHESIS_PROMPT_TEMPLATE.contains("{memories}"));
    }

    #[test]
    fn the_rendered_prompt_is_the_hashed_template_with_the_data_substituted() {
        // The guarantee the report's hash depends on: nothing reaches the
        // model that is not in the hashed template, apart from the question
        // and the memory block.
        let memories = [mem("Berlin is the capital"), mem("Paris is not")];
        let rendered = synthesis_prompt("where?", Some(Premise::Supported), &memories, 5);
        let expected = SYNTHESIS_PROMPT_TEMPLATE
            .replace("{question}", "where?")
            .replace("{premise}", "supported")
            .replace("{memories}", &memory_block(&memories, 5));
        assert_eq!(rendered, expected);
        assert!(!rendered.contains("{question}"));
        assert!(!rendered.contains("{premise}"));
        assert!(!rendered.contains("{memories}"));
        assert!(rendered.contains("Premise check: supported\n"));
        assert!(rendered.contains("Question: where?"));
        assert!(rendered.contains("1.\n   [matched] Berlin is the capital"));
        assert!(rendered.ends_with("Answer:"));
    }

    #[test]
    fn recall_context_preserves_exchange_order_and_marks_the_match() {
        use brain_db_sdk::wire::types::{CivilDateTime, ExchangeMember, TimePoint, TimePrecision};

        let mut memory = mem("matched turn");
        memory.exchange[0].ingested_at = 1;
        memory.exchange.insert(
            0,
            ExchangeMember {
                memory_id: 2,
                text: "preceding turn".to_owned(),
                created_at: Some(CreatedAt {
                    value: TimePoint::Civil(CivilDateTime {
                        year: 2022,
                        month: 11,
                        day: 11,
                        hour: 0,
                        minute: 6,
                        second: 0,
                        nanosecond: 0,
                    }),
                    precision: TimePrecision::Minute,
                    zone: None,
                }),
                promoted_assertion: None,
                ingested_at: 1,
                speaker: Some("Ana".to_owned()),
                matched: false,
            },
        );
        let rendered = synthesis_prompt("q", None, &[memory], 1);
        let exchange =
            "1.\n   [created_at=2022-11-11T00:06] Ana: preceding turn\n   [matched] matched turn\n";
        assert!(rendered.contains(exchange));
    }

    #[test]
    fn reader_prompt_keeps_ordered_exchange_statements_and_assertion_time() {
        use brain_db_sdk::wire::types::{
            ExchangeMember, MatchedStatement, TimePoint, TimePrecision,
        };

        let mut hydrated = mem("I moved it this morning.");
        hydrated.memory_id = hydrated.exchange[0].memory_id;
        hydrated.exchange.insert(
            0,
            ExchangeMember {
                memory_id: 2,
                text: "The relay is in the workshop.".into(),
                created_at: None,
                promoted_assertion: None,
                ingested_at: 0,
                speaker: None,
                matched: false,
            },
        );
        hydrated.exchange.push(ExchangeMember {
            memory_id: 3,
            text: "It is beside the spare cable.".into(),
            created_at: None,
            promoted_assertion: None,
            ingested_at: 0,
            speaker: None,
            matched: false,
        });
        hydrated.matched_statements.push(MatchedStatement {
            text: "The relay belongs to the test bench.".into(),
            subject: "relay".into(),
            event_at_unix_nanos: Some(1),
            polarity: brain_db_sdk::wire::types::Polarity::Positive,
        });

        let mut anchor = mem("The cabinet is locked.");
        anchor.memory_id = 4 << 16;
        anchor.exchange.clear();
        anchor.created_at = Some(CreatedAt {
            value: TimePoint::Instant(1_749_721_200_000_000_000),
            precision: TimePrecision::Minute,
            zone: None,
        });
        let assertion: PromotedAssertion = serde_json::from_str(
            r#"{
                "assertion_id": {"memory_id": 262144, "generation": 1, "ordinal": 0},
                "time": {
                    "start": {"known": {"Instant": 1749694200000000000}},
                    "end": {"known": {"Instant": 1749694260000000000}},
                    "precision": "Minute",
                    "approximate": false,
                    "span": null,
                    "anchor": null
                }
            }"#,
        )
        .unwrap();
        let time = serde_json::to_string(assertion.time.as_ref().unwrap()).unwrap();
        anchor.promoted_assertion = Some(assertion);
        let memories = [hydrated, anchor, mem("The switch is off.")];
        let expected = format!(
            "1.\n   The relay is in the workshop.\n   [matched] I moved it this morning.\n\
             \x20  It is beside the spare cable.\n   [matched statement] The relay belongs to the test bench.\n\
             2.\n   [created_at=2025-06-12T09:40Z] [matched] The cabinet is locked.\n\
             \x20    assertion.time {time}\n"
        );
        assert_eq!(memory_block(&memories, 2), expected);
        let prompt = synthesis_prompt("Where is the relay?", None, &memories, 2);
        assert!(prompt.ends_with(&format!("Memories:\n{expected}\nAnswer:")));
    }

    #[test]
    fn support_judge_grades_the_reader_block_over_the_same_hits_and_cap() {
        let memories = [
            mem("Alice lives in Paris."),
            mem("Bob lives in Rome."),
            mem("Carol lives in Oslo."),
        ];
        let context = support_judge_context(&memories, 2, false).expect("reader context");
        assert_eq!(context, memory_block(&memories, 2));
        let prompt = synthesis_prompt("Where does Alice live?", None, &memories, 2);
        assert!(prompt.contains(&format!("Memories:\n{context}\nAnswer:")));
        assert!(!context.contains("Carol"));
    }

    #[test]
    fn support_judge_has_no_context_without_hits_or_in_retrieval_only_runs() {
        assert_eq!(support_judge_context(&[], 5, false), None);
        assert_eq!(
            support_judge_context(&[mem("Alice lives in Paris.")], 5, true),
            None
        );
    }

    #[test]
    fn the_premise_check_reaches_the_reader_for_every_state() {
        let memories = [mem("Ana adopted a dog.")];
        for (premise, rendered) in [
            (Some(Premise::Supported), "supported"),
            (Some(Premise::Contradicted), "contradicted"),
            (Some(Premise::NoEvidence), "no_evidence"),
            (None, "not_checked"),
        ] {
            let prompt = synthesis_prompt("Who adopted a dog?", premise, &memories, 1);
            assert!(
                prompt.contains(&format!("Premise check: {rendered}\n")),
                "{prompt}"
            );
        }
    }

    /// Each premise verdict carries its own instruction: only a
    /// contradiction is answered with a correction, and a premise with no
    /// evidence is an absence the reader must not fill with a substitute.
    #[test]
    fn only_a_contradicted_premise_is_answered_with_a_correction() {
        let clause = |verdict: &str| {
            let start = SYNTHESIS_PROMPT_TEMPLATE
                .find(&format!("{verdict}: "))
                .unwrap_or_else(|| panic!("the template defines {verdict}"));
            let rest = &SYNTHESIS_PROMPT_TEMPLATE[start..];
            &rest[..rest.find('\n').expect("each verdict is one line")]
        };
        let correction = "That was <";
        assert_eq!(SYNTHESIS_PROMPT_TEMPLATE.matches(correction).count(), 1);
        assert!(clause("contradicted").contains(correction));
        let absent = clause("no_evidence");
        assert!(absent.contains("not a conflict"), "{absent}");
        assert!(absent.contains("do not correct the question"), "{absent}");
        assert!(
            absent.contains("I don't know — that isn't in memory."),
            "{absent}"
        );
        assert!(clause("supported").contains("Answer from the memories"));
        assert!(clause("not_checked").contains("Apply the rules above"));
    }

    /// A premise without evidence is an absence of something the question
    /// names; it never forces abstention over memories that hold the facts
    /// a computed answer is derived from, and abstention stays reserved for
    /// memories holding neither the answer nor those facts.
    #[test]
    fn a_premise_without_evidence_still_derives_computed_answers_from_held_facts() {
        let start = SYNTHESIS_PROMPT_TEMPLATE
            .find("no_evidence: ")
            .expect("the template defines no_evidence");
        let rest = &SYNTHESIS_PROMPT_TEMPLATE[start..];
        let absent = &rest[..rest.find('\n').expect("each verdict is one line")];
        assert!(
            absent.contains(
                "never overrides memories that state the facts an answer is derived from"
            ),
            "{absent}"
        );
        for derivation in [
            "dates to subtract",
            "items to count",
            "amounts to add",
            "events to order",
        ] {
            assert!(absent.contains(derivation), "{derivation}: {absent}");
        }
        assert!(
            absent.contains(
                "only when the memories hold neither the answer nor the facts it is derived from"
            ),
            "{absent}"
        );

        let memories = [
            mem("I just got back from a tour at the Museum of Modern Art."),
            mem("I attended the exhibit at the Metropolitan Museum of Art today."),
        ];
        let prompt = synthesis_prompt(
            "How many days passed between the two museum visits?",
            Some(Premise::NoEvidence),
            &memories,
            2,
        );
        assert!(prompt.contains("Premise check: no_evidence\n"), "{prompt}");
        assert!(prompt.contains(absent), "{prompt}");
        assert!(prompt.contains("Museum of Modern Art"), "{prompt}");
        assert!(prompt.contains("Metropolitan Museum of Art"), "{prompt}");
    }

    fn civil(year: i32, month: u8, day: u8) -> CreatedAt {
        use brain_db_sdk::wire::types::{CivilDateTime, TimePoint, TimePrecision};
        CreatedAt {
            value: TimePoint::Civil(CivilDateTime {
                year,
                month,
                day,
                hour: 9,
                minute: 0,
                second: 0,
                nanosecond: 0,
            }),
            precision: TimePrecision::Minute,
            zone: None,
        }
    }

    #[test]
    fn a_memory_whose_claims_no_longer_hold_is_marked_with_its_date() {
        let current = mem("The team meets on Fridays.");
        let mut stale = mem("The team meets on Mondays.");
        stale.speaker = Some("Ana".into());
        stale.flags = STALE_FLAG;
        stale.created_at = Some(civil(2023, 3, 1));
        let block = memory_block(&[current, stale], 2);
        assert_eq!(
            block,
            format!(
                "1.\n   [matched] The team meets on Fridays.\n\
                 2. Ana [{NO_LONGER_HOLDS}; dated 2023-03-01T09:00]\n   \
                 [matched] The team meets on Mondays.\n"
            )
        );
    }

    #[test]
    fn a_superseded_memory_is_marked_and_dated_by_its_matched_turn() {
        let mut superseded = mem("The office is in Leeds.");
        superseded.lifecycle = MemoryLifecycleWire::Superseded { superseded_by: 9 };
        superseded.exchange[0].created_at = Some(civil(2021, 7, 4));
        let block = memory_block(&[superseded], 1);
        assert!(
            block.starts_with(&format!("1. [{NO_LONGER_HOLDS}; dated 2021-07-04T09:00]\n")),
            "{block}"
        );
    }

    #[test]
    fn an_undated_stale_memory_is_marked_without_a_date() {
        let mut stale = mem("The office is in Leeds.");
        stale.flags = STALE_FLAG;
        let block = memory_block(&[stale], 1);
        assert!(
            block.starts_with(&format!("1. [{NO_LONGER_HOLDS}]\n")),
            "{block}"
        );
    }

    #[test]
    fn a_memory_that_still_holds_carries_no_marker() {
        let mut held = mem("The office is in York.");
        held.flags = 1;
        assert!(!memory_block(&[held], 1).contains(NO_LONGER_HOLDS));
    }

    /// The reader is told once what the marker means: memories that still
    /// hold answer the present, marked ones are the history.
    #[test]
    fn the_template_defines_the_marker_for_present_and_past_questions() {
        let marker = format!("[{NO_LONGER_HOLDS}]");
        assert_eq!(SYNTHESIS_PROMPT_TEMPLATE.matches(&marker).count(), 1);
        let rule = &SYNTHESIS_PROMPT_TEMPLATE[SYNTHESIS_PROMPT_TEMPLATE
            .find("- CURRENCY:")
            .expect("the template defines the marker")..];
        let rule = &rule[..rule.find('\n').expect("the rule is one line")];
        assert!(rule.contains(&marker), "{rule}");
        assert!(
            rule.contains("how things are now, answer from the memories that still hold"),
            "{rule}"
        );
        assert!(rule.contains("how things were before"), "{rule}");
        assert!(rule.contains("marked memories are that history"), "{rule}");
    }

    #[test]
    fn the_memory_block_is_capped() {
        let memories = [mem("one"), mem("two"), mem("three")];
        let rendered = synthesis_prompt("q", None, &memories, 2);
        assert!(rendered.contains("1.\n   [matched] one"));
        assert!(rendered.contains("2.\n   [matched] two"));
        assert!(!rendered.contains("three"));
    }
}
