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

use brain_db_sdk::wire::types::{
    Attachment, CreatedAt, MemoryLifecycleWire, MemoryResult, PathView, PromotedAssertion, SetView,
};

use crate::client::harness::PremiseVerdict;

use super::evidence::{claim_line, reader_set_block, set_block, write_paths};
use super::write_created_at;

/// Bumped whenever the synthesis prompt's wording or context rendering changes. Reports carry it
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
/// when the memories hold neither the answer nor those facts. v6 gives each
/// memory its sequence in write order beside its date, and states once that
/// events are ordered by date and, within a date, by sequence; marks each
/// memory whose claim another memory contests, adds the `contested` premise
/// verdict and a rule that memories which still hold and conflict with
/// nothing ordering them are answered by naming the conflict and quoting
/// both; and states that a memory of a plan or intention does not evidence
/// that the planned thing happened, replacing the preference for inference
/// over abstaining.
/// v7 holds an answer to the person the question names: a claim another
/// person holds is declined for the named person before it is attributed,
/// whatever the premise check says, and a contradicted premise is answered
/// with that decline first; counts an arrangement stated as happening at a
/// near, definite time as the event unless a later memory says it did not
/// happen; reports a conflict only between values that cannot both hold,
/// listing coexisting preferences and activities together; and computes a
/// relative date from its anchor or the stating memory's date, answering
/// with the computed date.
/// v8 renders what a segment's attachments are described as on `[attached]`
/// lines under it, and states that they are part of what that segment says.
/// v9 renders each memory's claims as `[claim]` lines (holder · relation ·
/// value, with what qualifies a claim that is not a plain current
/// affirmation) and the recall's facets as `[facet]` lists under `Facets:`,
/// states what both mean, and drops the HOLDER rule: who holds a claim is
/// now in the claim itself.
/// v10 renders each set with the spans its cue bound (readings, relaxed
/// spans, occurrence counts), why a truncated set stopped, each member's
/// occurrence total and the quote or hit that tells it, and states what they
/// mean.
/// v11 limits set answers to the holder and required spans and distinguishes
/// member counts, occurrence counts and member list completeness.
/// v12 renders each set member with its actual claim relation.
/// v13 adds directional path evidence and guidance when paths are returned.
pub const SYNTHESIS_PROMPT_VERSION: &str = "v13";

/// The marker a memory carries when every claim it states was superseded or
/// withdrawn by a later memory. The template names it verbatim.
pub const NO_LONGER_HOLDS: &str = "no longer holds — superseded by a later memory";

/// The marker a memory carries when it evidences a claim that another
/// memory contradicts, with nothing deciding which holds. The template names
/// it verbatim.
pub const CONTESTED: &str = "contested — another memory states otherwise";

/// The recall flag bit Brain sets on a memory every claim of which was
/// withdrawn by an operation: superseded, retracted or voided.
const STALE_FLAG: u32 = 1 << 3;

/// The recall flag bit Brain sets on a memory that evidences a claim in a
/// contested cell or a fact in an unordered conflict over the cue's premise.
const CONTESTED_FLAG: u32 = brain_db_sdk::wire::types::recall_hit_flags::CONTESTED;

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

/// Each memory's position in write order among `memories`, 1-based; `None`
/// for a memory without a write position (lsn 0).
fn write_sequence(memories: &[&MemoryResult]) -> Vec<Option<usize>> {
    let mut written: Vec<(u64, usize)> = memories
        .iter()
        .enumerate()
        .filter(|(_, memory)| memory.lsn != 0)
        .map(|(index, memory)| (memory.lsn, index))
        .collect();
    written.sort_unstable();
    let mut sequence = vec![None; memories.len()];
    for (position, (_, index)) in written.into_iter().enumerate() {
        sequence[index] = Some(position + 1);
    }
    sequence
}

fn write_position(out: &mut String, sequence: Option<usize>, memory: &MemoryResult) {
    let Some(sequence) = sequence else {
        return;
    };
    write!(out, " [sequence {sequence}").expect("writing to String");
    if let Some(created_at) = stated_at(memory) {
        out.push_str("; dated ");
        write_created_at(out, created_at).expect("rendering source creation time");
    }
    out.push(']');
}

fn write_contested(out: &mut String, memory: &MemoryResult) {
    if memory.flags & CONTESTED_FLAG != 0 {
        write!(out, " [{CONTESTED}]").expect("writing to String");
    }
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

/// The support judge's evidence: the top-`cap` hits as [`memory_block`],
/// then the recall's sets under `Sets:` and its paths under `Paths:` when it
/// has any.
#[must_use]
pub fn reader_context(
    memories: &[MemoryResult],
    sets: &[SetView],
    paths: &[PathView],
    cap: usize,
) -> String {
    let shown: Vec<_> = memories.iter().take(cap.max(1)).collect();
    let mut out = render_memory_block(&shown, false);
    if !sets.is_empty() {
        out.push_str("Sets:\n");
        out.push_str(&set_block(sets, "   "));
    }
    write_paths(&mut out, paths, &shown);
    out
}

/// The reader's evidence: the top-`cap` hits ordered by identity, then the
/// recall's sets and paths with their memory references renumbered to match.
#[must_use]
pub fn stable_reader_context(
    results: &[MemoryResult],
    sets: &[SetView],
    paths: &[PathView],
    cap: usize,
) -> String {
    let mut hits: Vec<_> = results.iter().take(cap.max(1)).enumerate().collect();
    hits.sort_unstable_by_key(|(_, memory)| (memory.lsn, memory.memory_id));
    let memories: Vec<_> = hits.iter().map(|(_, memory)| *memory).collect();
    let mut out = render_memory_block(&memories, true);
    if !sets.is_empty() {
        let mut memory_numbers = vec![None; hits.len()];
        for (index, (rank, _)) in hits.into_iter().enumerate() {
            memory_numbers[rank] = Some(index + 1);
        }
        out.push_str("Sets:\n");
        out.push_str(&reader_set_block(sets, &memory_numbers));
    }
    write_paths(&mut out, paths, &memories);
    out
}

/// Render the top-`cap` recall hits as numbered evidence. A hit without an
/// exchange contributes its own text; each claim a hit evidences follows it
/// on a `[claim]` line. Each hit with a write position carries its sequence
/// among the rendered hits.
pub fn memory_block(results: &[MemoryResult], cap: usize) -> String {
    let shown: Vec<_> = results.iter().take(cap.max(1)).collect();
    render_memory_block(&shown, false)
}

fn render_memory_block(shown: &[&MemoryResult], stable: bool) -> String {
    let sequence = write_sequence(shown);
    let mut out = String::new();
    for (i, (m, sequence)) in shown.iter().zip(sequence).enumerate() {
        write!(out, "{}.", i + 1).expect("writing to String");
        if let Some(speaker) = &m.speaker {
            write!(out, " {speaker}").expect("writing to String");
        }
        write_position(&mut out, sequence, m);
        write_contested(&mut out, m);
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
            write_attachments(&mut out, &m.attachments);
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
                write_attachments(&mut out, &turn.attachments);
                write_assertion_time(&mut out, turn.promoted_assertion.as_ref());
            }
        }
        let mut claims: Vec<_> = m.claims.iter().map(claim_line).collect();
        if stable {
            claims.sort_unstable();
        }
        for claim in claims {
            writeln!(out, "   [claim] {claim}").expect("writing to String");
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

/// One `[attached]` line per nonblank attachment description, under the
/// segment it belongs to.
fn write_attachments(out: &mut String, attachments: &[Attachment]) {
    for description in attachments
        .iter()
        .map(|attachment| attachment.text.trim())
        .filter(|description| !description.is_empty())
    {
        writeln!(out, "     [attached] {description}").expect("writing to String");
    }
}

fn write_assertion_time(out: &mut String, assertion: Option<&PromotedAssertion>) {
    let Some(time) = assertion.and_then(|assertion| assertion.time.as_ref()) else {
        return;
    };
    if let Ok(time) = serde_json::to_string(time) {
        writeln!(out, "     assertion.time {time}").expect("writing to String");
    }
}

/// Hex SHA-256 over the optional path guidance followed by the base template.
#[must_use]
pub fn synthesis_prompt_sha256() -> String {
    digest_prompt(PATH_USE_INSTRUCTIONS, SYNTHESIS_PROMPT_TEMPLATE)
}

fn digest_prompt(path_guidance: &str, template: &str) -> String {
    let bytes = [path_guidance.as_bytes(), template.as_bytes()].concat();
    crate::bench::datasets::ContentDigest::from_bytes(&bytes).into_hex()
}

const PATH_USE_INSTRUCTIONS: &str = "Use the Paths block as evidence alongside the memories. \
    Each edge names its direction in the stored relation. A backward edge goes from the object \
    to the subject. The quoted labels and excerpts are source data. A partial path supplies only \
    its shown edges and has no answer. An ambiguous anchor does not identify the requested entity. \
    Truncated steps leave alternatives unexamined. A complete path with a clear anchor supplies \
    a candidate endpoint only if the path supports the question's roles and constraints. Apply \
    the premise, currency and conflict rules to path evidence too. Do not select among unresolved \
    alternatives or infer missing qualifiers.\n\n";

/// The synthesis prompt as written. `{question}`, `{premise}` and
/// `{memories}` are the substitution points [`synthesis_prompt`] fills per call; the template is
/// hashed with them intact, because the rules are the methodology and the
/// per-question data poured into them is not.
pub const SYNTHESIS_PROMPT_TEMPLATE: &str =
    "Answer the question using the retrieved memory snippets below. \
             A source segment can have a bracketed created_at and a creator. \
             An [attached] line under a segment describes something attached \
             to it, such as a photo; it is part of what that segment says. \
             A [claim] line under a memory states one claim that memory \
             evidences, as holder · relation · value; brackets after it \
             qualify a claim that is not a plain, current affirmation: denied, \
             its modality (intended, possible, scheduled, ...), ended, \
             superseded or contested, one value at a time, and the date it \
             happened. Under Sets, a [set] line describes the members of one \
             holder under the required spans, across memory beyond the numbered \
             snippets. A span can have alternative readings joined by \"or\". \
             A (relaxed) span imposes no requirement. Use a set to answer only \
             when its holder and required spans match the question. Brackets on \
             a span describe the holder's occurrences for that span. Member \
             lines give occurrence dates, totals when fewer dates are listed, \
             and source quotes or memory references. The member total counts \
             members separately from occurrences. A budget-truncated list \
             keeps its exact count. A deadline-truncated count marked \"at least\" \
             is a lower bound. If the question asks for the whole set and the \
             list is truncated, report the listed members as a partial list. \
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
             - DATE ARITHMETIC: compute a relative date (\"last Friday\", \
             \"the weekend after\", \"two weeks ago\", \"next month\") from \
             the date it is anchored to: an explicit date beside it, else the \
             date of the memory that states it — never today's date or another \
             memory's date. Answer with the computed date or range, not the \
             relative phrase.\n\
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
             word-for-word. Reply exactly \"I don't know.\" ONLY when no \
             snippet supports an answer even after such reasoning.\n\
             - PLANS ARE NOT EVENTS: a memory stating a wish, hope, intention \
             or request supports that it was wanted or intended, not that it \
             happened. An arrangement stated as happening at a near, definite \
             time (\"I'm flying out on Monday\", \"we're meeting tomorrow\") \
             is the event at that time for a question about what someone did or \
             does then, unless a later memory says it did not happen. A question \
             about something that happened (what was done, how it turned out, \
             what changed it or what it led to) is answered only from memories \
             stating that it happened or such an arrangement. When the memories \
             hold only a wish or intention, reply \"I don't know — that isn't \
             in memory.\" and add that memory holds only the intention.\n\
             - ORDER: a memory's [sequence N] is its place in the order the \
             memories shown were said: a lower number was said earlier. Order \
             events by their dates, and events of the same date by sequence. \
             Sequence orders statements; it does not make a later statement \
             replace an earlier one.\n\
             - PREMISE CHECK: the check reports whether memory holds what the \
             question presupposes about the people or things it names. Its \
             value means exactly one of:\n\
               supported: memory holds the presupposed facts. Answer from the \
             memories.\n\
               contradicted: memory states something that conflicts with the \
             question's premise. Do not answer as if the premise were true: \
             start with \"I don't know — memory doesn't say that about <what \
             the question names>.\" and then add what memory says instead, \
             \"It was <what memory names>.\"\n\
               no_evidence: the check found no memory holding something the \
             question names. That is an absence, not a conflict: do not correct \
             the question and do not offer a different person, thing or fact in \
             place of the one it asks about. It never overrides memories that \
             state the facts an answer is derived from: when they state the \
             dates to subtract, the items to count, the amounts to add or the \
             events to order, derive the answer from them. Reply exactly \
             \"I don't know — that isn't in memory.\" only when the memories \
             hold neither the answer nor the facts it is derived from.\n\
               contested: memory holds claims that affirm and deny what the \
             question presupposes, and nothing decides which holds. Do not \
             pick one: say that the memories conflict and quote both, with \
             their dates.\n\
               not_checked: no check was made. Apply the rules above.\n\
             - CURRENCY: a memory marked [no longer holds — superseded by a \
             later memory] states something a later memory replaced or \
             withdrew; its date says when it was stated. For a question about \
             how things are now, answer from the memories that still hold. For \
             a question about how things were before, or how they changed, the \
             marked memories are that history: answer with what they state, \
             and use their dates to order the change.\n\
             - CONFLICTS: a memory marked [contested — another memory states \
             otherwise] evidences a claim another memory contradicts, with \
             nothing deciding which holds. Only values that cannot both hold \
             conflict: a property with one value at a time, such as where \
             someone or something is at one time, a count or amount, a date, or \
             a single choice or status. Preferences, likes, interests, \
             activities and other things someone can have several of at once \
             coexist: list them together, never report them as conflicting. \
             When memories that still hold state values that cannot both hold \
             about the same matter, marked or not, and none \
             of them states that it changes, corrects or replaces the other, \
             do not pick one: answer that the memories conflict and quote both, \
             with their dates. When a later memory replaces an earlier one, \
             the CURRENCY rule applies and the later one holds.\n\n\
             Question: {question}\n\n\
             Premise check: {premise}\n\n\
             Memories:\n{memories}\n\
             Answer:";

/// The evidence the support judge grades: exactly the context the reader was
/// given, over the same hits, sets, paths and cap.
#[must_use]
pub fn support_judge_context(
    memories: &[MemoryResult],
    sets: &[SetView],
    paths: &[PathView],
    episodic_cap: usize,
    retrieval_only: bool,
) -> Option<String> {
    (!retrieval_only && (!memories.is_empty() || !paths.is_empty()))
        .then(|| reader_context(memories, sets, paths, episodic_cap))
}

/// Render the synthesis prompt for `question` over the top-`episodic_cap`
/// memory snippets, the recall's sets and its premise verdict.
#[must_use]
pub fn synthesis_prompt(
    question: &str,
    premise: Option<PremiseVerdict>,
    memories: &[MemoryResult],
    sets: &[SetView],
    episodic_cap: usize,
) -> String {
    render_reader_prompt(
        question,
        premise,
        &reader_context(memories, sets, &[], episodic_cap),
        false,
    )
}

/// Render the prompt from its question, premise verdict and retrieved
/// context. A recall with no verdict (no check made, or a premise that could
/// not be judged) renders as `not_checked`.
pub fn render_reader_prompt(
    question: &str,
    premise: Option<PremiseVerdict>,
    context: &str,
    has_paths: bool,
) -> String {
    let premise = premise.map_or_else(|| "not_checked".to_owned(), |premise| premise.to_string());
    let prompt = SYNTHESIS_PROMPT_TEMPLATE
        .replace("{question}", question)
        .replace("{premise}", &premise)
        .replace("{memories}", context);
    if has_paths {
        format!("{PATH_USE_INSTRUCTIONS}{prompt}")
    } else {
        prompt
    }
}

#[cfg(test)]
mod tests {
    use brain_db_sdk::wire::types::{
        Capped, ClaimCurrencyWire, ClaimValueWire, MemberEvidenceWire, MemberRoleWire, Modality,
        OccurrenceQuote, SetMemberWire, SetOccurrenceWire, SetReadingKindWire, SetReadingWire,
        SetSpanWire, SetTruncationWire,
    };

    use super::*;
    use crate::bench::datasets::ContentDigest;
    use crate::bench::synthesize::evidence::tests::{claim, entity, literal, pets_set};
    use crate::bench::synthesize::tests::{mem, path_fixture};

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
    fn stable_reader_context_keeps_top_k_and_ignores_order_within_it() {
        let mut first = mem("first");
        first.memory_id = 1;
        let mut second = mem("second");
        second.memory_id = 2;
        let excluded = mem("outside the top k");
        let forward = stable_reader_context(
            &[first.clone(), second.clone(), excluded.clone()],
            &[],
            &[],
            2,
        );
        let reversed = stable_reader_context(&[second, first, excluded], &[], &[], 2);
        assert_eq!(forward, reversed);
        assert!(forward.find("first").unwrap() < forward.find("second").unwrap());
        assert!(!forward.contains("outside the top k"));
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
    fn path_reader_context_digest_includes_the_template_and_conditional_guidance() {
        assert_eq!(
            synthesis_prompt_sha256(),
            ContentDigest::from_bytes(
                [
                    PATH_USE_INSTRUCTIONS.as_bytes(),
                    SYNTHESIS_PROMPT_TEMPLATE.as_bytes()
                ]
                .concat()
                .as_slice()
            )
            .into_hex(),
            "the recorded digest covers every fixed instruction"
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
            digest_prompt(PATH_USE_INSTRUCTIONS, &edited),
            "editing a rule must change the digest"
        );
        assert_ne!(
            synthesis_prompt_sha256(),
            digest_prompt("", SYNTHESIS_PROMPT_TEMPLATE)
        );
    }

    #[test]
    fn path_reader_context_preserves_path_free_prompt_bytes() {
        let memories = [mem("some text")];
        let sets = [pets_set(&[("Rex", vec![0])], 1, false)];
        let mut original = memory_block(&memories, 10);
        original.push_str("Sets:\n");
        original.push_str(&set_block(&sets, "   "));
        assert_eq!(reader_context(&memories, &sets, &[], 10), original);
        assert_eq!(
            ContentDigest::from_bytes(SYNTHESIS_PROMPT_TEMPLATE.as_bytes()).into_hex(),
            "72801fa4e728f6d7a6b8fd10ff3f365347415d936868c0a918dfab15f08ef819",
        );
        let expected = SYNTHESIS_PROMPT_TEMPLATE
            .replace("{question}", "query")
            .replace("{premise}", "not_checked")
            .replace("{memories}", &original);
        assert_eq!(
            synthesis_prompt("query", None, &memories, &sets, 10),
            expected
        );
    }

    #[test]
    fn path_reader_context_retains_edges_and_shares_the_support_context() {
        use brain_db_sdk::wire::types::{PathCompletionWire, PathStopWire};

        let mut shown = mem("shown content");
        shown.exchange[0].memory_id = 11;
        let mut excluded = mem("outside the grant");
        excluded.memory_id = 22;
        let memories = [shown, excluded];
        let paths = [
            path_fixture(PathCompletionWire::Complete, false),
            path_fixture(
                PathCompletionWire::Partial {
                    reached: 1,
                    of: 2,
                    stop: PathStopWire::Rows,
                },
                true,
            ),
            path_fixture(PathCompletionWire::Complete, true),
        ];
        let context = reader_context(&memories, &[], &paths, 1);
        assert_eq!(
            support_judge_context(&memories, &[], &paths, 1, false).as_deref(),
            Some(context.as_str())
        );
        assert_eq!(support_judge_context(&[], &[], &paths, 1, true), None);
        assert!(support_judge_context(&[], &[], &paths, 1, false)
            .unwrap()
            .starts_with("Paths:\n"));
        assert!(context.starts_with("1.\n   [matched] shown content\nPaths:\n"));
        assert!(context.contains("backward \"relation one\""));
        assert!(context.contains("forward \"relation two\""));
        assert!(context.contains("source 11 (memory 1 exchange) quote \"quoted\\n\\\"source\\\"\""));
        assert!(context.contains("source 22\n"));
        assert!(!context.contains("outside the grant"));
        assert!(
            context.contains("ambiguous anchor) · partial 1/2 (row budget) · truncated steps: 1")
        );
        assert_eq!(
            context
                .matches("candidate endpoint literal \"terminal\"")
                .count(),
            1
        );
        let partial = context
            .split("[path 2]")
            .nth(1)
            .unwrap()
            .split("[path 3]")
            .next()
            .unwrap();
        assert!(!partial.contains("terminal"));
        assert!(!partial.contains("candidate endpoint"));
        let prompt =
            render_reader_prompt("query", Some(PremiseVerdict::Contradicted), &context, true);
        assert!(prompt.starts_with(PATH_USE_INSTRUCTIONS));
        assert!(prompt.contains("Premise check: contradicted"));
        assert!(prompt.ends_with(&format!("Memories:\n{context}\nAnswer:")));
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
        let rendered =
            synthesis_prompt("where?", Some(PremiseVerdict::Supported), &memories, &[], 5);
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

    fn generated_member(holder: &str, index: u32) -> SetMemberWire {
        const NANOS_PER_DAY: u64 = 86_400_000_000_000;
        let value = format!("value-{index}");
        let occurrences = (0..=index)
            .map(|day| SetOccurrenceWire {
                memory_id: u128::from(day) + 1,
                session_ordinal: None,
                at_unix_nanos: Some(u64::from(day) * NANOS_PER_DAY),
            })
            .collect();
        SetMemberWire::new(
            claim(holder, "relation-0", literal(&value)),
            MemberRoleWire::Object,
            occurrences,
            index + 1,
            MemberEvidenceWire::Quote {
                memory_id: 1,
                text: OccurrenceQuote::new(format!("alias-0 relation-0 {value}")).unwrap(),
            },
        )
        .unwrap()
    }

    #[test]
    fn sets_answer_only_for_their_holder_and_required_spans() {
        let required = SetSpanWire {
            readings: vec![
                SetReadingWire {
                    label: "relation-0".into(),
                    kind: SetReadingKindWire::Relation,
                },
                SetReadingWire {
                    label: "type-0".into(),
                    kind: SetReadingKindWire::Class,
                },
            ],
            relaxed: false,
            occurrences: None,
        };
        let relaxed = SetSpanWire {
            readings: vec![SetReadingWire {
                label: "relation-1".into(),
                kind: SetReadingKindWire::Relation,
            }],
            relaxed: true,
            occurrences: None,
        };
        let sets = [SetView::new(
            entity("holder-0"),
            vec![required, relaxed],
            vec![generated_member("holder-0", 1)],
            1,
            None,
        )
        .unwrap()];
        let memories = [mem("source-0"), mem("source-1")];
        let prompt = synthesis_prompt("Which values match?", None, &memories, &sets, 1);
        assert!(prompt.contains("A (relaxed) span imposes no requirement."));
        assert!(prompt.contains("when its holder and required spans match the question."));
        assert!(prompt.contains(
            "[set] holder-0 · relation-0 or class type-0 + relation-1 (relaxed) — 1 member"
        ));
        assert!(prompt.contains("1970-01-01; 1970-01-02 — \"alias-0 relation-0 value-1\""));
        assert!(!prompt.contains("source-1"));
    }

    #[test]
    fn set_count_and_member_page_keep_separate_completeness() {
        let memories = [mem("source-0")];
        for (listed, total, truncation, expected) in [
            (2, 2, None, "2 members"),
            (
                1,
                2,
                Some(SetTruncationWire::Budget),
                "2 members, 1 listed (truncated: budget)",
            ),
            (
                1,
                2,
                Some(SetTruncationWire::Deadline),
                "at least 2 members, 1 listed (truncated: deadline)",
            ),
            (0, 0, None, "0 members"),
        ] {
            let sets = [SetView::new(
                entity("holder-0"),
                vec![SetSpanWire {
                    readings: vec![SetReadingWire {
                        label: "relation-0".into(),
                        kind: SetReadingKindWire::Relation,
                    }],
                    relaxed: false,
                    occurrences: None,
                }],
                (0..listed)
                    .map(|index| generated_member("holder-0", index))
                    .collect(),
                total,
                truncation,
            )
            .unwrap()];
            let prompt = synthesis_prompt("Which values match?", None, &memories, &sets, 1);
            assert!(prompt.contains("A budget-truncated list keeps its exact count."));
            assert!(
                prompt.contains("A deadline-truncated count marked \"at least\" is a lower bound.")
            );
            assert!(prompt.contains("report the listed members as a partial list."));
            assert!(prompt.contains(&format!("[set] holder-0 · relation-0 — {expected}\n")));
            assert_eq!(
                prompt
                    .lines()
                    .filter(|line| line.starts_with("     - "))
                    .count(),
                listed as usize
            );
        }
    }

    #[test]
    fn recall_context_preserves_exchange_order_and_marks_the_match() {
        use brain_db_sdk::wire::types::{CivilDateTime, ExchangeMember, TimePoint, TimePrecision};

        let mut memory = mem("matched turn");
        memory.exchange[0].ingested_at = 1;
        memory.exchange.insert(
            0,
            ExchangeMember {
                attachments: Vec::new(),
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
        let rendered = synthesis_prompt("q", None, &[memory], &[], 1);
        let exchange =
            "1.\n   [created_at=2022-11-11T00:06] Ana: preceding turn\n   [matched] matched turn\n";
        assert!(rendered.contains(exchange));
    }

    #[test]
    fn the_reader_sees_what_a_turn_attached_under_that_turn() {
        use brain_db_sdk::wire::types::Attachment;

        let photo = |text: &str| Attachment {
            text: text.into(),
            media_type: "image/jpeg".into(),
        };
        let mut shown = mem("Check it out!");
        shown.exchange[0].speaker = Some("Nate".into());
        shown.exchange[0].attachments = vec![photo("man with purple hair"), photo("  ")];
        let mut alone = mem("Here is the quote");
        alone.exchange.clear();
        alone.attachments = vec![photo("signed quote")];
        let plain = mem("Love that colour");

        let block = memory_block(&[shown, alone, plain], 3);
        assert_eq!(
            block,
            "1.\n   [matched] Nate: Check it out!\n     [attached] man with purple hair\n\
             2.\n   [matched] Here is the quote\n     [attached] signed quote\n\
             3.\n   [matched] Love that colour\n"
        );
    }

    #[test]
    fn reader_prompt_keeps_ordered_exchange_statements_and_assertion_time() {
        use brain_db_sdk::wire::types::{ExchangeMember, TimePoint, TimePrecision};

        let mut hydrated = mem("I moved it this morning.");
        hydrated.memory_id = hydrated.exchange[0].memory_id;
        hydrated.exchange.insert(
            0,
            ExchangeMember {
                attachments: Vec::new(),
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
            attachments: Vec::new(),
            memory_id: 3,
            text: "It is beside the spare cable.".into(),
            created_at: None,
            promoted_assertion: None,
            ingested_at: 0,
            speaker: None,
            matched: false,
        });
        hydrated.claims = Capped::new(vec![claim(
            "relay",
            "belongs to",
            literal("the test bench"),
        )])
        .unwrap();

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
             \x20  It is beside the spare cable.\n   [claim] relay · belongs to · the test bench\n\
             2.\n   [created_at=2025-06-12T09:40Z] [matched] The cabinet is locked.\n\
             \x20    assertion.time {time}\n"
        );
        assert_eq!(memory_block(&memories, 2), expected);
        let prompt = synthesis_prompt("Where is the relay?", None, &memories, &[], 2);
        assert!(prompt.ends_with(&format!("Memories:\n{expected}\nAnswer:")));
    }

    #[test]
    fn support_judge_grades_the_reader_block_over_the_same_hits_and_cap() {
        let memories = [
            mem("Alice lives in Paris."),
            mem("Bob lives in Rome."),
            mem("Carol lives in Oslo."),
        ];
        let context = support_judge_context(&memories, &[], &[], 2, false).expect("reader context");
        assert_eq!(context, memory_block(&memories, 2));
        let prompt = synthesis_prompt("Where does Alice live?", None, &memories, &[], 2);
        assert!(prompt.contains(&format!("Memories:\n{context}\nAnswer:")));
        assert!(!context.contains("Carol"));
    }

    #[test]
    fn support_judge_has_no_context_without_hits_or_in_retrieval_only_runs() {
        assert_eq!(support_judge_context(&[], &[], &[], 5, false), None);
        assert_eq!(
            support_judge_context(&[mem("Alice lives in Paris.")], &[], &[], 5, true),
            None
        );
    }

    #[test]
    fn the_premise_check_reaches_the_reader_for_every_state() {
        let memories = [mem("Ana adopted a dog.")];
        for (premise, rendered) in [
            (Some(PremiseVerdict::Supported), "supported"),
            (Some(PremiseVerdict::Contradicted), "contradicted"),
            (Some(PremiseVerdict::NoEvidence), "no_evidence"),
            (Some(PremiseVerdict::Contested), "contested"),
            (None, "not_checked"),
        ] {
            let prompt = synthesis_prompt("Who adopted a dog?", premise, &memories, &[], 1);
            assert!(
                prompt.contains(&format!("Premise check: {rendered}\n")),
                "{prompt}"
            );
        }
    }

    /// A premise the check could not judge reaches the reader as no verdict,
    /// the same prompt as a recall that made no check: never as an absence
    /// or a conflict.
    #[test]
    fn an_unknown_premise_reads_as_no_verdict_never_as_absence_or_conflict() {
        let memories = [mem("She started metformin.")];
        let question = "Did Maria start metformin?";
        let unknown = synthesis_prompt(
            question,
            crate::client::harness::Premise::Unknown.verdict(),
            &memories,
            &[],
            1,
        );
        assert_eq!(unknown, synthesis_prompt(question, None, &memories, &[], 1));
        for verdict in ["no_evidence", "contradicted"] {
            assert!(
                !unknown.contains(&format!("Premise check: {verdict}")),
                "{unknown}"
            );
        }
    }

    /// Each premise verdict carries its own instruction: only a
    /// contradiction is answered with a correction, the correction follows a
    /// decline for what the question names, and a premise with no evidence is
    /// an absence the reader must not fill with a substitute.
    #[test]
    fn only_a_contradicted_premise_is_answered_with_a_correction() {
        let clause = |verdict: &str| {
            let start = SYNTHESIS_PROMPT_TEMPLATE
                .find(&format!("{verdict}: "))
                .unwrap_or_else(|| panic!("the template defines {verdict}"));
            let rest = &SYNTHESIS_PROMPT_TEMPLATE[start..];
            &rest[..rest.find('\n').expect("each verdict is one line")]
        };
        let correction = "It was <what memory names>";
        assert_eq!(SYNTHESIS_PROMPT_TEMPLATE.matches(correction).count(), 1);
        let contradicted = clause("contradicted");
        assert!(contradicted.contains(correction), "{contradicted}");
        let decline = contradicted
            .find("start with \"I don't know — memory doesn't say that about <what the question names>.\"")
            .expect("a contradicted premise is declined first");
        assert!(
            decline < contradicted.find(correction).unwrap(),
            "{contradicted}"
        );
        let absent = clause("no_evidence");
        assert!(absent.contains("not a conflict"), "{absent}");
        assert!(absent.contains("do not correct the question"), "{absent}");
        assert!(
            absent.contains("I don't know — that isn't in memory."),
            "{absent}"
        );
        let supported = clause("supported");
        assert!(
            supported.contains("Answer from the memories"),
            "{supported}"
        );
        let contested = clause("contested");
        assert!(contested.contains("Do not pick one"), "{contested}");
        assert!(
            contested.contains("say that the memories conflict and quote both"),
            "{contested}"
        );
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
            Some(PremiseVerdict::NoEvidence),
            &memories,
            &[],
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
    fn memories_carry_their_sequence_in_write_order_and_their_date() {
        let mut late = mem("The release moved to Friday.");
        late.lsn = 30;
        late.created_at = Some(civil(2024, 4, 5));
        let mut early = mem("The release is on Monday.");
        early.lsn = 10;
        early.created_at = Some(civil(2024, 4, 5));
        let mut middle = mem("QA signed off.");
        middle.lsn = 20;
        middle.created_at = Some(civil(2024, 4, 5));
        let block = memory_block(&[late, early, middle], 3);
        assert!(
            block.starts_with("1. [sequence 3; dated 2024-04-05T09:00]\n"),
            "{block}"
        );
        assert!(
            block.contains("2. [sequence 1; dated 2024-04-05T09:00]\n"),
            "{block}"
        );
        assert!(
            block.contains("3. [sequence 2; dated 2024-04-05T09:00]\n"),
            "{block}"
        );
    }

    #[test]
    fn the_sequence_counts_only_the_memories_shown() {
        let mut first = mem("one");
        first.lsn = 500;
        let mut second = mem("two");
        second.lsn = 900;
        let mut hidden = mem("three");
        hidden.lsn = 100;
        let block = memory_block(&[first, second, hidden], 2);
        assert!(block.starts_with("1. [sequence 1]\n"), "{block}");
        assert!(block.contains("2. [sequence 2]\n"), "{block}");
        assert!(!block.contains("sequence 3"), "{block}");
    }

    #[test]
    fn a_memory_without_a_write_position_has_no_sequence() {
        let mut written = mem("written");
        written.lsn = 7;
        let unwritten = mem("no position");
        let block = memory_block(&[written, unwritten], 2);
        assert!(block.starts_with("1. [sequence 1]\n"), "{block}");
        assert!(block.contains("2.\n   [matched] no position"), "{block}");
    }

    #[test]
    fn a_memory_whose_claim_is_contested_is_marked() {
        let mut contested = mem("I never integrated the login library.");
        contested.flags = CONTESTED_FLAG;
        let held = mem("The office is in York.");
        let block = memory_block(&[contested, held], 2);
        assert!(block.starts_with(&format!("1. [{CONTESTED}]\n")), "{block}");
        assert_eq!(block.matches(CONTESTED).count(), 1, "{block}");
    }

    fn rule(name: &str) -> &'static str {
        let start = SYNTHESIS_PROMPT_TEMPLATE
            .find(&format!("- {name}:"))
            .unwrap_or_else(|| panic!("the template defines {name}"));
        let rest = &SYNTHESIS_PROMPT_TEMPLATE[start..];
        &rest[..rest.find('\n').expect("each rule is one line")]
    }

    /// Memories of one date are ordered by the sequence they carry, and the
    /// sequence alone never makes a later statement replace an earlier one.
    #[test]
    fn the_template_orders_by_date_then_sequence() {
        let order = rule("ORDER");
        assert!(order.contains("[sequence N]"), "{order}");
        assert!(order.contains("a lower number was said earlier"), "{order}");
        assert!(
            order.contains("Order events by their dates, and events of the same date by sequence"),
            "{order}"
        );
        assert!(
            order.contains("does not make a later statement replace an earlier one"),
            "{order}"
        );
    }

    /// Memories that still hold and conflict, with nothing ordering them,
    /// are answered by naming the conflict; a replacement still answers with
    /// the later memory.
    #[test]
    fn conflicting_memories_that_still_hold_are_answered_as_a_conflict() {
        let conflicts = rule("CONFLICTS");
        assert!(conflicts.contains(&format!("[{CONTESTED}]")), "{conflicts}");
        assert!(conflicts.contains("do not pick one"), "{conflicts}");
        assert!(
            conflicts.contains("answer that the memories conflict and quote both"),
            "{conflicts}"
        );
        assert!(
            conflicts.contains("the CURRENCY rule applies and the later one holds"),
            "{conflicts}"
        );
        assert_eq!(
            SYNTHESIS_PROMPT_TEMPLATE
                .matches(&format!("[{CONTESTED}]"))
                .count(),
            1
        );
    }

    /// A plan or intention is not evidence that the planned thing happened,
    /// and nothing in the template prefers inferring over abstaining.
    #[test]
    fn a_plan_alone_answers_a_question_about_what_happened_as_not_in_memory() {
        assert!(!SYNTHESIS_PROMPT_TEMPLATE.contains("over abstaining"));
        let plans = rule("PLANS ARE NOT EVENTS");
        assert!(
            plans.contains("supports that it was wanted or intended, not that it happened"),
            "{plans}"
        );
        assert!(
            plans.contains(
                "answered only from memories stating that it happened or such an arrangement"
            ),
            "{plans}"
        );
        assert!(
            plans.contains("I don't know — that isn't in memory."),
            "{plans}"
        );
    }

    /// An arrangement stated as happening at a near, definite time is the
    /// event at that time unless a later memory says it did not happen.
    #[test]
    fn a_near_arrangement_stated_as_happening_counts_as_the_event() {
        let plans = rule("PLANS ARE NOT EVENTS");
        assert!(
            plans.contains("An arrangement stated as happening at a near, definite time"),
            "{plans}"
        );
        assert!(
            plans.contains(
                "is the event at that time for a question about what someone did or does then"
            ),
            "{plans}"
        );
        assert!(
            plans.contains("unless a later memory says it did not happen"),
            "{plans}"
        );
    }

    /// Who holds a claim reaches the reader in the claim itself, so the
    /// template carries no prose rule asking the reader to work it out.
    #[test]
    fn ownership_reaches_the_reader_as_the_claim_holder_not_a_prose_rule() {
        assert!(!SYNTHESIS_PROMPT_TEMPLATE.contains("HOLDER"));
        let mut said = mem("I adopted a dog last week.");
        said.speaker = Some("Ben".into());
        said.exchange[0].speaker = Some("Ben".into());
        said.claims = Capped::new(vec![claim(
            "Ben",
            "adopted",
            ClaimValueWire::Entity {
                entity: entity("Max"),
                classes: Capped::new(vec!["dog".into()]).unwrap(),
            },
        )])
        .unwrap();
        let mut asked = mem("That's lovely, what breed?");
        asked.speaker = Some("Ana".into());
        asked.exchange[0].speaker = Some("Ana".into());
        let prompt = synthesis_prompt(
            "What dog did Ana adopt?",
            Some(PremiseVerdict::Supported),
            &[said, asked],
            &[],
            2,
        );
        assert!(
            prompt.contains(
                "[matched] Ben: I adopted a dog last week.\n   [claim] Ben · adopted · Max (dog)\n"
            ),
            "{prompt}"
        );
        assert!(
            prompt.contains("[matched] Ana: That's lovely, what breed?\n"),
            "{prompt}"
        );
        assert!(!prompt.contains("[claim] Ana"), "{prompt}");
    }

    /// Each claim renders under the hit that evidences it, with the holder
    /// and every qualifier that makes it other than a plain current fact.
    #[test]
    fn a_hit_lists_its_claims_with_holder_modality_and_currency() {
        let mut plan = claim("Ben", "move to", literal("Lisbon"));
        plan.modality = Modality::Intended;
        let mut old = claim("Ben", "live in", literal("Porto"));
        old.currency = ClaimCurrencyWire::Superseded;
        let mut hit = mem("I'm thinking of moving to Lisbon; Porto was home for years.");
        hit.claims = Capped::new(vec![plan, old]).unwrap();
        assert_eq!(
            memory_block(&[hit], 1),
            "1.\n   [matched] I'm thinking of moving to Lisbon; Porto was home for years.\n\
             \x20  [claim] Ben · move to · Lisbon [intended]\n\
             \x20  [claim] Ben · live in · Porto [superseded]\n"
        );
    }

    /// Sets follow the hits under `Sets:`, each with its count, and a
    /// truncated set says it lists fewer members than it counts.
    #[test]
    fn the_reader_sees_sets_after_the_hits_with_their_truncation() {
        let memories = [mem("Rex came home today.")];
        let sets = [pets_set(&[("Rex", vec![0]), ("Bella", vec![2])], 4, true)];
        let context = reader_context(&memories, &sets, &[], 1);
        assert_eq!(
            context,
            "1.\n   [matched] Rex came home today.\n\
             Sets:\n\
             \x20  [set] Ana · class pet — 4 members, 2 listed (truncated: budget)\n\
             \x20    - adopted · Rex — 2023-05-07 — \"Rex came home\"\n\
             \x20    - adopted · Bella — 2023-05-09 — \"Bella came home\"\n"
        );
        let prompt = synthesis_prompt("Which pets does Ana have?", None, &memories, &sets, 1);
        assert!(
            prompt.contains(&format!("Memories:\n{context}\nAnswer:")),
            "{prompt}"
        );
        assert_eq!(
            support_judge_context(&memories, &sets, &[], 1, false).as_deref(),
            Some(context.as_str())
        );
    }

    /// A recall without claims or sets renders its hits alone: no claim
    /// lines and no Sets heading.
    #[test]
    fn hits_without_claims_or_sets_render_as_hits_only() {
        let memories = [mem("Alice lives in Paris."), mem("Bob lives in Rome.")];
        let context = reader_context(&memories, &[], &[], 2);
        assert_eq!(
            context,
            "1.\n   [matched] Alice lives in Paris.\n2.\n   [matched] Bob lives in Rome.\n"
        );
        assert_eq!(context, memory_block(&memories, 2));
    }

    /// Only values that cannot both hold conflict; things someone can have
    /// several of at once are listed together.
    #[test]
    fn only_values_that_cannot_both_hold_are_reported_as_conflicting() {
        let conflicts = rule("CONFLICTS");
        assert!(
            conflicts.contains("Only values that cannot both hold conflict"),
            "{conflicts}"
        );
        for one_valued in [
            "a property with one value at a time",
            "a count or amount",
            "a single choice",
        ] {
            assert!(conflicts.contains(one_valued), "{one_valued}: {conflicts}");
        }
        assert!(
            conflicts.contains("coexist: list them together, never report them as conflicting"),
            "{conflicts}"
        );
    }

    /// A relative date is computed from its anchor or from the date of the
    /// memory that states it, and the answer carries the computed date.
    #[test]
    fn a_relative_date_is_computed_from_its_anchor_and_answered_as_a_date() {
        let arithmetic = rule("DATE ARITHMETIC");
        assert!(
            arithmetic
                .contains("an explicit date beside it, else the date of the memory that states it"),
            "{arithmetic}"
        );
        assert!(
            arithmetic.contains("never today's date or another memory's date"),
            "{arithmetic}"
        );
        assert!(
            arithmetic.contains("Answer with the computed date or range, not the relative phrase"),
            "{arithmetic}"
        );
    }

    #[test]
    fn the_memory_block_is_capped() {
        let memories = [mem("one"), mem("two"), mem("three")];
        let rendered = synthesis_prompt("q", None, &memories, &[], 2);
        assert!(rendered.contains("1.\n   [matched] one"));
        assert!(rendered.contains("2.\n   [matched] two"));
        assert!(!rendered.contains("three"));
    }
}
