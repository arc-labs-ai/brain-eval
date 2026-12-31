//! Typed recall dispatch and optional passage synthesis.

pub mod evidence;
pub mod prompt;
mod typed_result;

pub use typed_result::{ReplayError, TypedAnswer};

/// Evaluator input selected before invoking a passage renderer.
pub enum ReaderInput<'a> {
    /// A recall with optional discovery context.
    Passages(&'a RecallOutcome),
    /// A typed publication or an explicit failure to obtain one.
    Typed(Result<TypedAnswer, ReplayError>),
}

impl<'a> ReaderInput<'a> {
    /// Select the native checked result or the passage reader for this recall.
    pub fn for_recall(outcome: &'a RecallOutcome) -> Self {
        if let Some(denial) = &outcome.denial {
            return Self::Typed(Ok(TypedAnswer::from_denial(denial.clone())));
        }
        TypedAnswer::from_checked(outcome)
            .map_or(Self::Passages(outcome), |answer| Self::Typed(Ok(answer)))
    }
}

/// A reader result with its authority and supporting evidence intact.
#[derive(Debug)]
pub enum ReaderAnswer {
    /// A discovery answer derived from optional passages.
    Discovery(SynthOutput),
    /// The typed disposition or replay diagnostic.
    Typed(Result<TypedAnswer, ReplayError>),
}

impl ReaderAnswer {
    /// Candidate text for answer grading.
    pub fn answer(&self) -> Option<&str> {
        match self {
            Self::Discovery(output) => Some(&output.answer),
            Self::Typed(Ok(output)) => output.answer(),
            Self::Typed(Err(_)) => None,
        }
    }
}

/// Dispatch a recall before applying any passage cap or invoking a renderer.
pub async fn read_answer(
    input: ReaderInput<'_>,
    question: &str,
    qtype: QuestionType,
    episodic_cap: usize,
    #[cfg(feature = "live-llm")] synth: Option<&LlmSynthesizer>,
) -> ReaderAnswer {
    let outcome = match input {
        ReaderInput::Typed(output) => return ReaderAnswer::Typed(output),
        ReaderInput::Passages(outcome) => outcome,
    };
    #[cfg(feature = "live-llm")]
    if let Some(synth) = synth {
        return ReaderAnswer::Discovery(
            synth
                .synthesize(question, outcome, qtype, episodic_cap)
                .await,
        );
    }
    ReaderAnswer::Discovery(SynthOutput {
        answer: synthesize_answer(question, outcome, qtype, episodic_cap),
        tokens: None,
        reader_context_tokens: 0,
    })
}

use std::fmt::Write as _;

use brain_db_sdk::wire::types::{
    CheckedAnswerWire, CivilDateTime, CreatedAt, MemoryResult, TimePoint, TimePrecision, Zone,
};

use crate::client::harness::RecallOutcome;
use crate::domain::QuestionType;
#[cfg(feature = "live-llm")]
use crate::llm::{LlmClient, LlmClientConfigError, ProviderBinding};

/// Sentinel answer for "no answer available".
const DONT_KNOW: &str = "I don't know.";

/// The verified typed projection and its delivered citing memories for support grading.
pub fn checked_support_context(outcome: &RecallOutcome, retrieval_only: bool) -> Option<String> {
    if retrieval_only || outcome.denial.is_some() {
        return None;
    }
    let answer = outcome.verified_checked_answer()?;
    let mut context = serde_json::to_string(answer).expect("serializing admitted checked evidence");
    context.push('\n');
    for hit in &outcome.memories {
        let cites = |ids: &[u128]| ids.contains(&hit.memory_id);
        let cited = match answer {
            CheckedAnswerWire::Value { row } => cites(&row.sources),
            CheckedAnswerWire::List { rows } => rows.iter().any(|row| cites(&row.sources)),
            CheckedAnswerWire::Count { sources, .. } => cites(sources),
            _ => false,
        };
        if cited {
            writeln!(context, "Source {}", hit.memory_id).expect("writing to String");
            context.push_str(&prompt::memory_block(std::slice::from_ref(hit), 1));
        }
    }
    Some(context)
}

/// A synthesized answer and the harness-side LLM tokens it cost.
///
/// The cost travels with the answer rather than accumulating on the
/// synthesizer because the runner answers questions concurrently: a shared
/// counter read after the fact cannot say which question spent what.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SynthOutput {
    /// The candidate answer the judge will grade.
    pub answer: String,
    /// Provider-reported tokens spent composing it. `None` when no LLM ran
    /// (heuristic path, or an abstention that needs no call) or when the
    /// provider reported no usable `usage` — never read as zero.
    pub tokens: Option<u64>,
    /// Tokens in the reader memory block using o200k_base.
    pub reader_context_tokens: u64,
}

/// Build a candidate answer from a RECALL outcome (heuristic path).
///
/// Render the top-`cap` memories and the claims each evidences, or abstain
/// when no memories were returned.
#[must_use]
pub fn synthesize_answer(
    question: &str,
    outcome: &RecallOutcome,
    qtype: QuestionType,
    episodic_cap: usize,
) -> String {
    let _ = (question, qtype); // reserved; the shape decides the branch

    if outcome.memories.is_empty() {
        return DONT_KNOW.to_owned();
    }
    numbered_block(&outcome.memories, episodic_cap)
}

fn numbered_block(results: &[MemoryResult], cap: usize) -> String {
    let n = results.len().min(cap.max(1));
    let mut out = String::new();
    for (i, m) in results.iter().take(n).enumerate() {
        if i > 0 {
            out.push('\n');
        }
        write!(out, "{}. {}", i + 1, m.text).expect("writing to String");
        for claim in &m.claims {
            write!(out, "\n   {}", evidence::claim_line(claim)).expect("writing to String");
        }
    }
    out
}

const NANOS_PER_SECOND: i128 = 1_000_000_000;
const SECONDS_PER_DAY: i128 = 86_400;

fn write_created_at(out: &mut String, created_at: &CreatedAt) -> std::fmt::Result {
    let offset = match &created_at.zone {
        Some(Zone::Offset(offset)) => Some(offset.seconds_east()),
        _ => None,
    };
    let (date, clock) = match created_at.value {
        TimePoint::Civil(dt) => {
            let CivilDateTime {
                year,
                month,
                day,
                hour,
                minute,
                second,
                nanosecond,
            } = dt;
            (
                [i128::from(year), i128::from(month), i128::from(day)],
                [
                    i128::from(hour),
                    i128::from(minute),
                    i128::from(second),
                    i128::from(nanosecond),
                ],
            )
        }
        TimePoint::Instant(nanos) => {
            let seconds = nanos.div_euclid(NANOS_PER_SECOND) + i128::from(offset.unwrap_or(0));
            let clock = seconds.rem_euclid(SECONDS_PER_DAY);
            (
                civil_date(seconds.div_euclid(SECONDS_PER_DAY)),
                [
                    clock / 3600,
                    clock / 60 % 60,
                    clock % 60,
                    nanos.rem_euclid(NANOS_PER_SECOND),
                ],
            )
        }
    };
    let [year, month, day] = date;
    let [hour, minute, second, nanosecond] = clock;
    if (0..=9999).contains(&year) {
        write!(out, "{year:04}")?;
    } else {
        write!(out, "{year:+07}")?;
    }
    match created_at.precision {
        TimePrecision::Year => {}
        TimePrecision::Season | TimePrecision::Month => write!(out, "-{month:02}")?,
        _ => write!(out, "-{month:02}-{day:02}")?,
    }
    match created_at.precision {
        TimePrecision::PartOfDay | TimePrecision::Hour => write!(out, "T{hour:02}")?,
        TimePrecision::Minute => write!(out, "T{hour:02}:{minute:02}")?,
        TimePrecision::Second => write!(out, "T{hour:02}:{minute:02}:{second:02}")?,
        TimePrecision::Nanos => write!(out, "T{hour:02}:{minute:02}:{second:02}.{nanosecond:09}")?,
        _ => {}
    }
    match offset {
        None if matches!(created_at.value, TimePoint::Instant(_)) => out.push('Z'),
        Some(0) => out.push('Z'),
        Some(offset) => {
            let sign = if offset < 0 { '-' } else { '+' };
            let seconds = offset.unsigned_abs();
            write!(out, "{sign}{:02}:{:02}", seconds / 3600, seconds / 60 % 60)?;
            if seconds % 60 != 0 {
                write!(out, ":{:02}", seconds % 60)?;
            }
        }
        None => {}
    }
    if let Some(Zone::Iana(zone)) = &created_at.zone {
        write!(out, " ({zone})")?;
    }
    match created_at.precision {
        TimePrecision::Season => out.push_str(" (season precision)"),
        TimePrecision::Week => out.push_str(" (week precision)"),
        TimePrecision::PartOfDay => out.push_str(" (part-of-day precision)"),
        _ => {}
    }
    Ok(())
}

fn civil_date(unix_days: i128) -> [i128; 3] {
    let shifted = unix_days + 719_468;
    let era = shifted.div_euclid(146_097);
    let day_of_era = shifted.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_from_march = (5 * day_of_year + 2) / 153;
    let month = (month_from_march + 2) % 12 + 1;
    let day = day_of_year - (153 * month_from_march + 2) / 5 + 1;
    let year = year_of_era + era * 400 + i128::from(month <= 2);
    [year, month, day]
}

/// LLM answer synthesizer for the episodic path. Compiled only under
/// `live-llm`; grounded answers and abstentions bypass it entirely
/// (the stored value / honest decline is already the answer).
#[cfg(feature = "live-llm")]
pub struct LlmSynthesizer {
    client: std::sync::Arc<LlmClient>,
    warned: std::sync::atomic::AtomicBool,
}

#[cfg(feature = "live-llm")]
impl LlmSynthesizer {
    /// Build from `env`. A valid model without a provider key returns `Ok(None)`.
    /// Model overridable via `BRAIN_EVAL_SYNTH_MODEL`.
    pub fn from_environment(
        env: &crate::client::Environment,
    ) -> Result<Option<Self>, LlmClientConfigError> {
        Ok(LlmClient::from_environment("BRAIN_EVAL_SYNTH_MODEL", env)?
            .map(|client| Self::with_client(std::sync::Arc::new(client))))
    }

    /// Build from resolved configuration. An absent binding selects heuristic synthesis.
    pub fn from_binding(
        binding: Option<&ProviderBinding>,
    ) -> Result<Option<Self>, LlmClientConfigError> {
        Ok(binding
            .cloned()
            .map(LlmClient::from_binding)
            .transpose()?
            .map(|client| Self::with_client(std::sync::Arc::new(client))))
    }

    /// Enable retry observations for the configured provider client.
    pub fn observe_retries(&mut self, journal: crate::run::Journal) {
        self.client = std::sync::Arc::new(self.client.observing_retries(journal));
    }

    /// Share the run's provider limiter.
    pub fn limit_provider(&mut self, limiter: crate::llm::ProviderLimiter) {
        self.client = std::sync::Arc::new(self.client.limited(limiter));
    }

    /// Share the configured client with fresh warning state.
    pub fn for_pass(&self) -> Self {
        Self::with_client(std::sync::Arc::clone(&self.client))
    }

    fn with_client(client: std::sync::Arc<LlmClient>) -> Self {
        Self {
            client,
            warned: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// `llm:<provider>:<model>` identity for logging.
    #[must_use]
    pub fn describe(&self) -> String {
        format!("llm:{}", self.client.describe())
    }

    /// Compose an answer from a RECALL outcome.
    ///
    /// An empty evidence page yields "I don't know." An answer over
    /// returned snippets and paths uses the LLM, falling
    /// back to the heuristic numbered block on a failed / empty reply.
    pub async fn synthesize(
        &self,
        question: &str,
        outcome: &RecallOutcome,
        qtype: QuestionType,
        episodic_cap: usize,
    ) -> SynthOutput {
        if outcome.memories.is_empty() && outcome.paths.is_empty() {
            return SynthOutput {
                reader_context_tokens: 0,
                answer: DONT_KNOW.to_owned(),
                tokens: None,
            };
        }
        let context = prompt::stable_reader_context(
            &outcome.memories,
            &outcome.sets,
            &outcome.paths,
            episodic_cap,
        );
        let verdict = outcome
            .premise
            .and_then(crate::client::harness::Premise::verdict);
        let prompt =
            prompt::render_reader_prompt(question, verdict, &context, !outcome.paths.is_empty());
        tracing::debug!(
            question_sha256 = %crate::bench::datasets::ContentDigest::from_bytes(question.as_bytes()).into_hex(),
            reader_prompt_sha256 = %crate::bench::datasets::ContentDigest::from_bytes(prompt.as_bytes()).into_hex(),
            "reader request"
        );
        let span = tracing::Span::current();
        let context_tokens = tokio::task::spawn_blocking(move || {
            span.in_scope(|| tiktoken_rs::o200k_base_singleton().count_ordinary(&context) as u64)
        });
        let response = self.client.complete(&prompt, 512).await;
        let reader_context_tokens = context_tokens.await.expect("reader context tokenizer");
        match response {
            // An empty reply still cost what it cost, so the fallback keeps
            // the usage: the answer degraded, the bill did not.
            Ok(out) if out.text.trim().is_empty() => {
                self.warn_once("empty reply");
                SynthOutput {
                    answer: synthesize_answer(question, outcome, qtype, episodic_cap),
                    tokens: out.usage.total(),
                    reader_context_tokens,
                }
            }
            Ok(out) => SynthOutput {
                answer: out.text.trim().to_owned(),
                tokens: out.usage.total(),
                reader_context_tokens,
            },
            Err(e) => {
                self.warn_once(&e);
                SynthOutput {
                    answer: synthesize_answer(question, outcome, qtype, episodic_cap),
                    reader_context_tokens,
                    // A failed call's spend is unknowable — it may have
                    // generated and been billed before the error.
                    tokens: None,
                }
            }
        }
    }

    fn warn_once(&self, error_kind: &str) {
        use std::sync::atomic::Ordering;
        if !self.warned.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                error_kind,
                "LLM synthesizer failed, using heuristic synthesis"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_db_sdk::wire::types::{
        AnswerShapeWire, Known, MemoryKindWire, MemoryLifecycleWire, MemoryPipelineWire,
        MemoryResult, UnknownReason,
    };

    /// A `MemoryResult` carrying nothing but `text`. Shared with
    /// [`super::prompt`]'s tests, which render that text into the prompt.
    pub fn mem(text: &str) -> MemoryResult {
        MemoryResult {
            attachments: Vec::new(),
            speaker: None,
            claims: Default::default(),
            matched_question: None,
            exchange: vec![brain_db_sdk::wire::types::ExchangeMember {
                attachments: Vec::new(),
                memory_id: 1,
                text: text.into(),
                created_at: None,
                promoted_assertion: None,
                ingested_at: 0,
                speaker: None,
                matched: true,
            }],
            memory_id: 0,
            text: text.to_owned(),
            similarity_score: 0.0,
            confidence: 0.0,
            salience_now: 0.0,
            kind: MemoryKindWire::Episodic,
            space_id: [0u8; 16],
            session_id: 0,
            ingested_at: 0,
            session_ordinal: None,
            lifecycle: MemoryLifecycleWire::Current,
            counts: Known::Unknown {
                reason: UnknownReason::Unavailable,
            },
            pipeline: MemoryPipelineWire::Settled,
            edges: None,
            contributing_retrievers: Vec::new(),
            fused_score: 0.0,
            rerank_score: None,
            salience_initial: 0.0,
            lsn: 0,
            flags: 0,
            consolidated_at_unix_nanos: None,
            created_at: None,
            promoted_assertion: None,
            edges_out_count: 0,
            edges_in_count: 0,
            graph: None,
        }
    }

    fn memories(shape: AnswerShapeWire, texts: &[&str]) -> RecallOutcome {
        RecallOutcome {
            shape,
            memories: texts.iter().map(|t| mem(t)).collect(),
            sets: Default::default(),
            paths: Default::default(),
            checked_answer: None,
            premise: None,
            denial: None,
            degraded: None,
            latency_ms: 0,
        }
    }

    fn abstain() -> RecallOutcome {
        RecallOutcome {
            shape: AnswerShapeWire::Empty,
            memories: Vec::new(),
            sets: Default::default(),
            paths: Default::default(),
            checked_answer: None,
            premise: None,
            denial: None,
            degraded: None,
            latency_ms: 0,
        }
    }

    #[tokio::test]
    async fn delivered_premise_denials_bypass_the_passage_reader() {
        use brain_db_sdk::wire::types::{PremiseBasisWire, PremiseClaimWire};

        let claim = PremiseClaimWire {
            statement: [2; 16],
            memory: 7,
            subject: [1; 16],
            basis: PremiseBasisWire::Composer { label: None },
        };
        let denial = serde_json::from_value(serde_json::json!({ "claims": [claim] }))
            .expect("a published denial is its cited claims");
        let mut outcome = memories(AnswerShapeWire::Passages, &["optional hit"]);
        outcome.denial = Some(denial);

        let answer = read_answer(
            ReaderInput::for_recall(&outcome),
            "Can the station render the assigned reading?",
            QuestionType::Adversarial,
            0,
            #[cfg(feature = "live-llm")]
            None,
        )
        .await;
        let ReaderAnswer::Typed(Ok(answer)) = answer else {
            panic!("delivered denial did not enter the typed reader")
        };
        assert!(answer.answer().is_some());
        assert_eq!(answer.evidence().count(), 1);
        assert!(checked_support_context(&outcome, false).is_none());
    }

    #[tokio::test]
    async fn checked_reader_uses_verified_count_and_its_exact_support_sources() {
        use brain_db_sdk::wire::types::Capped;

        let mut outcome = memories(
            AnswerShapeWire::Passages,
            &["proved source", "optional hit"],
        );
        let source = (1 << 120) + 45;
        outcome.memories[0].memory_id = source;
        outcome.checked_answer = Some(Box::new(CheckedAnswerWire::Count {
            count: 17,
            sources: Capped::new(vec![source]).unwrap(),
        }));

        let answer = read_answer(
            ReaderInput::for_recall(&outcome),
            "How many established members are there?",
            QuestionType::SingleHop,
            1,
            #[cfg(feature = "live-llm")]
            None,
        )
        .await;
        assert_eq!(answer.answer(), Some("17"));
        let ReaderAnswer::Typed(Ok(answer)) = answer else {
            panic!("verified checked values bypass passage synthesis");
        };
        let proof = answer.evidence().next().unwrap();
        assert!(proof.contains(&source.to_string()));
        let context = checked_support_context(&outcome, false).unwrap();
        assert!(context.contains(&proof));
        assert!(context.contains("proved source"));
        assert!(!context.contains("optional hit"));
        assert!(checked_support_context(&outcome, true).is_none());
    }

    #[test]
    fn checked_reader_falls_back_for_unproved_or_ambiguous_results() {
        use brain_db_sdk::wire::types::{Capped, CheckedStopWire};

        let mut outcome = memories(AnswerShapeWire::Passages, &["discovery text"]);
        for answer in [
            CheckedAnswerWire::Incomplete {
                reason: CheckedStopWire::PageBudget,
            },
            CheckedAnswerWire::Ambiguous,
            CheckedAnswerWire::Count {
                count: 3,
                sources: Capped::new(vec![u128::MAX]).unwrap(),
            },
        ] {
            outcome.checked_answer = Some(Box::new(answer));
            assert!(matches!(
                ReaderInput::for_recall(&outcome),
                ReaderInput::Passages(_)
            ));
            assert!(checked_support_context(&outcome, false).is_none());
        }
        outcome.checked_answer = Some(Box::new(CheckedAnswerWire::Absent));
        let ReaderInput::Typed(Ok(answer)) = ReaderInput::for_recall(&outcome) else {
            panic!("verified absence is a typed answer");
        };
        assert_eq!(answer.answer(), Some(DONT_KNOW));
    }

    pub fn path_fixture(
        completion: brain_db_sdk::wire::types::PathCompletionWire,
        ambiguous: bool,
    ) -> brain_db_sdk::wire::types::PathView {
        use brain_db_sdk::wire::types::{
            Capped, ClaimRelationWire, ClaimValueWire, EntityRefWire, OccurrenceQuote,
            PathAnchorWire, PathCompletionWire, PathDirectionWire, PathEdgeEvidenceWire,
            PathEdgeWire, PathMemoryWire, PathView, RelationClassWire,
        };

        let entity = |id, label: &str| EntityRefWire {
            id: [id; 16],
            name: Some(label.into()),
            kind: None,
        };
        let anchor = entity(1, "anchor");
        let bridge = entity(2, "bridge");
        let mut edges = vec![
            PathEdgeWire {
                evidence: PathEdgeEvidenceWire::Claim {
                    statement_id: [3; 16],
                },
                relation: ClaimRelationWire {
                    label: "relation one".into(),
                    class: RelationClassWire::Declared,
                },
                direction: PathDirectionWire::Backward,
                from: anchor.clone(),
                to: ClaimValueWire::Entity {
                    entity: bridge.clone(),
                    classes: Capped::default(),
                },
                memories: Capped::new(vec![PathMemoryWire {
                    memory_id: 11,
                    quote: Some(OccurrenceQuote::new("quoted\n\"source\"".into()).unwrap()),
                }])
                .unwrap(),
            },
            PathEdgeWire {
                evidence: PathEdgeEvidenceWire::Claim {
                    statement_id: [4; 16],
                },
                relation: ClaimRelationWire {
                    label: "relation two".into(),
                    class: RelationClassWire::Declared,
                },
                direction: PathDirectionWire::Forward,
                from: bridge,
                to: ClaimValueWire::Literal {
                    text: "terminal".into(),
                },
                memories: Capped::new(vec![PathMemoryWire {
                    memory_id: 22,
                    quote: None,
                }])
                .unwrap(),
            },
        ];
        let mut truncated = 0;
        if let PathCompletionWire::Partial { reached, .. } = completion {
            edges.truncate(usize::from(reached));
            truncated = 1;
        }
        PathView::new(
            PathAnchorWire {
                entity: anchor,
                operand: 0,
                ambiguous,
            },
            Capped::new(edges).unwrap(),
            completion,
            0.0,
            truncated,
        )
        .unwrap()
    }

    #[test]
    fn path_reader_context_keeps_path_evidence_out_of_heuristic_answers() {
        use brain_db_sdk::wire::types::{Capped, PathCompletionWire, PathStopWire, Paths};

        let mut outcome = memories(AnswerShapeWire::Passages, &[]);
        let partial = PathCompletionWire::Partial {
            reached: 1,
            of: 2,
            stop: PathStopWire::NoEdge,
        };
        outcome.paths =
            Paths::new(Capped::new(vec![path_fixture(partial, false)]).unwrap()).unwrap();
        let context = prompt::reader_context(&[], &[], &outcome.paths, 10);
        assert!(context.contains("partial 1/2"));
        assert!(context.contains("\"bridge\""));
        assert_eq!(
            synthesize_answer("q", &outcome, QuestionType::SingleHop, 10),
            DONT_KNOW
        );

        outcome.memories = vec![mem("First passage"), mem("Second passage")];
        assert_eq!(
            synthesize_answer("q", &outcome, QuestionType::SingleHop, 10),
            "1. First passage\n2. Second passage"
        );
    }

    #[cfg(feature = "live-llm")]
    #[tokio::test]
    async fn path_reader_context_path_only_reaches_live_synthesis() {
        use crate::bench::score::llm_judge::tests::with_scoring_reply;
        use brain_db_sdk::wire::types::{Capped, PathCompletionWire, Paths};

        let reply =
            serde_json::json!({"choices": [{"message": {"content": "answer"}}]}).to_string();
        let (output, _) = with_scoring_reply("200 OK", &reply, |binding| async move {
            let synth = LlmSynthesizer::from_binding(Some(&binding))
                .unwrap()
                .unwrap();
            let mut outcome = memories(AnswerShapeWire::Passages, &[]);
            outcome.paths = Paths::new(
                Capped::new(vec![path_fixture(PathCompletionWire::Complete, false)]).unwrap(),
            )
            .unwrap();
            synth
                .synthesize("q", &outcome, QuestionType::SingleHop, 10)
                .await
        })
        .await;
        assert_eq!(output.answer, "answer");
        assert!(output.reader_context_tokens > 0);
    }

    #[cfg(feature = "live-llm")]
    #[tokio::test]
    async fn recall_reader_keeps_context_tokens_on_provider_failure_and_empty_reply() {
        use crate::bench::score::llm_judge::tests::{with_scoring_reply, REPLY_SENTINEL};

        assert!(LlmSynthesizer::from_binding(None).unwrap().is_none());
        let failed_body = serde_json::json!({"error": REPLY_SENTINEL}).to_string();
        let empty_body = serde_json::json!({
            "choices": [{"message": {"content": " "}}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3},
        })
        .to_string();
        for (status, body, error_kind, tokens) in [
            ("401 Unauthorized", &failed_body, "HTTP 401", None),
            ("200 OK", &empty_body, "empty reply", Some(5)),
        ] {
            let (result, logs) = with_scoring_reply(status, body, |binding| async move {
                let synth = LlmSynthesizer::from_binding(Some(&binding))
                    .unwrap()
                    .unwrap();
                let outcome = memories(AnswerShapeWire::Singular, &["Berlin"]);
                synth
                    .synthesize("Where?", &outcome, QuestionType::SingleHop, 1)
                    .await
            })
            .await;
            assert_eq!(result.answer, "1. Berlin");
            assert_eq!(result.tokens, tokens);
            assert_eq!(
                result.reader_context_tokens,
                tiktoken_rs::o200k_base_singleton().count_ordinary("1.\n   [matched] Berlin\n")
                    as u64,
            );
            assert!(logs.contains(error_kind));
        }
    }

    #[test]
    fn abstention_yields_dont_know() {
        let a = synthesize_answer("q", &abstain(), QuestionType::SingleHop, 5);
        assert!(a.to_lowercase().contains("don't know"));
    }

    #[test]
    fn single_renders_the_one_memory() {
        let a = synthesize_answer(
            "where?",
            &memories(AnswerShapeWire::Singular, &["Berlin"]),
            QuestionType::SingleHop,
            5,
        );
        assert!(a.contains("Berlin"));
    }

    #[test]
    fn many_concatenates_top_k() {
        let a = synthesize_answer(
            "q",
            &memories(AnswerShapeWire::Set, &["Paris", "Berlin", "Rome"]),
            QuestionType::SingleHop,
            2,
        );
        assert!(a.contains("Paris"));
        assert!(a.contains("Berlin"));
        assert!(!a.contains("Rome"));
    }

    #[test]
    fn empty_is_dont_know() {
        let a = synthesize_answer(
            "q",
            &memories(AnswerShapeWire::Empty, &[]),
            QuestionType::SingleHop,
            5,
        );
        assert!(a.to_lowercase().contains("don't know"));
    }
}
