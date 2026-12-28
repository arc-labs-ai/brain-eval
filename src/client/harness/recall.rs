//! One RECALL, and the answer shape the server's router chose.

use std::time::Instant;

use brain_db_sdk::wire::types::{
    permissions, AnswerShapeWire, CheckedAnswerWire, CheckedRowWire, CheckedSourcesWire,
    CheckedValueWire, MemoryResult, Paths, PremiseClaimWire, PremiseContradictionWire,
    PremiseStateWire, PremiseWire, RecallDegradedWire, RecallRequest, RecallResponseFrame,
    RecallTimeWindowWire, RecallTrace, Sets, WantWire,
};
use brain_db_sdk::RecallBuilder;
use brain_db_sdk::{BrainError, CallOptions};

use serde::{Deserialize, Serialize};

use super::{elapsed_ms, BrainEvalHarness, HarnessError};

impl BrainEvalHarness {
    /// Run a free-text discovery RECALL and preserve the server's native shape.
    ///
    /// Discovery returns [`AnswerShapeWire::Passages`] at any hit count.
    /// `max_results` caps the number of returned memories.
    pub async fn recall(&self, cue: &str, max_results: u32) -> Result<RecallOutcome, HarnessError> {
        Ok(self
            .recall_with_trace(cue, max_results, false, None)
            .await?
            .0)
    }

    /// Return the result and the structured trace of that same exact-space read.
    /// A `time_window` raises the memories said inside it; none is sent when
    /// it is `None`.
    pub async fn recall_with_trace(
        &self,
        cue: &str,
        max_results: u32,
        trace: bool,
        time_window: Option<RecallTimeWindowWire>,
    ) -> Result<(RecallOutcome, Option<Box<RecallTrace>>), HarnessError> {
        self.recall_measured(cue, max_results, trace, time_window, None)
            .await
    }

    /// Run the measured query with its configured answer selection.
    pub async fn recall_measured(
        &self,
        cue: &str,
        max_results: u32,
        trace: bool,
        time_window: Option<RecallTimeWindowWire>,
        want: Option<WantWire>,
    ) -> Result<(RecallOutcome, Option<Box<RecallTrace>>), HarnessError> {
        let start = Instant::now();
        let mut request = recall_request(cue, max_results, trace, time_window, want);
        request.act_as = self.act_as(permissions::RECALL);
        let options = CallOptions::default();
        let frames = self.client.recall_frames(&request, &options).await?.value;
        RecallOutcome::from_frames(frames, trace, start)
    }
}

fn recall_request(
    cue: &str,
    max_results: u32,
    trace: bool,
    time_window: Option<RecallTimeWindowWire>,
    want: Option<WantWire>,
) -> RecallRequest {
    let mut builder = RecallBuilder::new(cue)
        .max_results(max_results)
        .include_text(true)
        .trace(trace);
    if let Some(window) = time_window {
        builder = builder.time_window(window);
    }
    if let Some(want) = want {
        builder = builder.want(want);
    }
    builder.build()
}

/// Eval's classification of a recall result.
/// [`RecallOutcome::answer_kind`] maps recall shapes to these kinds.
/// `Singular` and `Scalar` map to `Single`, `Set` and `Contested` to
/// `Many`, and `Empty` to `None`. `Passages` retains its shape at any
/// result count. `Error` represents a failed ingest or retrieval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnswerKind {
    /// A published typed [`AnswerShapeWire::Singular`] or [`AnswerShapeWire::Scalar`] answer.
    Single,
    /// A published typed [`AnswerShapeWire::Set`] or [`AnswerShapeWire::Contested`] answer.
    Many,
    /// The router returned discovery passages.
    Passages,
    /// An explicit native [`AnswerShapeWire::Empty`] answer.
    None,
    /// Eval-only: ingest or retrieval failed before the router ran.
    Error,
}

impl std::fmt::Display for AnswerKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Single => "single",
            Self::Many => "many",
            Self::Passages => "passages",
            Self::None => "none",
            Self::Error => "error",
        })
    }
}

/// Outcome of one [`BrainEvalHarness::recall`] call.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RecallOutcome {
    /// The shape of the answer the router returned.
    pub shape: AnswerShapeWire,
    /// The memories the router surfaced.
    pub memories: Vec<MemoryResult>,
    /// The members each holder the cue binds has under the spans the cue
    /// bound, read past the hit limit; from the final frame.
    #[serde(default, skip_serializing_if = "Sets::is_empty")]
    pub sets: Sets,
    /// The bounded paths published by the final frame.
    #[serde(default, skip_serializing_if = "Paths::is_empty")]
    pub paths: Paths,
    /// The checked disposition published on the final frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked_answer: Option<Box<CheckedAnswerWire>>,
    /// Whether the evidence holds the premise the cue states about the
    /// entities it names. `None` when the recall did not check.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub premise: Option<Premise>,
    /// An explicit premise denial with all its cited sources delivered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub denial: Option<PublishedDenial>,
    /// The part of the read pipeline the answer was read without or read
    /// only in part. `None` when the recall ran whole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degraded: Option<RecallDegradation>,
    /// Wall-clock time for the RECALL, in milliseconds.
    pub latency_ms: u64,
}

/// The premise verdict and cited claims the native response published.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublishedDenial {
    claims: Vec<PremiseClaimWire>,
}

impl PublishedDenial {
    fn from_frames(frames: &[RecallResponseFrame]) -> Option<Self> {
        let last = frames.last()?;
        let premise = last.premise.as_ref()?;
        if !last.is_final
            || !last.evidence_complete
            || premise.state != PremiseStateWire::Contradicted
            || premise.contradiction != Some(PremiseContradictionWire::Denied)
            || premise.claims.is_empty()
        {
            return None;
        }
        Self::with_sources(premise, |memory| {
            frames
                .iter()
                .flat_map(|frame| &frame.memories)
                .any(|hit| hit.memory_id == memory)
        })
    }

    fn with_sources(premise: &PremiseWire, delivered: impl Fn(u128) -> bool) -> Option<Self> {
        premise
            .claims
            .iter()
            .all(|claim| premise.asked.contains(&claim.subject) && delivered(claim.memory))
            .then(|| Self {
                claims: premise.claims.clone(),
            })
    }

    /// The cited claims the native verdict relies on.
    pub fn claims(&self) -> &[PremiseClaimWire] {
        &self.claims
    }
}

/// The part of the read pipeline a recall answered without or read only in
/// part. Declared from most to least information lost, which is the order
/// reports list reasons in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecallDegradation {
    /// The cue was not embedded — the embedding endpoint had not verified
    /// the vector space or was unreachable — so the answer comes from term,
    /// entity and structured matches only.
    SemanticUnavailable,
    /// The semantic lane stopped at its share of the deadline after scoring
    /// part of the space, so a memory it did not reach can be missing from
    /// the answer; every returned memory's rank and score are exact.
    SemanticPartial,
    /// Binding the cue's subject slots against the space's inventory stopped
    /// at its share before every slot was bound, so a memory reached only
    /// through an unbound slot can be missing from the answer.
    SlotsPartial,
    /// The semantic lane's candidates came from the space's approximate
    /// index, so a memory the index did not offer can be missing from the
    /// answer; every returned memory was re-scored exactly.
    SemanticApproximate,
    /// The graph walk of a chain of relations stopped at the deadline before
    /// its last relation, so the answer's paths include partial ones.
    GraphWalk,
}

impl RecallDegradation {
    /// The degradation a recall reported: the answer's `degraded` field, or
    /// its trace's cue embedding reporting the semantic lane unavailable.
    #[must_use]
    pub const fn of(
        answer: Option<RecallDegradedWire>,
        trace_semantic_unavailable: bool,
    ) -> Option<Self> {
        match answer {
            Some(RecallDegradedWire::SemanticUnavailable) => Some(Self::SemanticUnavailable),
            Some(RecallDegradedWire::SemanticPartial) => Some(Self::SemanticPartial),
            Some(RecallDegradedWire::SlotsPartial) => Some(Self::SlotsPartial),
            Some(RecallDegradedWire::SemanticApproximate) => Some(Self::SemanticApproximate),
            Some(RecallDegradedWire::GraphWalk) => Some(Self::GraphWalk),
            None if trace_semantic_unavailable => Some(Self::SemanticUnavailable),
            None => None,
        }
    }

    /// Stable identifier used in reports.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::SemanticUnavailable => "semantic_unavailable",
            Self::SemanticPartial => "semantic_partial",
            Self::SlotsPartial => "slots_partial",
            Self::SemanticApproximate => "semantic_approximate",
            Self::GraphWalk => "graph_walk",
        }
    }
}

/// Whether a recall's evidence holds the premise of its cue, judged by the
/// entities the cue names against the subjects of the facts that matched it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Premise {
    /// A matching fact has a named entity as its subject.
    Supported,
    /// Corroborated evidence conflicts with the premise: another subject
    /// holds the fact, the named subject holds another value, or its own
    /// claims deny it.
    Contradicted,
    /// The memories read are settled and no fact matched the cue.
    NoEvidence,
    /// The answering memories hold claims that affirm and deny the premise,
    /// and nothing orders them.
    Contested,
    /// The premise could not be judged: nothing bound decides it and the
    /// memories read cannot show that nothing matches. Unknown is not "no".
    Unknown,
}

impl Premise {
    /// The verdict the reader is given. An unknown premise gives none: the
    /// reader answers from the memories exactly as for a recall that made no
    /// check, never as from an absence or a conflict.
    #[must_use]
    pub const fn verdict(self) -> Option<PremiseVerdict> {
        match self {
            Self::Supported => Some(PremiseVerdict::Supported),
            Self::Contradicted => Some(PremiseVerdict::Contradicted),
            Self::NoEvidence => Some(PremiseVerdict::NoEvidence),
            Self::Contested => Some(PremiseVerdict::Contested),
            Self::Unknown => None,
        }
    }
}

impl From<&PremiseWire> for Premise {
    fn from(premise: &PremiseWire) -> Self {
        match premise.state {
            PremiseStateWire::Supported => Self::Supported,
            PremiseStateWire::Contradicted => Self::Contradicted,
            PremiseStateWire::NoEvidence => Self::NoEvidence,
            PremiseStateWire::Contested => Self::Contested,
            PremiseStateWire::Unknown => Self::Unknown,
        }
    }
}

impl std::fmt::Display for Premise {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Supported => "supported",
            Self::Contradicted => "contradicted",
            Self::NoEvidence => "no_evidence",
            Self::Contested => "contested",
            Self::Unknown => "unknown",
        })
    }
}

/// A premise verdict the reader acts on: the check decided whether memory
/// holds what the question presupposes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PremiseVerdict {
    /// Memory holds the presupposed facts.
    Supported,
    /// Memory states something that conflicts with the premise.
    Contradicted,
    /// Settled memory holds nothing the question names.
    NoEvidence,
    /// Memory affirms and denies the premise with nothing deciding which.
    Contested,
}

impl std::fmt::Display for PremiseVerdict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Supported => "supported",
            Self::Contradicted => "contradicted",
            Self::NoEvidence => "no_evidence",
            Self::Contested => "contested",
        })
    }
}

impl RecallOutcome {
    fn from_frames(
        mut frames: Vec<RecallResponseFrame>,
        trace: bool,
        start: Instant,
    ) -> Result<(Self, Option<Box<RecallTrace>>), HarnessError> {
        let denial = PublishedDenial::from_frames(&frames);
        let (shape, premise, degraded, sets, paths, checked_answer, trace) = match frames.last_mut()
        {
            Some(last) => {
                let trace = last.trace.take().filter(|_| trace);
                let degraded = RecallDegradation::of(
                    last.degraded,
                    trace
                        .as_deref()
                        .is_some_and(|trace| trace.embed.semantic_unavailable),
                );
                (
                    last.shape,
                    last.premise.as_ref().map(Premise::from),
                    degraded,
                    std::mem::take(&mut last.sets),
                    std::mem::take(&mut last.paths),
                    last.checked_answer.take().filter(|_| last.is_final),
                    trace,
                )
            }
            None if trace => {
                return Err(BrainError::Protocol("traced RECALL returned no frames".into()).into())
            }
            None => (
                AnswerShapeWire::Passages,
                None,
                None,
                Sets::default(),
                Paths::default(),
                None,
                None,
            ),
        };
        let memories = frames
            .into_iter()
            .flat_map(|frame| frame.memories)
            .collect();
        Ok((
            Self {
                shape,
                memories,
                sets,
                paths,
                checked_answer,
                premise,
                denial,
                degraded,
                latency_ms: elapsed_ms(start),
            },
            trace,
        ))
    }

    /// Classify the recall for eval.
    #[must_use]
    pub fn answer_kind(&self) -> AnswerKind {
        match self.verified_checked_answer() {
            Some(CheckedAnswerWire::Value { .. } | CheckedAnswerWire::Count { .. }) => {
                AnswerKind::Single
            }
            Some(CheckedAnswerWire::List { .. }) => AnswerKind::Many,
            Some(CheckedAnswerWire::Absent) => AnswerKind::None,
            _ => answer_kind(self.shape, self.memories.len()),
        }
    }

    /// A complete checked projection with every cited source present on the recall page.
    #[must_use]
    pub fn verified_checked_answer(&self) -> Option<&CheckedAnswerWire> {
        let answer = self.checked_answer.as_deref()?;
        let delivered = |sources: &CheckedSourcesWire| {
            sources
                .iter()
                .all(|id| self.memories.iter().any(|hit| hit.memory_id == *id))
        };
        let delivered_row =
            |row: &CheckedRowWire| !row.sources.is_empty() && delivered(&row.sources);
        let complete = match answer {
            CheckedAnswerWire::Value { row } => {
                delivered_row(row)
                    || (row.sources.is_empty()
                        && matches!(row.value, CheckedValueWire::Boolean { value: false }))
            }
            CheckedAnswerWire::List { rows } => !rows.is_empty() && rows.iter().all(delivered_row),
            CheckedAnswerWire::Count { count, sources } => {
                (*count == 0 || !sources.is_empty()) && delivered(sources)
            }
            CheckedAnswerWire::Absent => true,
            CheckedAnswerWire::Incomplete { .. } | CheckedAnswerWire::Ambiguous => false,
        };
        complete.then_some(answer)
    }

    /// Whether the recall gave no usable result for a probe.
    #[must_use]
    pub fn is_abstention(&self) -> bool {
        match self.answer_kind() {
            AnswerKind::None => true,
            AnswerKind::Passages => self.memories.is_empty(),
            _ => false,
        }
    }
}

/// Classify a recall by its native shape independently of memory count.
#[must_use]
pub fn answer_kind(shape: AnswerShapeWire, _memory_count: usize) -> AnswerKind {
    match shape {
        AnswerShapeWire::Singular | AnswerShapeWire::Scalar => AnswerKind::Single,
        AnswerShapeWire::Set | AnswerShapeWire::Contested => AnswerKind::Many,
        AnswerShapeWire::Empty => AnswerKind::None,
        AnswerShapeWire::Passages => AnswerKind::Passages,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_recall_request_preserves_cue_and_evidence_grant() {
        let cue = "À qui Lila a-t-elle transmis le dossier ?";
        let window = RecallTimeWindowWire::reference(42);
        for (want, selector) in [(None, None), (Some(WantWire::Checked), Some(4))] {
            let request = recall_request(cue, 10, true, Some(window), want);
            assert_eq!(request.cue_text, cue);
            assert_eq!(request.want, want);
            assert_eq!(request.max_results, 10);
            assert_eq!(request.time_window, Some(window));
            assert!(request.resolved_cell.is_none() && request.claims_cursor.is_empty());
            assert!(request.trace && request.include_text);
            let wire = serde_json::to_value(request).unwrap();
            assert_eq!(
                wire.get("want").and_then(serde_json::Value::as_u64),
                selector
            );
        }
    }

    #[test]
    fn native_checked_recall_retains_final_values_with_delivered_sources() {
        use brain_db_sdk::wire::cbor::{from_cbor_bytes, to_cbor_bytes};
        use brain_db_sdk::wire::envelope::ResponseEnvelope;
        use brain_db_sdk::wire::types::CheckedStopWire;

        let bytes =
            include_bytes!("../../../../brain-sdk/conformance/corpus/resp_recall_trace.bin");
        let (_, body) = ResponseEnvelope::decode_prefix(bytes).unwrap();
        let mut final_frame: RecallResponseFrame = from_cbor_bytes(body).unwrap();
        final_frame.memories.truncate(1);
        let memory_id = (1_u128 << 112) + 79;
        final_frame.memories[0].memory_id = memory_id;
        let mut first_frame = final_frame.clone();
        first_frame.is_final = false;
        first_frame.trace = None;
        final_frame.memories.clear();

        for (answer, kind, verified) in [
            (
                CheckedAnswerWire::Count {
                    count: 1,
                    sources: CheckedSourcesWire::new(vec![memory_id]).unwrap(),
                },
                AnswerKind::Single,
                true,
            ),
            (
                CheckedAnswerWire::Count {
                    count: 1,
                    sources: CheckedSourcesWire::new(vec![memory_id + 1]).unwrap(),
                },
                AnswerKind::Passages,
                false,
            ),
            (
                CheckedAnswerWire::Incomplete {
                    reason: CheckedStopWire::PageBudget,
                },
                AnswerKind::Passages,
                false,
            ),
        ] {
            final_frame.checked_answer = Some(Box::new(answer.clone()));
            let frames = vec![
                first_frame.clone(),
                from_cbor_bytes(&to_cbor_bytes(&final_frame)).unwrap(),
            ];
            let recalled = RecallOutcome::from_frames(frames, true, Instant::now()).unwrap();
            let saved = serde_json::to_vec(&recalled).unwrap();
            let (restored, _): (RecallOutcome, Option<Box<RecallTrace>>) =
                serde_json::from_slice(&saved).unwrap();
            assert_eq!(restored.checked_answer.as_deref(), Some(&answer));
            assert_eq!(restored.memories[0].memory_id, memory_id);
            assert_eq!(restored.answer_kind(), kind);
            assert_eq!(restored.verified_checked_answer().is_some(), verified);
        }

        final_frame.checked_answer = Some(Box::new(CheckedAnswerWire::Count {
            count: 0,
            sources: CheckedSourcesWire::default(),
        }));
        let (outcome, _) =
            RecallOutcome::from_frames(vec![final_frame], true, Instant::now()).unwrap();
        assert_eq!(outcome.answer_kind(), AnswerKind::Single);
        assert!(!outcome.is_abstention());
    }

    #[test]
    fn native_checked_recall_accepts_an_older_checkpoint() {
        let saved = serde_json::json!([
            {"shape": AnswerShapeWire::Passages, "memories": [], "latency_ms": 5},
            null
        ]);
        let read: (RecallOutcome, Option<Box<RecallTrace>>) =
            serde_json::from_value(saved.clone()).unwrap();
        assert!(read.0.checked_answer.is_none());
        assert_eq!(serde_json::to_value(read).unwrap(), saved);
    }

    #[test]
    fn native_recall_paths_survive_the_final_frame_and_recall_checkpoint() {
        use brain_db_sdk::wire::cbor::{from_cbor_bytes, to_cbor_bytes};
        use brain_db_sdk::wire::envelope::ResponseEnvelope;
        use brain_db_sdk::wire::types::{
            Capped, ClaimRelationWire, ClaimValueWire, EntityRefWire, PathAnchorWire,
            PathCompletionWire, PathDirectionWire, PathEdgeEvidenceWire, PathEdgeWire,
            PathMemoryWire, PathStopWire, PathView, RelationClassWire,
        };

        let bytes =
            include_bytes!("../../../../brain-sdk/conformance/corpus/resp_recall_trace.bin");
        let (_, body) = ResponseEnvelope::decode_prefix(bytes).unwrap();
        let mut final_frame: RecallResponseFrame = from_cbor_bytes(body).unwrap();
        let memory_id = final_frame.memories[0].memory_id;
        let mut first_frame = final_frame.clone();
        first_frame.is_final = false;
        first_frame.trace = None;
        final_frame.memories.clear();

        let entity = |id: u8| EntityRefWire {
            id: [id; 16],
            name: None,
            kind: None,
        };
        let path = |completion, score| {
            PathView::new(
                PathAnchorWire {
                    entity: entity(1),
                    operand: 0,
                    ambiguous: false,
                },
                Capped::new(vec![PathEdgeWire {
                    evidence: PathEdgeEvidenceWire::Claim {
                        statement_id: [3; 16],
                    },
                    relation: ClaimRelationWire {
                        label: "r".into(),
                        class: RelationClassWire::Declared,
                    },
                    direction: PathDirectionWire::Backward,
                    from: entity(1),
                    to: ClaimValueWire::Entity {
                        entity: entity(2),
                        classes: Capped::default(),
                    },
                    memories: Capped::new(vec![PathMemoryWire {
                        memory_id,
                        quote: None,
                    }])
                    .unwrap(),
                }])
                .unwrap(),
                completion,
                score,
                0,
            )
            .unwrap()
        };
        let expected = Paths::new(
            Capped::new(vec![
                path(PathCompletionWire::Complete, 0.9),
                path(
                    PathCompletionWire::Partial {
                        reached: 1,
                        of: 2,
                        stop: PathStopWire::NoEdge,
                    },
                    0.8,
                ),
            ])
            .unwrap(),
        )
        .unwrap();
        final_frame.paths = expected.clone();
        let final_frame: RecallResponseFrame =
            from_cbor_bytes(&to_cbor_bytes(&final_frame)).unwrap();

        for trace_requested in [false, true] {
            let read = RecallOutcome::from_frames(
                vec![first_frame.clone(), final_frame.clone()],
                trace_requested,
                Instant::now(),
            )
            .unwrap();
            assert_eq!(read.0.paths, expected);
            assert_eq!(read.0.memories[0].memory_id, memory_id);
            assert_eq!(read.1.is_some(), trace_requested);
            let saved = serde_json::to_vec(&read).unwrap();
            let restored: (RecallOutcome, Option<Box<RecallTrace>>) =
                serde_json::from_slice(&saved).unwrap();
            assert_eq!(restored.0.paths, expected);
        }
    }

    #[test]
    fn native_recall_paths_older_checkpoints_default_to_empty_and_omit_paths() {
        let saved = serde_json::json!([
            {"shape": AnswerShapeWire::Passages, "memories": [], "latency_ms": 5},
            null
        ]);
        let read: (RecallOutcome, Option<Box<RecallTrace>>) =
            serde_json::from_value(saved.clone()).unwrap();
        assert!(read.0.paths.is_empty());
        assert_eq!(serde_json::to_value(read).unwrap(), saved);
    }

    #[tokio::test]
    async fn delivered_premise_denials_bypass_the_passage_reader() {
        use brain_db_sdk::wire::types::PremiseBasisWire;

        let subject = [1; 16];
        let memory = 7;
        let premise = PremiseWire {
            state: PremiseStateWire::Contradicted,
            asked: vec![subject],
            found: Vec::new(),
            contradiction: Some(PremiseContradictionWire::Denied),
            unknown: None,
            claims: vec![PremiseClaimWire {
                statement: [2; 16],
                memory,
                subject,
                basis: PremiseBasisWire::Composer { label: None },
            }],
            memories: Vec::new(),
        };
        assert!(PublishedDenial::with_sources(&premise, |_| false).is_none());
        let denial = PublishedDenial::with_sources(&premise, |id| id == memory).unwrap();
        let answer = crate::bench::synthesize::TypedAnswer::from_denial(denial);
        let outcome = crate::bench::synthesize::read_answer(
            crate::bench::synthesize::ReaderInput::Typed(Ok(answer)),
            "Can the station render the assigned reading?",
            crate::domain::QuestionType::Adversarial,
            0,
            #[cfg(feature = "live-llm")]
            None,
        )
        .await;
        let crate::bench::synthesize::ReaderAnswer::Typed(Ok(outcome)) = outcome else {
            panic!("delivered denial did not enter the typed reader")
        };
        assert!(outcome.answer().is_some());
        assert_eq!(outcome.evidence().count(), 1);
    }

    #[test]
    fn native_shape_serialization_and_display_contract() {
        for (kind, spelling) in [
            (AnswerKind::Single, "single"),
            (AnswerKind::Many, "many"),
            (AnswerKind::Passages, "passages"),
            (AnswerKind::None, "none"),
            (AnswerKind::Error, "error"),
        ] {
            assert_eq!(kind.to_string(), spelling);
            let json = serde_json::to_string(&kind).expect("serialize answer kind");
            assert_eq!(json, format!("\"{spelling}\""));
            assert_eq!(
                serde_json::from_str::<AnswerKind>(&json).expect("deserialize answer kind"),
                kind
            );
        }
    }

    #[test]
    fn every_premise_state_on_the_wire_reaches_the_reader() {
        for (state, premise) in [
            (PremiseStateWire::Supported, Premise::Supported),
            (PremiseStateWire::Contradicted, Premise::Contradicted),
            (PremiseStateWire::NoEvidence, Premise::NoEvidence),
            (PremiseStateWire::Contested, Premise::Contested),
            (PremiseStateWire::Unknown, Premise::Unknown),
        ] {
            let wire = PremiseWire {
                state,
                asked: vec![[0x11; 16]],
                found: Vec::new(),
                contradiction: None,
                unknown: None,
                claims: Vec::new(),
                memories: Vec::new(),
            };
            assert_eq!(Premise::from(&wire), premise);
        }
    }

    /// A premise that cannot be judged gives the reader no verdict: it is
    /// never read as no evidence or a contradiction, whatever its reason.
    #[test]
    fn an_unknown_premise_gives_the_reader_no_verdict() {
        use brain_db_sdk::wire::types::{
            PremiseExtractionWire, PremiseMemoryWire, PremiseUnknownWire,
        };
        for reason in [
            PremiseUnknownWire::Unresolved,
            PremiseUnknownWire::ExtractionPending,
            PremiseUnknownWire::ExtractionFailed,
            PremiseUnknownWire::ReadFault,
        ] {
            let wire = PremiseWire {
                state: PremiseStateWire::Unknown,
                asked: vec![[0x11; 16]],
                found: Vec::new(),
                contradiction: None,
                unknown: Some(reason),
                claims: Vec::new(),
                memories: vec![PremiseMemoryWire {
                    memory: 7,
                    extraction: PremiseExtractionWire::Settled,
                    unresolved: 1,
                }],
            };
            let premise = Premise::from(&wire);
            assert_eq!(premise, Premise::Unknown);
            assert_eq!(premise.verdict(), None);
            assert_eq!(premise.to_string(), "unknown");
        }
        for (premise, verdict) in [
            (Premise::Supported, PremiseVerdict::Supported),
            (Premise::Contradicted, PremiseVerdict::Contradicted),
            (Premise::NoEvidence, PremiseVerdict::NoEvidence),
            (Premise::Contested, PremiseVerdict::Contested),
        ] {
            assert_eq!(premise.verdict(), Some(verdict));
            assert_eq!(verdict.to_string(), premise.to_string());
        }
    }

    #[test]
    fn native_shape_classification_is_independent_of_memory_count() {
        use AnswerKind::{Many, None, Single};
        use AnswerShapeWire::{Contested, Empty, Passages, Scalar, Set, Singular};

        for (shape, count, expected) in [
            (Passages, 0, AnswerKind::Passages),
            (Passages, 1, AnswerKind::Passages),
            (Passages, 10, AnswerKind::Passages),
            (Singular, 1, Single),
            (Scalar, 0, Single),
            (Set, 3, Many),
            (Contested, 3, Many),
            (Empty, 0, None),
        ] {
            assert_eq!(
                answer_kind(shape, count),
                expected,
                "{shape:?} with {count} memories"
            );
        }

        for (shape, kind) in [(Empty, None), (Passages, AnswerKind::Passages)] {
            let outcome = RecallOutcome {
                shape,
                memories: Vec::new(),
                sets: Sets::default(),
                paths: Paths::default(),
                checked_answer: Option::None,
                premise: Option::None,
                denial: Option::None,
                degraded: Option::None,
                latency_ms: 0,
            };
            assert_eq!(outcome.answer_kind(), kind);
            assert!(outcome.is_abstention());
        }
    }

    /// The answer's `degraded` field and the trace's embed flag both report
    /// the semantic lane missing; either one marks the recall degraded.
    #[test]
    fn a_recall_is_degraded_when_the_answer_or_its_trace_says_so() {
        use super::RecallDegradation;
        use brain_db_sdk::wire::types::RecallDegradedWire;
        let semantic = Some(RecallDegradation::SemanticUnavailable);
        assert_eq!(
            RecallDegradation::of(Some(RecallDegradedWire::SemanticUnavailable), false),
            semantic
        );
        assert_eq!(RecallDegradation::of(Option::None, true), semantic);
        assert_eq!(
            RecallDegradation::of(Some(RecallDegradedWire::SemanticUnavailable), true),
            semantic
        );
        assert_eq!(RecallDegradation::of(Option::None, false), Option::None);
        assert_eq!(
            RecallDegradation::SemanticUnavailable.id(),
            serde_json::to_value(RecallDegradation::SemanticUnavailable)
                .expect("serialize")
                .as_str()
                .expect("a string id"),
            "the report id is the wire name"
        );
    }

    /// A recall whose semantic lane read only part of the space, or read it
    /// through the approximate index, is degraded under its own reason; the
    /// trace's embed flag never replaces a reason the answer reported.
    #[test]
    fn a_partial_approximate_or_slot_bound_read_is_degraded_under_its_own_reason() {
        use super::RecallDegradation;
        use brain_db_sdk::wire::types::RecallDegradedWire;
        for (wire, reason, id) in [
            (
                RecallDegradedWire::SemanticPartial,
                RecallDegradation::SemanticPartial,
                "semantic_partial",
            ),
            (
                RecallDegradedWire::SlotsPartial,
                RecallDegradation::SlotsPartial,
                "slots_partial",
            ),
            (
                RecallDegradedWire::SemanticApproximate,
                RecallDegradation::SemanticApproximate,
                "semantic_approximate",
            ),
            (
                RecallDegradedWire::GraphWalk,
                RecallDegradation::GraphWalk,
                "graph_walk",
            ),
        ] {
            assert_eq!(RecallDegradation::of(Some(wire), false), Some(reason));
            assert_eq!(RecallDegradation::of(Some(wire), true), Some(reason));
            assert_eq!(reason.id(), id);
            assert_eq!(
                serde_json::to_value(reason).expect("serialize"),
                serde_json::json!(id),
                "the report id is the wire name"
            );
        }
    }
}
