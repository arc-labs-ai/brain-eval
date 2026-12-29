//! This drives the measurement against an already-ingested space. It writes
//! nothing, synthesises no answer and calls no judge, so it needs no LLM credential.

use std::collections::BTreeMap;

use brain_db_sdk::wire::types::{RecallTraceLane, RetrieverNameWire, WireUuid};

use crate::bench::lanes::metrics::{LaneMetrics, MetricSpread};

mod aggregate;
mod measure;
mod trace;

pub use measure::{memories_by_text, run_lanes};

/// Which ranked list a figure was scored over.
///
/// The retriever lanes are each lane's own pre-fusion candidate order; the
/// statement family runs three lanes (`statement_lexical`, `statement_vector`
/// and `hype`), each scored on its own. `Fused` is the rank-fusion output; `Returned` is the list RECALL hands
/// the caller after the filter chain, the answer-shape router and the
/// `top_k` cap. Scoring both is what separates a ranking change from a
/// change in what the caller is actually given.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ScoredList {
    /// The semantic lane's candidate order.
    Semantic,
    /// The memory-lexical lane's candidate order.
    MemoryLexical,
    /// The typed-graph lane's candidate order.
    TypedGraph,
    /// The statement-lexical lane's candidate order.
    StatementLexical,
    /// The statement-vector lane's candidate order.
    StatementVector,
    /// The answered-question (HyPE) lane's candidate order.
    Hype,
    /// The rank-fusion candidate order.
    Fused,
    /// The final list returned by RECALL.
    Returned,
}

impl ScoredList {
    /// Return the stable report key for this list.
    pub const fn id(self) -> &'static str {
        match self {
            Self::Semantic => "semantic",
            Self::MemoryLexical => "memory_lexical",
            Self::TypedGraph => "typed_graph",
            Self::StatementLexical => "statement_lexical",
            Self::StatementVector => "statement_vector",
            Self::Hype => "hype",
            Self::Fused => "fused",
            Self::Returned => "returned",
        }
    }

    /// The scored list a retriever lane feeds; `None` for a lane that is not
    /// a pre-fusion retriever.
    const fn for_lane(lane: RecallTraceLane) -> Option<Self> {
        match lane {
            RecallTraceLane::Semantic => Some(Self::Semantic),
            RecallTraceLane::MemoryLexical => Some(Self::MemoryLexical),
            RecallTraceLane::TypedGraph => Some(Self::TypedGraph),
            RecallTraceLane::StatementLexical => Some(Self::StatementLexical),
            RecallTraceLane::StatementVector => Some(Self::StatementVector),
            RecallTraceLane::Hype => Some(Self::Hype),
            RecallTraceLane::StatementSubject
            | RecallTraceLane::ReverseIndex
            | RecallTraceLane::OccurrenceWalk
            | RecallTraceLane::Coverage
            | RecallTraceLane::Hydration => None,
        }
    }

    /// The pre-fusion retriever lanes.
    pub const LANES: [Self; 6] = [
        Self::Semantic,
        Self::MemoryLexical,
        Self::TypedGraph,
        Self::StatementLexical,
        Self::StatementVector,
        Self::Hype,
    ];

    /// Every list whose metrics are reported.
    pub const ALL: [Self; 8] = [
        Self::Semantic,
        Self::MemoryLexical,
        Self::TypedGraph,
        Self::StatementLexical,
        Self::StatementVector,
        Self::Hype,
        Self::Fused,
        Self::Returned,
    ];
}

/// The report name of the lane a trace entry reports.
const fn lane_name(lane: RecallTraceLane) -> &'static str {
    match lane {
        RecallTraceLane::Semantic => "semantic",
        RecallTraceLane::MemoryLexical => "memory_lexical",
        RecallTraceLane::TypedGraph => "typed_graph",
        RecallTraceLane::StatementLexical => "statement_lexical",
        RecallTraceLane::StatementVector => "statement_vector",
        RecallTraceLane::Hype => "hype",
        RecallTraceLane::StatementSubject => "statement_subject",
        RecallTraceLane::ReverseIndex => "reverse_index",
        RecallTraceLane::OccurrenceWalk => "occurrence_walk",
        RecallTraceLane::Coverage => "coverage",
        RecallTraceLane::Hydration => "hydration",
    }
}

/// The report name of a retriever family, the key fusion scores carry.
const fn retriever_family_name(name: RetrieverNameWire) -> &'static str {
    match name {
        RetrieverNameWire::Semantic => "semantic",
        RetrieverNameWire::Lexical => "lexical",
        RetrieverNameWire::Graph => "graph",
        RetrieverNameWire::Statement => "statement",
    }
}

/// What one retriever lane did on one query, and what kinds of item it surfaced.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LaneTrace {
    /// `success`, `skipped`, `timeout`, `failure` or `unknown`.
    pub status: String,
    /// The skip reason or error message the lane reported; empty on success.
    pub status_detail: String,
    /// Candidates the lane reported contributing before fusion.
    pub candidate_count: u32,
    /// Memory-kind candidates, the only ones a gold memory id can match.
    pub memory_candidates: usize,
    /// Statement-kind candidates.
    pub statement_candidates: usize,
    /// Entity-kind candidates.
    pub entity_candidates: usize,
    /// Relation-kind candidates.
    pub relation_candidates: usize,
    /// Lane wall-time in milliseconds.
    pub latency_ms: f64,
}

/// One fused candidate's raw per-lane scores, exactly as the fusion stage
/// consumed them. Present only for candidates the fusion trace reported.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FusedCandidate {
    /// The candidate memory id.
    pub memory_id: u128,
    /// Raw score per contributing retriever family, keyed by family name
    /// (`"semantic"`, `"lexical"`, `"graph"`, or `"statement"`); fusion
    /// scores the statement-family lanes under one `"statement"` key.
    pub lane_scores: BTreeMap<String, f32>,
}

/// One candidate a lane contributed, at its position in that lane's rank
/// order. Rank is the 1-based index of this entry in the lane's list.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LaneCandidate {
    /// Raw id of the surfaced item, interpreted by `kind`.
    pub item_id: u128,
    /// Which typed-graph item kind `item_id` names: `"memory"`,
    /// `"statement"`, `"entity"` or `"relation"`.
    pub kind: String,
    /// This lane's raw score for this item.
    pub score: f32,
}

/// One question, measured once.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct QuestionObservation {
    /// `<sample_id>-<4-digit index>`.
    pub question_id: String,
    /// LoCoMo's numeric category, when the file carries one.
    pub category: Option<u8>,
    /// Which repetition over fixed inputs produced this.
    pub repetition: usize,
    /// The memory ids holding the question's evidence turns.
    pub gold_memory_ids: Vec<u128>,
    /// Metrics by [`ScoredList::id`].
    pub metrics: BTreeMap<String, LaneMetrics>,
    /// Lane outcomes by lane id.
    pub lanes: BTreeMap<String, LaneTrace>,
    /// The ids RECALL returned, in order.
    pub returned: Vec<u128>,
    /// Gold ids removed by each filter-chain step that removed one.
    pub gold_dropped_by: BTreeMap<String, Vec<u128>>,
    /// Whether any lane surfaced a gold memory at any depth.
    pub gold_in_some_lane: bool,
    /// Every fused candidate's raw per-lane scores, in fused order.
    pub fused_candidates: Vec<FusedCandidate>,
    /// Each lane's candidate list in that lane's rank order, keyed by lane id.
    pub lane_candidates: BTreeMap<String, Vec<LaneCandidate>>,
}

/// How a lanes run was configured.
#[derive(Debug, Clone)]
pub struct LanesConfig {
    /// Data-plane address of the engine under test.
    pub endpoint: std::net::SocketAddr,
    /// Tenant namespace the space belongs to.
    pub namespace: String,
    /// The already-ingested space to measure.
    pub space_id: WireUuid,
    /// Path to `locomo10.json`.
    pub dataset: std::path::PathBuf,
    /// RECALL result cap, and the depth every reciprocal rank is scored to.
    pub top_k: u32,
    /// How many times to repeat the whole question set over fixed inputs.
    pub repetitions: usize,
    /// Whether each recall carries the instant its question is asked.
    pub question_time: bool,
    /// Cap on questions measured; `None` measures every scoreable question.
    pub max_questions: Option<usize>,
    /// Names the engine configuration under test.
    pub label: String,
}

/// What a lanes run measured.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LanesReport {
    /// The engine configuration this run was labelled with.
    pub label: String,
    /// The conversation the space was found to hold.
    pub conversation_id: String,
    /// Turns the conversation has.
    pub turns_in_conversation: usize,
    /// Turns whose text was found verbatim among the space's memories.
    pub turns_matched_to_memories: usize,
    /// Distinct memories enumerated in the space.
    pub memories_in_space: usize,
    /// Questions the conversation carries.
    pub questions_total: usize,
    /// Questions with at least one gold memory id, the measured population.
    pub questions_scoreable: usize,
    /// Evidence references naming no turn in the conversation.
    pub unresolved_evidence_refs: usize,
    /// Evidence turns whose text matched no memory in the space.
    pub unmatched_evidence_turns: usize,
    /// Repetitions over fixed inputs.
    pub repetitions: usize,
    /// The RECALL cap and scoring depth used.
    pub top_k: u32,
    /// Whether each recall carried the instant its question is asked.
    pub question_time: bool,
    /// Per list id, per metric name, the spread of that metric's per-repetition mean.
    pub noise_floor: BTreeMap<String, BTreeMap<String, MetricSpread>>,
    /// Per list id, per LoCoMo category, the mean of each metric over every repetition.
    pub by_category: BTreeMap<String, BTreeMap<String, LaneMetrics>>,
    /// Fraction of questions whose gold was somewhere in some lane's candidates.
    pub gold_in_some_lane: f64,
    /// How many gold ids each filter-chain step removed across the run.
    pub gold_dropped_by: BTreeMap<String, usize>,
    /// Observations recorded.
    pub observations: usize,
}

#[cfg(test)]
mod tests;
