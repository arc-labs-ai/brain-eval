//! This drives the measurement against an already-ingested space. It writes
//! nothing, synthesises no answer and calls no judge, so it needs no LLM credential.

use std::collections::{BTreeMap, BTreeSet};

use brain_db_sdk::wire::types::{
    MemoryListDirWire, MemoryListRequest, MemoryListSortWire, MemoryListTimeAxisWire,
    RecallCandidateKind, RecallTraceRetrieverStatus, RetrieverNameWire, WireUuid,
};
use brain_db_sdk::CallOptions;
use brain_db_sdk::RecallBuilder;

use crate::bench::lanes::gold::{
    identify_conversation, load_conversations, resolve_gold, GoldQuestion, GoldSet,
};
use crate::bench::lanes::metrics::{lane_metrics, metric_spread, LaneMetrics, MetricSpread};
use crate::client::harness::{BrainEvalHarness, HarnessError};

/// Which ranked list a figure was scored over.
///
/// The three lanes are each retriever's own pre-fusion candidate order.
/// `Fused` is the rank-fusion output; `Returned` is the list RECALL hands
/// the caller after the filter chain, the answer-shape router and the
/// `top_k` cap. Scoring both is what separates a ranking change from a
/// change in what the caller is actually given.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ScoredList {
    /// The semantic retriever's candidate order.
    Semantic,
    /// The lexical retriever's candidate order.
    Lexical,
    /// The graph retriever's candidate order.
    Graph,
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
            Self::Lexical => "lexical",
            Self::Graph => "graph",
            Self::Fused => "fused",
            Self::Returned => "returned",
        }
    }

    /// Every list whose metrics are reported.
    pub const ALL: [Self; 5] = [
        Self::Semantic,
        Self::Lexical,
        Self::Graph,
        Self::Fused,
        Self::Returned,
    ];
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
    /// Raw score per contributing lane, keyed by lane id
    /// (`"semantic"` / `"lexical"` / `"graph"`).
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

/// Enumerate every memory in the connected space, mapping each stored text to its ids.
///
/// Two turns deduplicated at write time share a text, so a text can carry several ids.
/// `salience_max` is always a bound: `1.0` makes the upper end unbounded, while `0.0`
/// returns nothing.
///
/// # Errors
/// Returns the harness error that ended the enumeration.
pub async fn memories_by_text(
    harness: &BrainEvalHarness,
) -> Result<BTreeMap<String, Vec<u128>>, HarnessError> {
    let mut cursor = Vec::new();
    let mut result: BTreeMap<String, Vec<u128>> = BTreeMap::new();
    loop {
        let request = MemoryListRequest {
            sort: MemoryListSortWire::Created,
            dir: MemoryListDirWire::Asc,
            limit: 100,
            cursor: cursor.clone(),
            kinds: Vec::new(),
            include_tombstoned: false,
            time_axis: MemoryListTimeAxisWire::Created,
            from_unix_nanos: 0,
            to_unix_nanos: 0,
            salience_min: 0.0,
            salience_max: 1.0,
            text_contains: String::new(),
            act_as: None,
        };
        let frames = harness
            .client()
            .memory_list_frames(&request, &CallOptions::default())
            .await?
            .value;
        for frame in &frames {
            for item in &frame.items {
                let ids = result.entry(item.text.clone()).or_default();
                if !ids.contains(&item.memory_id) {
                    ids.push(item.memory_id);
                }
            }
        }
        let next = frames
            .last()
            .map_or_else(Vec::new, |frame| frame.next_cursor.clone());
        if next.is_empty() {
            break;
        }
        cursor = next;
    }
    for ids in result.values_mut() {
        ids.sort_unstable();
    }
    Ok(result)
}

/// Measure one already-ingested space, one traced RECALL per question per repetition.
///
/// # Errors
/// Returns the reason the dataset could not be read, the space held no recognisable
/// conversation, or a RECALL failed.
pub async fn run_lanes(
    config: &LanesConfig,
) -> Result<(LanesReport, Vec<QuestionObservation>), String> {
    let depth = usize::try_from(config.top_k)
        .map_err(|_| "top_k does not fit the scoring depth type".to_owned())?;
    let harness =
        BrainEvalHarness::connect_in_namespace(config.endpoint, config.space_id, &config.namespace)
            .await
            .map_err(|e| e.to_string())?;
    let memories = memories_by_text(&harness)
        .await
        .map_err(|e| e.to_string())?;
    let conversations = load_conversations(&config.dataset)?;
    let Some((conversation, matched)) = identify_conversation(&conversations, &memories) else {
        return Err("the space holds no turn of any loaded conversation".to_owned());
    };
    let all_gold = resolve_gold(conversation, &memories);
    let unresolved = all_gold.iter().map(|gold| gold.unresolved_refs.len()).sum();
    let unmatched = all_gold.iter().map(|gold| gold.unmatched_turns.len()).sum();
    let selected: Vec<(&GoldQuestion, &GoldSet)> = conversation
        .questions
        .iter()
        .zip(&all_gold)
        .filter(|(_, gold)| !gold.memory_ids.is_empty())
        .take(config.max_questions.unwrap_or(usize::MAX))
        .collect();
    let mut observations = Vec::new();
    for repetition in 0..config.repetitions {
        for (question, gold) in &selected {
            let request = RecallBuilder::new(question.question.as_str())
                .max_results(config.top_k)
                .include_text(false)
                .include_edges(false)
                .include_graph(false)
                .trace(true)
                .build();
            let frames = harness
                .client()
                .recall_frames(&request, &CallOptions::default())
                .await
                .map_err(|e| e.to_string())?
                .value;
            let returned = frames
                .iter()
                .flat_map(|frame| frame.memories.iter().map(|memory| memory.memory_id))
                .collect::<Vec<_>>();
            let Some(trace) = frames.last().and_then(|frame| frame.trace.as_ref()) else {
                return Err(format!(
                    "question {}: engine returned no trace, so no lane can be attributed",
                    question.question_id
                ));
            };
            let mut lists: BTreeMap<ScoredList, Vec<u128>> = BTreeMap::new();
            let mut lanes = BTreeMap::new();
            let mut lane_candidates: BTreeMap<String, Vec<LaneCandidate>> = BTreeMap::new();
            for entry in &trace.retrievers {
                let Some(list) = (match entry.name {
                    RetrieverNameWire::Semantic => Some(ScoredList::Semantic),
                    RetrieverNameWire::Lexical => Some(ScoredList::Lexical),
                    RetrieverNameWire::Graph => Some(ScoredList::Graph),
                    RetrieverNameWire::Statement | RetrieverNameWire::Unknown => None,
                }) else {
                    continue;
                };
                let mut counts = [0_usize; 4];
                let ranked = entry
                    .candidates
                    .iter()
                    .filter_map(|candidate| {
                        let index = match candidate.kind {
                            RecallCandidateKind::Memory => 0,
                            RecallCandidateKind::Statement => 1,
                            RecallCandidateKind::Entity => 2,
                            RecallCandidateKind::Relation => 3,
                            RecallCandidateKind::Unknown => return None,
                        };
                        counts[index] += 1;
                        (candidate.kind == RecallCandidateKind::Memory).then_some(candidate.item_id)
                    })
                    .collect::<Vec<_>>();
                lists.insert(list, ranked);
                lanes.insert(
                    list.id().to_owned(),
                    LaneTrace {
                        status: status_name(entry.status).to_owned(),
                        status_detail: entry.status_detail.clone(),
                        candidate_count: entry.candidate_count,
                        memory_candidates: counts[0],
                        statement_candidates: counts[1],
                        entity_candidates: counts[2],
                        relation_candidates: counts[3],
                        latency_ms: entry.latency_ms,
                    },
                );
                lane_candidates.insert(
                    list.id().to_owned(),
                    entry
                        .candidates
                        .iter()
                        .map(|c| LaneCandidate {
                            item_id: c.item_id,
                            kind: candidate_kind_name(c.kind).to_owned(),
                            score: c.score,
                        })
                        .collect(),
                );
            }
            let fused = trace.fusion.as_ref().map_or_else(Vec::new, |fusion| {
                fusion.items.iter().map(|item| item.memory_id).collect()
            });
            let fused_candidates = trace.fusion.as_ref().map_or_else(Vec::new, |fusion| {
                fusion
                    .items
                    .iter()
                    .map(|item| FusedCandidate {
                        memory_id: item.memory_id,
                        lane_scores: item
                            .lane_scores
                            .iter()
                            .filter_map(|(name, score)| {
                                let key = match name {
                                    RetrieverNameWire::Semantic => Some("semantic"),
                                    RetrieverNameWire::Lexical => Some("lexical"),
                                    RetrieverNameWire::Graph => Some("graph"),
                                    RetrieverNameWire::Statement => Some("statement"),
                                    RetrieverNameWire::Unknown => None,
                                }?;
                                Some((key.to_owned(), *score))
                            })
                            .collect(),
                    })
                    .collect()
            });
            lists.insert(ScoredList::Fused, fused);
            lists.insert(ScoredList::Returned, returned.clone());
            let mut metrics = BTreeMap::new();
            for list in ScoredList::ALL {
                let values = lists.get(&list).expect("all scored lists are inserted");
                let value = lane_metrics(values, &gold.memory_ids, depth).ok_or_else(|| {
                    format!("question {} has no gold memory ids", question.question_id)
                })?;
                metrics.insert(list.id().to_owned(), value);
            }
            let gold_dropped_by = dropped_gold(trace, &gold.memory_ids);
            let gold_in_some_lane = [ScoredList::Semantic, ScoredList::Lexical, ScoredList::Graph]
                .iter()
                .filter_map(|list| lists.get(list))
                .any(|ids| ids.iter().any(|id| gold.memory_ids.contains(id)));
            observations.push(QuestionObservation {
                question_id: question.question_id.clone(),
                category: question.category,
                repetition,
                gold_memory_ids: gold.memory_ids.iter().copied().collect(),
                metrics,
                lanes,
                returned,
                gold_dropped_by,
                gold_in_some_lane,
                fused_candidates,
                lane_candidates,
            });
        }
    }
    let coverage = Coverage {
        matched,
        memories: memories.len(),
        unresolved,
        unmatched,
        scoreable: selected.len(),
    };
    let report = aggregate(config, conversation, &coverage, &observations);
    Ok((report, observations))
}

fn status_name(status: RecallTraceRetrieverStatus) -> &'static str {
    match status {
        RecallTraceRetrieverStatus::Success => "success",
        RecallTraceRetrieverStatus::Skipped => "skipped",
        RecallTraceRetrieverStatus::Timeout => "timeout",
        RecallTraceRetrieverStatus::Failure => "failure",
        RecallTraceRetrieverStatus::Unknown => "unknown",
    }
}

fn candidate_kind_name(kind: RecallCandidateKind) -> &'static str {
    match kind {
        RecallCandidateKind::Memory => "memory",
        RecallCandidateKind::Statement => "statement",
        RecallCandidateKind::Entity => "entity",
        RecallCandidateKind::Relation => "relation",
        RecallCandidateKind::Unknown => "unknown",
    }
}

fn dropped_gold(
    trace: &brain_db_sdk::wire::types::RecallTrace,
    gold: &BTreeSet<u128>,
) -> BTreeMap<String, Vec<u128>> {
    let fc = &trace.filter_chain;
    let raw: [(&str, Vec<u128>); 7] = [
        ("type", fc.dropped_by_type.to_vec()),
        ("temporal", fc.dropped_by_temporal.to_vec()),
        ("confidence", fc.dropped_by_confidence.to_vec()),
        ("tombstone", fc.dropped_by_tombstone.to_vec()),
        (
            "supersession",
            fc.dropped_by_supersession
                .iter()
                .map(|item| item.id)
                .collect(),
        ),
        (
            "as_of",
            fc.dropped_by_as_of.iter().map(|item| item.id).collect(),
        ),
        (
            "limit",
            fc.dropped_by_limit.iter().map(|item| item.id).collect(),
        ),
    ];
    raw.into_iter()
        .filter_map(|(name, ids)| {
            let ids = ids
                .into_iter()
                .filter(|id| gold.contains(id))
                .collect::<Vec<_>>();
            (!ids.is_empty()).then_some((name.to_owned(), ids))
        })
        .collect()
}

#[allow(clippy::cast_precision_loss)]
/// How much of the conversation could be labelled at all, which bounds every
/// figure computed from it.
struct Coverage {
    /// Turns whose text was found verbatim among the space's memories.
    matched: usize,
    /// Distinct memories enumerated in the space.
    memories: usize,
    /// Evidence references naming no turn in the conversation.
    unresolved: usize,
    /// Evidence turns whose text matched no memory in the space.
    unmatched: usize,
    /// Questions with at least one gold memory id.
    scoreable: usize,
}

fn aggregate(
    config: &LanesConfig,
    conversation: &crate::bench::lanes::gold::LanesConversation,
    coverage: &Coverage,
    observations: &[QuestionObservation],
) -> LanesReport {
    let mut noise_floor = BTreeMap::new();
    for list in ScoredList::ALL {
        let mut metrics = BTreeMap::new();
        for name in ["recall_at_1", "recall_at_5", "recall_at_10", "mrr"] {
            let values = (0..config.repetitions)
                .map(|repetition| {
                    let rows = observations
                        .iter()
                        .filter(|observation| observation.repetition == repetition);
                    let values = rows
                        .filter_map(|observation| {
                            observation
                                .metrics
                                .get(list.id())
                                .map(|metric| metric_value(metric, name))
                        })
                        .collect::<Vec<_>>();
                    if values.is_empty() {
                        0.0
                    } else {
                        values.iter().sum::<f64>() / values.len() as f64
                    }
                })
                .collect::<Vec<_>>();
            if let Some(spread) = metric_spread(&values) {
                metrics.insert(name.to_owned(), spread);
            }
        }
        noise_floor.insert(list.id().to_owned(), metrics);
    }
    let mut by_category = BTreeMap::new();
    for list in ScoredList::ALL {
        let mut categories: BTreeMap<String, Vec<LaneMetrics>> = BTreeMap::new();
        for observation in observations {
            if let Some(metric) = observation.metrics.get(list.id()) {
                categories
                    .entry(
                        observation
                            .category
                            .map_or_else(|| "unknown".to_owned(), |category| category.to_string()),
                    )
                    .or_default()
                    .push(*metric);
            }
        }
        by_category.insert(
            list.id().to_owned(),
            categories
                .into_iter()
                .map(|(category, values)| (category, mean_metrics(&values)))
                .collect(),
        );
    }
    let mut gold_dropped_by = BTreeMap::new();
    for observation in observations {
        for (step, ids) in &observation.gold_dropped_by {
            *gold_dropped_by.entry(step.clone()).or_insert(0) += ids.len();
        }
    }
    let gold_in_some_lane = if observations.is_empty() {
        0.0
    } else {
        observations
            .iter()
            .filter(|observation| observation.gold_in_some_lane)
            .count() as f64
            / observations.len() as f64
    };
    LanesReport {
        label: config.label.clone(),
        conversation_id: conversation.sample_id.clone(),
        turns_in_conversation: conversation.turns.len(),
        turns_matched_to_memories: coverage.matched,
        memories_in_space: coverage.memories,
        questions_total: conversation.questions.len(),
        questions_scoreable: coverage.scoreable,
        unresolved_evidence_refs: coverage.unresolved,
        unmatched_evidence_turns: coverage.unmatched,
        repetitions: config.repetitions,
        top_k: config.top_k,
        noise_floor,
        by_category,
        gold_in_some_lane,
        gold_dropped_by,
        observations: observations.len(),
    }
}

fn metric_value(metric: &LaneMetrics, name: &str) -> f64 {
    match name {
        "recall_at_1" => metric.recall_at_1,
        "recall_at_5" => metric.recall_at_5,
        "recall_at_10" => metric.recall_at_10,
        "mrr" => metric.mrr,
        _ => 0.0,
    }
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn mean_metrics(values: &[LaneMetrics]) -> LaneMetrics {
    let n = values.len() as f64;
    LaneMetrics {
        recall_at_1: values.iter().map(|v| v.recall_at_1).sum::<f64>() / n,
        recall_at_5: values.iter().map(|v| v.recall_at_5).sum::<f64>() / n,
        recall_at_10: values.iter().map(|v| v.recall_at_10).sum::<f64>() / n,
        mrr: values.iter().map(|v| v.mrr).sum::<f64>() / n,
        ranked_len: (values.iter().map(|v| v.ranked_len as f64).sum::<f64>() / n).round() as usize,
    }
}

#[cfg(test)]
mod tests {
    use super::ScoredList;
    use std::collections::BTreeSet;

    #[test]
    fn every_scored_list_has_a_distinct_id() {
        let ids = ScoredList::ALL
            .iter()
            .map(|list| list.id())
            .collect::<BTreeSet<_>>();
        assert_eq!(ids.len(), 5);
    }

    #[test]
    fn scored_list_ids_are_stable() {
        assert_eq!(ScoredList::Semantic.id(), "semantic");
        assert_eq!(ScoredList::Lexical.id(), "lexical");
        assert_eq!(ScoredList::Graph.id(), "graph");
        assert_eq!(ScoredList::Fused.id(), "fused");
        assert_eq!(ScoredList::Returned.id(), "returned");
    }
}
