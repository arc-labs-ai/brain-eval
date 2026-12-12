//! This drives the measurement against an already-ingested space. It writes
//! nothing, synthesises no answer and calls no judge, so it needs no LLM credential.

use std::collections::{BTreeMap, BTreeSet};

use brain_db_sdk::wire::types::{
    MemoryListDirWire, MemoryListRequest, MemoryListSortWire, MemoryListTimeAxisWire,
    RecallCandidateKind, RecallTrace, RecallTraceRetrieverStatus, RetrieverNameWire, WireUuid,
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
/// The retriever lanes are each retriever's own pre-fusion candidate order.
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
    /// The statement retriever's candidate order.
    Statement,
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
            Self::Statement => "statement",
            Self::Fused => "fused",
            Self::Returned => "returned",
        }
    }

    fn for_retriever(name: RetrieverNameWire) -> Option<Self> {
        match name {
            RetrieverNameWire::Semantic => Some(Self::Semantic),
            RetrieverNameWire::Lexical => Some(Self::Lexical),
            RetrieverNameWire::Graph => Some(Self::Graph),
            RetrieverNameWire::Statement => Some(Self::Statement),
            RetrieverNameWire::Unknown => None,
        }
    }

    /// Every list whose metrics are reported.
    pub const ALL: [Self; 6] = [
        Self::Semantic,
        Self::Lexical,
        Self::Graph,
        Self::Statement,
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
    /// (`"semantic"`, `"lexical"`, `"graph"`, or `"statement"`).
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
            let TraceLists {
                lists,
                lanes,
                lane_candidates,
                fused_candidates,
            } = project_trace(trace, &returned);
            let metrics = score_lists(&lists, &gold.memory_ids, depth).ok_or_else(|| {
                format!("question {} has no gold memory ids", question.question_id)
            })?;
            let gold_dropped_by = dropped_gold(trace, &gold.memory_ids);
            observations.push(QuestionObservation {
                question_id: question.question_id.clone(),
                category: question.category,
                repetition,
                gold_memory_ids: gold.memory_ids.iter().copied().collect(),
                metrics,
                lanes,
                returned,
                gold_dropped_by,
                gold_in_some_lane: gold_in_some_lane(&lists, &gold.memory_ids),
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

struct TraceLists {
    lists: BTreeMap<ScoredList, Vec<u128>>,
    lanes: BTreeMap<String, LaneTrace>,
    lane_candidates: BTreeMap<String, Vec<LaneCandidate>>,
    fused_candidates: Vec<FusedCandidate>,
}

fn project_trace(trace: &RecallTrace, returned: &[u128]) -> TraceLists {
    let mut lists: BTreeMap<ScoredList, Vec<u128>> = BTreeMap::new();
    let mut lanes = BTreeMap::new();
    let mut lane_candidates: BTreeMap<String, Vec<LaneCandidate>> = BTreeMap::new();
    for entry in &trace.retrievers {
        let Some(list) = ScoredList::for_retriever(entry.name) else {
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
                        let list = ScoredList::for_retriever(*name)?;
                        Some((list.id().to_owned(), *score))
                    })
                    .collect(),
            })
            .collect()
    });
    lists.insert(ScoredList::Fused, fused);
    lists.insert(ScoredList::Returned, returned.to_vec());
    TraceLists {
        lists,
        lanes,
        lane_candidates,
        fused_candidates,
    }
}

fn gold_in_some_lane(lists: &BTreeMap<ScoredList, Vec<u128>>, gold: &BTreeSet<u128>) -> bool {
    [
        ScoredList::Semantic,
        ScoredList::Lexical,
        ScoredList::Graph,
        ScoredList::Statement,
    ]
    .iter()
    .filter_map(|list| lists.get(list))
    .any(|ids| ids.iter().any(|id| gold.contains(id)))
}

fn score_lists(
    lists: &BTreeMap<ScoredList, Vec<u128>>,
    gold: &BTreeSet<u128>,
    depth: usize,
) -> Option<BTreeMap<String, LaneMetrics>> {
    let mut metrics = BTreeMap::new();
    for list in ScoredList::ALL {
        // An absent pre-fusion lane yields no figure. Fused and Returned are always scored.
        let values = match lists.get(&list) {
            Some(values) => values,
            None if matches!(list, ScoredList::Fused | ScoredList::Returned) => {
                unreachable!("trace projection always inserts fused and returned lists")
            }
            None => continue,
        };
        metrics.insert(list.id().to_owned(), lane_metrics(values, gold, depth)?);
    }
    Some(metrics)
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
    let noise_floor = ScoredList::ALL
        .into_iter()
        .map(|list| {
            (
                list.id().to_owned(),
                list_noise_floor(list, config.repetitions, observations),
            )
        })
        .collect();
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

#[allow(clippy::cast_precision_loss)]
fn list_noise_floor(
    list: ScoredList,
    repetitions: usize,
    observations: &[QuestionObservation],
) -> BTreeMap<String, MetricSpread> {
    let mut metrics = BTreeMap::new();
    for name in ["recall_at_1", "recall_at_5", "recall_at_10", "mrr"] {
        let values = (0..repetitions)
            .filter_map(|repetition| {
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
                    None
                } else {
                    Some(values.iter().sum::<f64>() / values.len() as f64)
                }
            })
            .collect::<Vec<_>>();
        if let Some(spread) = metric_spread(&values) {
            metrics.insert(name.to_owned(), spread);
        }
    }
    metrics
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
    use super::*;
    use brain_db_sdk::wire::types::{
        RecallTraceAssembly, RecallTraceCandidate, RecallTraceEmbed, RecallTraceFilterChain,
        RecallTraceFusion, RecallTraceFusionItem, RecallTraceResolution,
        RecallTraceResolutionOutcome, RecallTraceRetriever,
    };

    fn trace_fixture(retrievers: Vec<RecallTraceRetriever>) -> RecallTrace {
        RecallTrace {
            retrievers,
            space_reads: vec![],
            filter_chain: RecallTraceFilterChain {
                before: 0,
                after_type: 0,
                after_temporal: 0,
                after_confidence: 0,
                after_tombstone: 0,
                after_supersession: 0,
                after_as_of: 0,
                after_limit: 0,
                dropped_by_type: vec![],
                dropped_by_temporal: vec![],
                dropped_by_confidence: vec![],
                dropped_by_tombstone: vec![],
                dropped_by_supersession: vec![],
                dropped_by_as_of: vec![],
                dropped_by_limit: vec![],
            },
            rerank: None,
            total_latency_ms: 0.0,
            fusion: None,
            assembly: RecallTraceAssembly {
                graph_only_demoted: vec![],
                statement_sourced: vec![],
                projector_dropped: vec![],
                order_into_resolution: vec![],
            },
            resolution: RecallTraceResolution {
                outcome: RecallTraceResolutionOutcome::NotDeclared,
                gaps: vec![],
            },
            embed: RecallTraceEmbed {
                cue_latency_ms: 0.0,
                query_latency_ms: 0.0,
                query_reused_cue: false,
                query_hedge_fired: false,
                query_hedge_won: false,
            },
        }
    }

    fn statement_trace() -> RecallTrace {
        let mut trace = trace_fixture(vec![RecallTraceRetriever {
            name: RetrieverNameWire::Statement,
            status: RecallTraceRetrieverStatus::Success,
            status_detail: String::new(),
            latency_ms: 1.0,
            candidate_count: 1,
            candidates: vec![RecallTraceCandidate {
                item_id: 42,
                kind: RecallCandidateKind::Memory,
                text: "evidence memory".into(),
                score: 0.75,
            }],
        }]);
        trace.retrievers.extend(empty_retrievers());
        trace.fusion = Some(RecallTraceFusion {
            items: vec![RecallTraceFusionItem {
                memory_id: 42,
                rrf_score: 0.015625,
                lane_scores: vec![
                    (RetrieverNameWire::Statement, 0.75),
                    (RetrieverNameWire::Unknown, 0.25),
                ],
            }],
        });

        trace
    }

    #[test]
    fn run_report_projects_statement_lane_and_fusion_score() {
        let trace = statement_trace();
        let projected = project_trace(&trace, &[42]);

        assert_eq!(projected.lists.get(&ScoredList::Statement), Some(&vec![42]));
        assert!(projected.lists[&ScoredList::Graph].is_empty());
        let metrics =
            score_lists(&projected.lists, &BTreeSet::from([42]), 10).expect("fixture has gold");
        assert_eq!(metrics["statement"].recall_at_1, 1.0);
        for lane in ["semantic", "lexical", "graph"] {
            assert_eq!(metrics[lane].recall_at_1, 0.0);
        }
        assert_eq!(projected.lanes["statement"].memory_candidates, 1);
        assert!(!projected.lanes.contains_key("unknown"));
        let candidates = &projected.lane_candidates["statement"];
        assert_eq!(candidates.len(), 1);
        assert_eq!((candidates[0].item_id, candidates[0].score), (42, 0.75));
        assert!(projected.lane_candidates["graph"].is_empty());
        assert_eq!(projected.fused_candidates.len(), 1);
        let fused = &projected.fused_candidates[0];
        assert_eq!(fused.memory_id, 42);
        assert_eq!(
            fused.lane_scores,
            BTreeMap::from([("statement".into(), 0.75)])
        );
    }

    fn empty_retrievers() -> Vec<RecallTraceRetriever> {
        [
            RetrieverNameWire::Semantic,
            RetrieverNameWire::Lexical,
            RetrieverNameWire::Graph,
            RetrieverNameWire::Unknown,
        ]
        .into_iter()
        .map(|name| RecallTraceRetriever {
            name,
            status: RecallTraceRetrieverStatus::Success,
            status_detail: String::new(),
            latency_ms: 0.0,
            candidate_count: 0,
            candidates: vec![],
        })
        .collect()
    }

    #[test]
    fn run_report_omits_untraced_statement_lane() {
        let trace = trace_fixture(empty_retrievers());
        let projected = project_trace(&trace, &[]);
        let metrics =
            score_lists(&projected.lists, &BTreeSet::from([42]), 10).expect("fixture has gold");

        assert!(!projected.lists.contains_key(&ScoredList::Statement));
        assert!(!projected.lanes.contains_key("statement"));
        assert!(!projected.lane_candidates.contains_key("statement"));
        assert!(!metrics.contains_key("statement"));
        assert_eq!(metrics.len(), 5);
    }

    #[test]
    fn run_report_omits_untraced_graph_lane() {
        let mut trace = statement_trace();
        trace
            .retrievers
            .retain(|lane| lane.name != RetrieverNameWire::Graph);
        let projected = project_trace(&trace, &[42]);
        let metrics =
            score_lists(&projected.lists, &BTreeSet::from([42]), 10).expect("fixture has gold");

        assert!(
            !metrics.contains_key("graph"),
            "absent graph lane has no metric"
        );
        for lane in ["semantic", "lexical", "statement", "fused", "returned"] {
            assert!(metrics.contains_key(lane), "missing {lane} metric");
        }
    }

    #[test]
    fn run_report_noise_floor_uses_only_measured_repetitions() {
        let mut observations = [QuestionObservation {
            question_id: "sample-0001".into(),
            category: None,
            repetition: 0,
            gold_memory_ids: vec![42],
            metrics: BTreeMap::new(),
            lanes: BTreeMap::new(),
            returned: vec![],
            gold_dropped_by: BTreeMap::new(),
            gold_in_some_lane: false,
            fused_candidates: vec![],
            lane_candidates: BTreeMap::new(),
        }];
        assert!(
            list_noise_floor(ScoredList::Statement, 2, &observations).is_empty(),
            "unmeasured statement lane has no noise floor"
        );

        let metric = lane_metrics(&[7, 42], &BTreeSet::from([42]), 10).expect("fixture has gold");
        observations[0].metrics.insert("statement".into(), metric);
        let noise_floor = list_noise_floor(ScoredList::Statement, 2, &observations);
        assert_eq!(noise_floor["mrr"].mean, metric.mrr);
    }

    #[test]
    fn run_report_gold_in_some_lane_counts_statement_before_fusion() {
        let mut trace = statement_trace();
        let gold = BTreeSet::from([42]);
        trace.fusion = None;
        let projected = project_trace(&trace, &[]);
        assert!(
            gold_in_some_lane(&projected.lists, &gold),
            "statement lane surfaced gold"
        );

        let mut trace = statement_trace();
        trace
            .retrievers
            .retain(|lane| lane.name != RetrieverNameWire::Statement);
        let projected = project_trace(&trace, &[42]);
        assert_eq!(projected.lists[&ScoredList::Fused], vec![42]);
        assert_eq!(projected.lists[&ScoredList::Returned], vec![42]);
        assert!(
            !gold_in_some_lane(&projected.lists, &gold),
            "gold appears only after fusion"
        );
    }

    #[test]
    fn run_report_scored_lists_have_distinct_ids() {
        let ids = ScoredList::ALL
            .iter()
            .map(|list| list.id())
            .collect::<BTreeSet<_>>();
        assert_eq!(ids.len(), ScoredList::ALL.len());
    }

    #[test]
    fn run_report_scored_list_ids_are_stable() {
        assert_eq!(ScoredList::Semantic.id(), "semantic");
        assert_eq!(ScoredList::Lexical.id(), "lexical");
        assert_eq!(ScoredList::Graph.id(), "graph");
        assert_eq!(ScoredList::Statement.id(), "statement");
        assert_eq!(ScoredList::Fused.id(), "fused");
        assert_eq!(ScoredList::Returned.id(), "returned");
    }
}
