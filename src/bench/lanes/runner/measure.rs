//! Enumerating the measured space and taking one traced RECALL per question.

use std::collections::BTreeMap;

use brain_db_sdk::wire::types::{
    MemoryListDirWire, MemoryListRequest, MemoryListSortWire, MemoryListStateWire,
};
use brain_db_sdk::CallOptions;
use brain_db_sdk::RecallBuilder;

use super::aggregate::{aggregate, Coverage};
use super::trace::{dropped_gold, gold_in_some_lane, project_trace, score_lists, TraceLists};
use super::{LanesConfig, LanesReport, QuestionObservation};
use crate::bench::lanes::gold::{
    identify_conversation, load_conversations, resolve_gold, GoldQuestion, GoldSet,
};
use crate::client::harness::{BrainEvalHarness, HarnessError};
use crate::client::Environment;

/// Enumerate every memory in the connected space, mapping each stored text to its ids.
///
/// Two turns deduplicated at write time share a text, so a text can carry several ids.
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
            q: None,
            state: MemoryListStateWire::Current,
            pipeline: None,
            speaker: None,
            entity: None,
            session: None,
            ids: Vec::new(),
            ingested_from: None,
            ingested_to: None,
            act_as: None,
        };
        let page = harness
            .client()
            .memory_list(&request, &CallOptions::default())
            .await?
            .value;
        for item in page.items {
            let ids = result.entry(item.text).or_default();
            if !ids.contains(&item.memory_id) {
                ids.push(item.memory_id);
            }
        }
        if page.next_cursor.is_empty() {
            break;
        }
        cursor = page.next_cursor;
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
/// The admin plane and credential relay come from `env`.
pub async fn run_lanes(
    config: &LanesConfig,
    env: &Environment,
) -> Result<(LanesReport, Vec<QuestionObservation>), String> {
    let depth = usize::try_from(config.top_k)
        .map_err(|_| "top_k does not fit the scoring depth type".to_owned())?;
    let harness = BrainEvalHarness::connect_in_namespace(
        config.endpoint,
        config.space_id,
        &config.namespace,
        env,
    )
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
            let mut builder = RecallBuilder::new(question.question.as_str())
                .max_results(config.top_k)
                .include_text(false)
                .include_edges(false)
                .include_graph(false)
                .trace(true);
            if let Some(window) = question.time_window(config.question_time) {
                builder = builder.time_window(window);
            }
            let request = builder.build();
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
