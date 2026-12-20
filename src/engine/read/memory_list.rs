//! Post-ingest MEMORY_LIST walk that verifies what a space holds.

use std::collections::HashSet;

use tracing::warn;

use crate::client::harness::BrainEvalHarness;
use crate::config::Redactor;
use brain_db_sdk::wire::types::{
    permissions, MemoryKindWire, MemoryListDirWire, MemoryListRequest, MemoryListSortWire,
    MemoryListStateWire, WireMemoryId,
};
use brain_db_sdk::CallOptions;

/// Enumerate the calling space's memories via MEMORY_LIST, paginating with
/// the opaque keyset cursor until exhausted, and print a verification
/// summary. Best-effort: a failed page is logged and stops the walk, never
/// aborts the run. Delegated ingest checks the exact acknowledged source IDs.
pub async fn verify_memory_list(
    harness: &BrainEvalHarness,
    conv_key: &str,
    stored: u64,
    expected_ids: Option<&[WireMemoryId]>,
    redactor: &Redactor,
) {
    const PAGE: u32 = 100;
    let mut cursor: Vec<u8> = Vec::new();
    let mut texts: Vec<String> = Vec::new();
    let mut listed: u64 = 0;
    let mut remaining = expected_ids.map(|ids| ids.iter().copied().collect::<HashSet<_>>());
    let mut unexpected = false;
    loop {
        let request = MemoryListRequest {
            sort: MemoryListSortWire::Created,
            dir: MemoryListDirWire::Asc,
            limit: PAGE,
            cursor: cursor.clone(),
            kinds: if expected_ids.is_some() {
                vec![MemoryKindWire::Episodic, MemoryKindWire::Semantic]
            } else {
                Vec::new()
            },
            q: None,
            state: MemoryListStateWire::Current,
            pipeline: None,
            speaker: None,
            entity: None,
            session: None,
            ids: Vec::new(),
            ingested_from: None,
            ingested_to: None,
            act_as: harness.act_as(permissions::RECALL),
        };
        let page = match harness
            .client()
            .memory_list(&request, &CallOptions::default())
            .await
        {
            Ok(page) => page.value,
            Err(e) => {
                warn!(
                    conversation = %conv_key,
                    error = %e,
                    "MEMORY_LIST verify :: page request failed; stopping walk",
                );
                return;
            }
        };
        #[allow(clippy::cast_possible_truncation)]
        {
            listed = listed.saturating_add(page.items.len() as u64);
        }
        for item in page.items {
            if let Some(remaining) = &mut remaining {
                unexpected |= (item.kind != MemoryKindWire::Episodic as u8
                    && item.kind != MemoryKindWire::Semantic as u8)
                    || !remaining.remove(&item.memory_id);
            }
            if texts.len() < 5 {
                texts.push(redactor.text(&item.text));
            }
        }
        if page.next_cursor.is_empty() {
            break;
        }
        cursor = page.next_cursor;
    }

    let conv_key = redactor.text(conv_key);
    println!("MEMORY_LIST verify :: conversation {conv_key}: {listed} memories listed");
    for (i, t) in texts.iter().enumerate() {
        let trimmed: String = t.chars().take(80).collect();
        let ellipsis = if t.chars().count() > 80 { "…" } else { "" };
        println!("MEMORY_LIST verify ::   [{i}] {trimmed}{ellipsis}");
    }
    if stored > 0 {
        let verdict =
            if listed == stored && !unexpected && remaining.is_none_or(|ids| ids.is_empty()) {
                "MATCH"
            } else {
                "MISMATCH"
            };
        println!("MEMORY_LIST verify :: listed {listed} vs ingest-stored {stored} => {verdict}");
    }
    assert!(
        listed > 0,
        "MEMORY_LIST verify :: conversation {conv_key} listed 0 memories after drain"
    );
}
