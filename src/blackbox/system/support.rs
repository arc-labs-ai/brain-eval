//! Shared mechanisms the system scenarios drive the server through: the
//! post-commit read poll, the durable-row read that answers "did this write
//! survive?" without asking RECALL, and the body excerpt an admin-plane
//! failure detail carries.

use std::time::Duration;

use brain_db_sdk::wire::types::{MemoryResult, RecallRequest};
use brain_db_sdk::BrainClient;
use brain_db_sdk::CallOptions;

use crate::client::harness::HarnessError;

/// Did any returned hit's text contain `needle`?
pub fn any_text_contains(hits: &[MemoryResult], needle: &str) -> bool {
    hits.iter().any(|m| m.text.contains(needle))
}

/// Poll a RECALL until `matches` holds over the returned memories, or a
/// bounded budget (10 attempts × 200 ms ≈ 2 s) is exhausted; returns the
/// last attempt's memories either way.
///
/// A committed write is durable at TXN_COMMIT, but the commit does not itself
/// block for the post-commit async derivation that makes it recallable, so the
/// first plain read after commit can race the indexer. `wait_derived` on the
/// buffered encode covers only the pre-commit visibility; this covers the
/// post-commit read.
pub async fn poll_recall_until(
    client: &BrainClient,
    request: &RecallRequest,
    matches: impl Fn(&[MemoryResult]) -> bool,
) -> Result<Vec<MemoryResult>, HarnessError> {
    let mut hits = client
        .recall(request, &CallOptions::default())
        .await?
        .value
        .memories;
    for _ in 0..9 {
        if matches(&hits) {
            return Ok(hits);
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        hits = client
            .recall(request, &CallOptions::default())
            .await?
            .value
            .memories;
    }
    Ok(hits)
}

/// MEMORY_LIST page size. The server validates this to `1..=100`.
const MEMORY_LIST_PAGE: u32 = 100;

/// Ids of the ACTIVE memories whose text contains `marker`, read straight
/// off the durable rows via MEMORY_LIST.
///
/// Durability scenarios must not ask RECALL whether a write survived. An
/// ENCODE ack means the record is on disk; being *retrievable* additionally
/// needs the async derivation (extraction, statement embedding, the lexical
/// index) that a restart or a SIGKILL is precisely what interrupts. Counting
/// hits from RECALL therefore reports a durable row as lost and fails a
/// healthy server — it did, twice: once in the chaos scenario ("17/18 ACKed
/// writes survived") and once in restart recovery ("recovered 24/25
/// memories"). MEMORY_LIST walks the tenant timeline with no query, no
/// ranking and no derivation, which is the WAL-before-ack claim these
/// scenarios actually make.
///
/// Both scenarios mint a fresh space per run, so enumerating the space is
/// exact. The list selects current rows only: a superseded or forgotten row
/// is not a survivor.
pub async fn durable_active_memory_ids(
    client: &BrainClient,
    marker: &str,
) -> Result<std::collections::HashSet<u128>, String> {
    use brain_db_sdk::wire::types::{
        MemoryLifecycleWire, MemoryListDirWire, MemoryListRequest, MemoryListSortWire,
        MemoryListStateWire,
    };
    let mut present = std::collections::HashSet::new();
    let mut cursor: Vec<u8> = Vec::new();
    loop {
        let req = MemoryListRequest {
            sort: MemoryListSortWire::Created,
            dir: MemoryListDirWire::Asc,
            limit: MEMORY_LIST_PAGE,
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
        let page = client
            .memory_list(&req, &CallOptions::default())
            .await
            .map_err(|e| e.to_string())?
            .value;
        for item in page.items {
            if item.lifecycle == MemoryLifecycleWire::Current && item.text.contains(marker) {
                present.insert(item.memory_id);
            }
        }
        if page.next_cursor.is_empty() {
            break;
        }
        cursor = page.next_cursor;
    }
    Ok(present)
}

/// First 200 chars of a body, for error messages.
pub fn snippet(s: &str) -> String {
    s.chars().take(200).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snippet_caps_at_200_chars_without_splitting_one() {
        assert_eq!(snippet("short body"), "short body");
        assert_eq!(snippet(&"x".repeat(500)).len(), 200);
        // Counted in chars, not bytes: a 300-char multi-byte body yields 200
        // whole chars, never a cut in the middle of one.
        let wide = "é".repeat(300);
        let cut = snippet(&wide);
        assert_eq!(cut.chars().count(), 200);
        assert_eq!(cut, "é".repeat(200));
    }
}
