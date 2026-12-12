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
/// exact. Tombstoned rows are enumerated but excluded: a row that came back
/// as a tombstone is not a survivor.
pub async fn durable_active_memory_ids(
    client: &BrainClient,
    marker: &str,
) -> Result<std::collections::HashSet<u128>, String> {
    use brain_db_sdk::wire::types::{
        MemoryListDirWire, MemoryListRequest, MemoryListSortWire, MemoryListTimeAxisWire,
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
            include_tombstoned: true,
            time_axis: MemoryListTimeAxisWire::Created,
            from_unix_nanos: 0,
            to_unix_nanos: 0,
            salience_min: 0.0,
            salience_max: 1.0,
            text_contains: String::new(),
            act_as: None,
        };
        let frames = client
            .memory_list_frames(&req, &CallOptions::default())
            .await
            .map_err(|e| e.to_string())?
            .value;
        let (mut last_cursor, mut done) = (Vec::new(), true);
        for frame in &frames {
            for item in &frame.items {
                // state 0 = active.
                if item.state == 0 && item.text.contains(marker) {
                    // `WireMemoryId` is a `u128` in 0.4; it was `[u8; 16]` in 0.2. That change
                    // is what produced "invalid length 9, expected a byte array of
                    // length 16" against a HEAD server — CBOR encodes a small u128 in
                    // nine bytes and the old client demanded a 16-byte string.
                    present.insert(item.memory_id);
                }
            }
            last_cursor = frame.next_cursor.clone();
            done = frame.is_final;
        }
        if done || last_cursor.is_empty() {
            break;
        }
        cursor = last_cursor;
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
