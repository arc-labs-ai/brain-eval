//! Shared mechanisms the system scenarios drive the server through:
//! marker naming, the post-commit read poll, and the durable-row read that
//! answers "did this write survive?" without asking RECALL.

use std::time::Duration;

use brain_db_sdk::wire::types::{MemoryResult, RecallRequest};
use brain_db_sdk::BrainClient;

use crate::client::harness::HarnessError;

/// Did any returned hit's text contain `needle`?
pub(super) fn any_text_contains(hits: &[MemoryResult], needle: &str) -> bool {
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
pub(super) async fn poll_recall_until(
    client: &BrainClient,
    request: &RecallRequest,
    matches: impl Fn(&[MemoryResult]) -> bool,
) -> Result<Vec<MemoryResult>, HarnessError> {
    let mut hits = client.recall(request).await?.memories;
    for _ in 0..9 {
        if matches(&hits) {
            return Ok(hits);
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        hits = client.recall(request).await?.memories;
    }
    Ok(hits)
}

/// Lowercase hex of a 16-byte id — a unique, collision-free marker suffix.
/// MEMORY_LIST page size. The server validates this to `1..=100`.
pub(crate) const MEMORY_LIST_PAGE: u32 = 100;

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
pub(crate) async fn durable_active_memory_ids(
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
            .memory_list_frames(&req)
            .await
            .map_err(|e| e.to_string())?;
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

pub(super) fn hex16(id: [u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for b in id {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex16_is_32_chars() {
        assert_eq!(hex16([0xab; 16]).len(), 32);
        assert_eq!(hex16([0x00; 16]), "0".repeat(32));
    }
}
