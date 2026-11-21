//! One RECALL, and the answer shape the server's router chose.

use std::time::Instant;

use brain_db_sdk::wire::types::{AnswerKindWire, MemoryResult, RecallScopeWire};
use brain_db_sdk::RecallBuilder;

use super::{elapsed_ms, BrainEvalHarness, HarnessError};

impl BrainEvalHarness {
    /// Run a RECALL and return the server's answer shape.
    ///
    /// There is no read mode: the server always runs the unified
    /// real-memory path behind a smart router that decides whether to
    /// return one memory (`Single`), a set (`Many`), or nothing at all
    /// (`None`, an honest abstention). `max_results` is a safety cap on
    /// the returned set size — not a ranking knob; the answer's shape
    /// comes from the stored data, never from this count.
    pub async fn recall(&self, cue: &str, max_results: u32) -> Result<RecallOutcome, HarnessError> {
        self.recall_scoped(cue, max_results, RecallScopeWire::Space)
            .await
    }

    /// Run a RECALL at an explicit [`RecallScopeWire`]. `Space` (the default via
    /// [`Self::recall`]) searches this harness's own space; `Namespace` fans
    /// out across every space in the caller's namespace (never crossing
    /// namespaces). The namespace-wide eval scenario uses this to compare the
    /// two read scopes over one persona split across spaces.
    pub async fn recall_scoped(
        &self,
        cue: &str,
        max_results: u32,
        scope: RecallScopeWire,
    ) -> Result<RecallOutcome, HarnessError> {
        let start = Instant::now();
        let request = RecallBuilder::new(cue)
            .max_results(max_results)
            .include_text(true)
            .scope(scope)
            .build();
        let answer = self.client.recall(&request).await?;
        let latency_ms = elapsed_ms(start);
        Ok(RecallOutcome {
            answer_kind: answer.answer_kind,
            memories: answer.memories,
            latency_ms,
        })
    }
}

/// Outcome of one [`BrainEvalHarness::recall`] call — the memories the
/// server's smart router returned, tagged with the shape it chose.
///
/// `answer_kind` is the router's verdict: `Single` (exactly one memory),
/// `Many` (a set), or `None` (it declined — `memories` is empty). The
/// caller never sees a separate retrieval lane; the router has already
/// decided what to surface.
#[derive(Debug, Clone)]
pub struct RecallOutcome {
    /// The shape of the answer the router returned.
    pub answer_kind: AnswerKindWire,
    /// The memories the router surfaced. Empty iff `answer_kind` is
    /// `None`.
    pub memories: Vec<MemoryResult>,
    /// Wall-clock time for the RECALL, in milliseconds.
    pub latency_ms: u64,
}

impl RecallOutcome {
    /// The router declined — no memory answers this cue.
    #[must_use]
    pub fn is_abstention(&self) -> bool {
        matches!(self.answer_kind, AnswerKindWire::None)
    }
}
