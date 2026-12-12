//! One RECALL, and the answer shape the server's router chose.

use std::time::Instant;

use brain_db_sdk::wire::types::{permissions, AnswerShapeWire, MemoryResult, RecallScopeWire};
use brain_db_sdk::CallOptions;
use brain_db_sdk::RecallBuilder;

use serde::{Deserialize, Serialize};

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
        let mut request = RecallBuilder::new(cue)
            .max_results(max_results)
            .include_text(true)
            .scope(scope)
            .build();
        request.act_as = self.act_as(permissions::RECALL);
        let answer = self
            .client
            .recall(&request, &CallOptions::default())
            .await?
            .value;
        let latency_ms = elapsed_ms(start);
        Ok(RecallOutcome {
            shape: answer.shape,
            memories: answer.memories,
            latency_ms,
        })
    }
}

/// Eval's classification of a recall result.
/// [`RecallOutcome::answer_kind`] maps recall shapes to these kinds.
/// `Singular` and `Scalar` map to `Single`, `Set` and `Contested` to
/// `Many`, and `Empty` to `None`. For `Passages` and `Unknown`, zero,
/// one, or more returned memories map to `None`, `Single`, or `Many`
/// respectively. `Error` represents a failed ingest or retrieval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnswerKind {
    /// The router committed to one memory.
    Single,
    /// The router returned a set of memories.
    Many,
    /// The router honestly declined — no supporting memory found.
    None,
    /// Eval-only: ingest or retrieval failed before the router ran.
    Error,
}

impl std::fmt::Display for AnswerKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Single => "single",
            Self::Many => "many",
            Self::None => "none",
            Self::Error => "error",
        })
    }
}

/// Outcome of one [`BrainEvalHarness::recall`] call.
#[derive(Debug, Clone)]
pub struct RecallOutcome {
    /// The shape of the answer the router returned.
    pub shape: AnswerShapeWire,
    /// The memories the router surfaced.
    pub memories: Vec<MemoryResult>,
    /// Wall-clock time for the RECALL, in milliseconds.
    pub latency_ms: u64,
}

impl RecallOutcome {
    /// Classify the recall for eval.
    #[must_use]
    pub fn answer_kind(&self) -> AnswerKind {
        answer_kind(self.shape, self.memories.len())
    }

    /// Whether the recall is classified as [`AnswerKind::None`].
    #[must_use]
    pub fn is_abstention(&self) -> bool {
        self.answer_kind() == AnswerKind::None
    }
}

/// Classify a recall shape for eval, using the memory count for passages and unknown shapes.
#[must_use]
pub fn answer_kind(shape: AnswerShapeWire, memory_count: usize) -> AnswerKind {
    match shape {
        AnswerShapeWire::Singular | AnswerShapeWire::Scalar => AnswerKind::Single,
        AnswerShapeWire::Set | AnswerShapeWire::Contested => AnswerKind::Many,
        AnswerShapeWire::Empty => AnswerKind::None,
        AnswerShapeWire::Passages | AnswerShapeWire::Unknown => match memory_count {
            0 => AnswerKind::None,
            1 => AnswerKind::Single,
            _ => AnswerKind::Many,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answer_kind_serialization_and_display_contract() {
        for (kind, spelling) in [
            (AnswerKind::Single, "single"),
            (AnswerKind::Many, "many"),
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
    fn recall_classification_preserves_eval_kinds() {
        use AnswerKind::{Many, None, Single};
        use AnswerShapeWire::{Contested, Empty, Passages, Scalar, Set, Singular, Unknown};

        for (shape, count, expected) in [
            (Passages, 0, None),
            (Passages, 1, Single),
            (Passages, 3, Many),
            (Unknown, 0, None),
            (Unknown, 1, Single),
            (Unknown, 3, Many),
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

        let outcome = RecallOutcome {
            shape: Unknown,
            memories: Vec::new(),
            latency_ms: 0,
        };
        assert!(outcome.is_abstention());
    }
}
