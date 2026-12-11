//! Settlement proved from the server's own stage-completion events, for the
//! exact writes a run made.
//!
//! The ledger reconciles ENCODE's `pending_stages` with SUBSCRIBE's
//! `StageCompleted` events by memory ID. The evidence answers only whether
//! the stages these writes declared finished. Work no write declared is
//! outside the ledger's scope.

use brain_db_sdk::wire::types::StageKind;

use crate::client::harness::MemoryWriteLifecycle;

/// What a run's writes declared outstanding at ENCODE, and how much of that
/// the subscription stream reported complete.
///
/// Accumulated over every write a run made, so the barrier can decide from
/// the run's own writes rather than from a server-wide gauge. The three
/// states that matter are not a boolean:
///
/// - [`Self::proves_completion`] — every declared stage reported.
/// - [`Self::has_unreported`] — at least one did not, or the stream ended
///   early. No server-wide reading can settle this: an empty queue with an
///   unreported declared stage means the work was dropped, not done.
/// - neither — nothing was declared and nothing was missed, so there is no
///   event evidence either way and the barrier reads the metrics alone.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeclaredStageLedger {
    /// Writes accounted for here, including those that declared no stage.
    pub writes: u64,
    /// Background stages those writes declared outstanding, summed.
    pub declared: u64,
    /// Declared stages for which no completion event ever arrived.
    pub unreported: u64,
    unreported_auto_edge: u64,
    unreported_temporal_edge: u64,
    unreported_extractor: u64,
    unreported_other: u64,
    /// Whether the completion stream was dropped, or ended with stages still
    /// outstanding. Set means the absences counted above may be events that
    /// were missed rather than work that never finished — which is the same
    /// refusal either way, because neither is a completion.
    pub observation_incomplete: bool,
}

impl DeclaredStageLedger {
    /// Summarize declarations and observed completions for the supplied writes.
    pub fn from_lifecycles(
        lifecycles: &[MemoryWriteLifecycle],
        observation_incomplete: bool,
    ) -> Self {
        let mut ledger = Self {
            observation_incomplete,
            ..Self::default()
        };
        for lifecycle in lifecycles {
            ledger.record_lifecycle(lifecycle);
        }
        ledger
    }

    /// Account for one write and its still-unreported stage kinds.
    fn record_lifecycle(&mut self, lifecycle: &MemoryWriteLifecycle) {
        self.record_declarations(lifecycle.pending_stages.len());
        for stage in lifecycle.unobserved_pending_stages() {
            self.unreported = self.unreported.saturating_add(1);
            #[allow(unreachable_patterns)]
            let count = match stage {
                StageKind::AutoEdge => &mut self.unreported_auto_edge,
                StageKind::TemporalEdge => &mut self.unreported_temporal_edge,
                StageKind::Extractor => &mut self.unreported_extractor,
                _ => &mut self.unreported_other,
            };
            *count = count.saturating_add(1);
        }
    }

    fn record_declarations(&mut self, declared: usize) {
        self.writes = self.writes.saturating_add(1);
        self.declared = self.declared.saturating_add(declared as u64);
    }

    /// Account for fixture counts without attributing them to a known kind.
    #[cfg(test)]
    pub fn record_write(&mut self, declared: usize, unreported: usize) {
        self.record_declarations(declared);
        self.unreported = self.unreported.saturating_add(unreported as u64);
        self.unreported_other = self.unreported_other.saturating_add(unreported as u64);
    }

    /// Counts for auto edge, temporal edge, extractor, and other, in that order.
    pub fn unreported_by_kind(&self) -> (u64, u64, u64, u64) {
        (
            self.unreported_auto_edge,
            self.unreported_temporal_edge,
            self.unreported_extractor,
            self.unreported_other,
        )
    }

    /// Record that the completion stream was unavailable or ended before the
    /// declared stages could be reconciled.
    pub fn mark_observation_incomplete(&mut self) {
        self.observation_incomplete = true;
    }

    /// Fold another ledger's writes into this one.
    pub fn merge(&mut self, other: Self) {
        self.writes = self.writes.saturating_add(other.writes);
        self.declared = self.declared.saturating_add(other.declared);
        self.unreported = self.unreported.saturating_add(other.unreported);
        self.unreported_auto_edge = self
            .unreported_auto_edge
            .saturating_add(other.unreported_auto_edge);
        self.unreported_temporal_edge = self
            .unreported_temporal_edge
            .saturating_add(other.unreported_temporal_edge);
        self.unreported_extractor = self
            .unreported_extractor
            .saturating_add(other.unreported_extractor);
        self.unreported_other = self.unreported_other.saturating_add(other.unreported_other);
        self.observation_incomplete |= other.observation_incomplete;
    }

    /// Declared stages that did report a completion.
    #[must_use]
    pub const fn completed(&self) -> u64 {
        self.declared.saturating_sub(self.unreported)
    }

    /// Whether every background stage every write declared reported a
    /// completion, for the exact memories those writes created.
    ///
    /// Requires at least one declared stage: a run that declared nothing has
    /// not proved its derivation finished, it has produced no evidence, and
    /// a vacuous ledger must not be allowed to settle a barrier.
    #[must_use]
    pub const fn proves_completion(&self) -> bool {
        self.declared > 0 && self.unreported == 0 && !self.observation_incomplete
    }

    /// Whether a stage a write declared never reported a completion, or the
    /// stream ended before the declared stages could be reconciled.
    #[must_use]
    pub const fn has_unreported(&self) -> bool {
        self.unreported > 0 || self.observation_incomplete
    }
}

/// Combine two runs' or two sessions' event evidence.
///
/// `None` on either side means a write was made with no subscription open at
/// all. The combined evidence is then no evidence: the barrier falls back to
/// the metrics path rather than read an absence of events as either a
/// completion or an outstanding stage.
#[must_use]
pub fn merge_declared_stages(
    left: Option<DeclaredStageLedger>,
    right: Option<DeclaredStageLedger>,
) -> Option<DeclaredStageLedger> {
    match (left, right) {
        (Some(mut acc), Some(next)) => {
            acc.merge(next);
            Some(acc)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{merge_declared_stages, DeclaredStageLedger};

    #[test]
    fn a_ledger_whose_every_declared_stage_reported_proves_completion() {
        let mut ledger = DeclaredStageLedger::default();
        ledger.record_write(3, 0);
        ledger.record_write(2, 0);
        assert_eq!(ledger.writes, 2);
        assert_eq!(ledger.declared, 5);
        assert_eq!(ledger.completed(), 5);
        assert!(ledger.proves_completion());
        assert!(!ledger.has_unreported());
    }

    /// The headline refusal: one stage that never reported is enough, and no
    /// number of completed stages beside it changes that.
    #[test]
    fn one_unreported_stage_refuses_completion() {
        let mut ledger = DeclaredStageLedger::default();
        ledger.record_write(3, 0);
        ledger.record_write(3, 1);
        assert_eq!(ledger.completed(), 5);
        assert!(!ledger.proves_completion());
        assert!(ledger.has_unreported());
    }

    /// A stream that dropped cannot prove a completion it may simply have
    /// missed, even with every declared stage apparently accounted for.
    #[test]
    fn a_dropped_stream_refuses_completion_even_with_nothing_outstanding() {
        let mut ledger = DeclaredStageLedger::default();
        ledger.record_write(4, 0);
        ledger.mark_observation_incomplete();
        assert_eq!(ledger.unreported, 0);
        assert!(!ledger.proves_completion());
        assert!(ledger.has_unreported());
    }

    /// A run that declared nothing is neither a proof nor a refusal. Treating
    /// it as a proof would settle the barrier on no evidence at all.
    #[test]
    fn a_ledger_with_nothing_declared_is_no_evidence_either_way() {
        let mut ledger = DeclaredStageLedger::default();
        ledger.record_write(0, 0);
        assert!(!ledger.proves_completion());
        assert!(!ledger.has_unreported());
    }

    #[test]
    fn merging_a_refusal_into_a_proof_refuses() {
        let mut proof = DeclaredStageLedger::default();
        proof.record_write(2, 0);
        let mut refusal = DeclaredStageLedger::default();
        refusal.record_write(2, 1);
        let merged = merge_declared_stages(Some(proof), Some(refusal)).expect("both observed");
        assert_eq!(merged.writes, 2);
        assert_eq!(merged.declared, 4);
        assert_eq!(merged.unreported, 1);
        assert!(!merged.proves_completion());
        assert!(merged.has_unreported());
    }

    /// An unobserved session erases the run's claim rather than weakening
    /// it: a barrier that read this as a refusal would charge the run for a
    /// stage nobody was ever listening for.
    #[test]
    fn an_unobserved_session_leaves_the_run_with_no_event_evidence() {
        let mut proof = DeclaredStageLedger::default();
        proof.record_write(2, 0);
        assert_eq!(merge_declared_stages(Some(proof), None), None);
        assert_eq!(merge_declared_stages(None, Some(proof)), None);
    }
}
