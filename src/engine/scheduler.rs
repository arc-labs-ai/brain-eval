//! Admission for the conversation dependency graph.

use std::num::NonZeroUsize;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, SemaphorePermit};

/// Permits for pools the run leaves unset: the machine's available
/// parallelism, at least one.
pub fn machine_parallelism() -> NonZeroUsize {
    std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN)
}

/// Independent stage limits. The ingest harness owns each space's write window.
#[derive(Clone, Copy, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct PoolConfig {
    spaces_writing: Option<NonZeroUsize>,
    settle: Option<NonZeroUsize>,
    brain_reads: Option<NonZeroUsize>,
    llm: Option<NonZeroUsize>,
    provider_rpm: Option<NonZeroUsize>,
    provider_tpm: Option<NonZeroUsize>,
    latency_samples: Option<usize>,
}

impl PoolConfig {
    /// Override the number of sampled serial recalls.
    pub fn with_latency_samples(mut self, samples: Option<usize>) -> Self {
        self.latency_samples = samples.or(self.latency_samples);
        self
    }

    /// Whether any Brain-facing pool needs an advertised default.
    pub fn needs_brain_defaults(self) -> bool {
        self.spaces_writing.is_none() || self.settle.is_none() || self.brain_reads.is_none()
    }

    /// Check configured permits against the executor semaphore range.
    pub fn valid_capacity(self, fallback: usize) -> bool {
        let reads = self.brain_reads.map_or(fallback, NonZeroUsize::get);
        let llm = self.llm.map_or(fallback, NonZeroUsize::get);
        self.settle.map_or(fallback, NonZeroUsize::get) <= Semaphore::MAX_PERMITS
            && reads.saturating_add(llm) <= Semaphore::MAX_PERMITS
    }

    /// Resolve limits using available CPU parallelism and Brain capacity.
    pub fn resolve(self, fallback: NonZeroUsize, brain: Option<NonZeroUsize>) -> PoolLimits {
        let brain_default = brain.map_or(fallback, |limit| limit.min(fallback));
        PoolLimits {
            spaces_writing: self.spaces_writing.unwrap_or(brain_default).get(),
            settle: self.settle.unwrap_or(brain_default).get(),
            brain_reads: self.brain_reads.unwrap_or(brain_default).get(),
            llm: self.llm.unwrap_or(fallback),
            provider_rpm: self.provider_rpm,
            provider_tpm: self.provider_tpm,
            latency_samples: self.latency_samples.unwrap_or(fallback.get()),
        }
    }
}

/// Effective pool sizes for one run.
#[derive(Clone, Copy)]
pub struct PoolLimits {
    spaces_writing: usize,
    settle: usize,
    brain_reads: usize,
    llm: NonZeroUsize,
    provider_rpm: Option<NonZeroUsize>,
    provider_tpm: Option<NonZeroUsize>,
    latency_samples: usize,
}

impl PoolLimits {
    /// The budget shared by synthesis and both judges.
    pub fn provider(self) -> crate::llm::ProviderBudget {
        crate::llm::ProviderBudget::new(self.llm, self.provider_rpm, self.provider_tpm)
    }

    /// The accuracy pass RECALL capacity.
    pub fn brain_reads(self) -> usize {
        self.brain_reads
    }

    /// The maximum number of serial latency observations.
    pub fn latency_samples(self) -> usize {
        self.latency_samples
    }
}

/// A space whose write and settlement dependencies completed.
pub struct SettledSpace<'a>(&'a crate::client::harness::BrainEvalHarness);

impl<'a> SettledSpace<'a> {
    pub fn new(harness: &'a crate::client::harness::BrainEvalHarness) -> Self {
        Self(harness)
    }

    pub fn harness(&self) -> &'a crate::client::harness::BrainEvalHarness {
        self.0
    }
}

/// A conversation holds either a write slot or a slot for its pending terminal tail.
pub struct ConversationSlots<'a> {
    scheduler: &'a Scheduler,
    admission: &'a super::pressure::WriteAdmission,
    stage: std::sync::Mutex<ConversationStage<'a>>,
}

enum ConversationStage<'a> {
    Writing {
        _permit: super::pressure::WritePermit<'a>,
    },
    Waiting,
    Settling(OwnedSemaphorePermit),
}

impl<'a> ConversationSlots<'a> {
    pub fn new(
        scheduler: &'a Scheduler,
        admission: &'a super::pressure::WriteAdmission,
        permit: super::pressure::WritePermit<'a>,
    ) -> Self {
        Self {
            scheduler,
            admission,
            stage: std::sync::Mutex::new(ConversationStage::Writing { _permit: permit }),
        }
    }

    pub async fn writes_sent(&self, pending: bool) {
        *self.stage.lock().expect("conversation stage") = ConversationStage::Waiting;
        if pending {
            let permit = self.scheduler.settle().await;
            *self.stage.lock().expect("conversation stage") = ConversationStage::Settling(permit);
        }
    }

    pub async fn into_settlement(self) -> OwnedSemaphorePermit {
        match self.stage.into_inner().expect("conversation stage") {
            ConversationStage::Settling(permit) => permit,
            stage => {
                drop(stage);
                self.scheduler.settle().await
            }
        }
    }

    pub fn overload(&self, delay: Option<std::time::Duration>) {
        self.admission.overload(delay);
    }
}

pub struct Scheduler {
    limits: PoolLimits,
    settlement: Arc<Semaphore>,
    reads: Semaphore,
    chains: Semaphore,
    serial: bool,
}

impl Scheduler {
    pub fn new(limits: PoolLimits, serial: bool) -> Self {
        Self {
            settlement: Arc::new(Semaphore::new(limits.settle)),
            reads: Semaphore::new(limits.brain_reads),
            chains: Semaphore::new(limits.brain_reads.saturating_add(limits.llm.get())),
            limits,
            serial,
        }
    }

    pub fn writes(&self) -> usize {
        if self.serial {
            1
        } else {
            self.limits.spaces_writing
        }
    }

    pub fn can_admit_ingest(&self, active: usize, ready: usize, evaluating: usize) -> bool {
        if self.serial {
            active == 0 && ready == 0 && evaluating == 0
        } else {
            active.saturating_add(ready) < self.writes().saturating_add(self.limits.settle)
        }
    }

    pub fn conversations(&self) -> usize {
        if self.serial {
            1
        } else {
            self.limits.settle.saturating_add(self.question_window())
        }
    }

    pub fn question_window(&self) -> usize {
        if self.serial {
            1
        } else {
            self.limits
                .brain_reads
                .saturating_add(self.limits.llm.get())
        }
    }

    pub fn read_concurrency(&self) -> usize {
        if self.serial {
            1
        } else {
            self.limits.brain_reads()
        }
    }

    pub async fn settle(&self) -> OwnedSemaphorePermit {
        self.settlement
            .clone()
            .acquire_owned()
            .await
            .expect("owned pool stays open")
    }

    pub async fn read(&self) -> SemaphorePermit<'_> {
        self.reads.acquire().await.expect("owned pool stays open")
    }

    pub async fn question(&self) -> SemaphorePermit<'_> {
        self.chains.acquire().await.expect("owned pool stays open")
    }
}

#[cfg(test)]
mod tests {
    use super::super::pressure::WriteAdmission;
    use super::*;

    fn size(value: usize) -> NonZeroUsize {
        NonZeroUsize::new(value).unwrap()
    }

    fn pools(spaces_writing: usize, settle: usize, brain_reads: usize, llm: usize) -> PoolLimits {
        PoolConfig {
            spaces_writing: Some(size(spaces_writing)),
            settle: Some(size(settle)),
            brain_reads: Some(size(brain_reads)),
            llm: Some(size(llm)),
            ..PoolConfig::default()
        }
        .resolve(size(16), None)
    }

    #[test]
    fn brain_pools_default_to_the_smaller_of_machine_and_advertised_brain_capacity() {
        let limits = PoolConfig::default().resolve(size(8), Some(size(3)));
        let scheduler = Scheduler::new(limits, false);
        assert_eq!(scheduler.writes(), 3);
        assert_eq!(scheduler.read_concurrency(), 3);
        assert_eq!(scheduler.question_window(), 3 + 8);
        assert_eq!(limits.latency_samples(), 8);

        let roomy = PoolConfig::default().resolve(size(4), Some(size(64)));
        assert_eq!(roomy.brain_reads(), 4);
        assert!(PoolConfig::default().needs_brain_defaults());
    }

    #[test]
    fn configured_pool_sizes_override_machine_and_brain_defaults() {
        let config = PoolConfig {
            spaces_writing: Some(size(2)),
            settle: Some(size(5)),
            brain_reads: Some(size(64)),
            llm: Some(size(7)),
            latency_samples: Some(0),
            ..PoolConfig::default()
        };
        assert!(!config.needs_brain_defaults());
        let limits = config.resolve(size(4), Some(size(1)));
        let scheduler = Scheduler::new(limits, false);
        assert_eq!(scheduler.writes(), 2);
        assert_eq!(scheduler.read_concurrency(), 64);
        assert_eq!(scheduler.question_window(), 64 + 7);
        assert_eq!(scheduler.conversations(), 5 + 64 + 7);
        assert_eq!(limits.latency_samples(), 0);
        let samples = config.with_latency_samples(Some(9)).resolve(size(4), None);
        assert_eq!(samples.latency_samples(), 9);
    }

    #[test]
    fn pool_sizes_beyond_the_executor_permit_range_are_refused() {
        let reads = PoolConfig {
            brain_reads: NonZeroUsize::new(Semaphore::MAX_PERMITS),
            llm: Some(size(1)),
            ..PoolConfig::default()
        };
        assert!(!reads.valid_capacity(1));
        let settle = PoolConfig {
            settle: NonZeroUsize::new(Semaphore::MAX_PERMITS + 1),
            ..PoolConfig::default()
        };
        assert!(!settle.valid_capacity(1));
        assert!(PoolConfig::default().valid_capacity(64));
    }

    #[tokio::test]
    async fn the_read_window_bounds_concurrent_recalls() {
        let scheduler = Scheduler::new(pools(1, 1, 2, 1), false);
        let first = scheduler.read().await;
        let _second = scheduler.read().await;
        let mut third = std::pin::pin!(scheduler.read());
        assert!(futures::poll!(third.as_mut()).is_pending());
        drop(first);
        assert!(futures::poll!(third.as_mut()).is_ready());
    }

    #[tokio::test]
    async fn the_question_window_admits_reads_plus_llm_chains() {
        let scheduler = Scheduler::new(pools(1, 1, 2, 3), false);
        let mut chains = Vec::new();
        for _ in 0..scheduler.question_window() {
            chains.push(scheduler.question().await);
        }
        assert_eq!(chains.len(), 5);
        let mut next = std::pin::pin!(scheduler.question());
        assert!(futures::poll!(next.as_mut()).is_pending());
        chains.pop();
        assert!(futures::poll!(next.as_mut()).is_ready());
    }

    #[tokio::test]
    async fn the_settle_window_bounds_spaces_waiting_for_terminals() {
        let scheduler = Scheduler::new(pools(1, 2, 1, 1), false);
        let first = scheduler.settle().await;
        let _second = scheduler.settle().await;
        let mut third = std::pin::pin!(scheduler.settle());
        assert!(futures::poll!(third.as_mut()).is_pending());
        drop(first);
        assert!(futures::poll!(third.as_mut()).is_ready());
    }

    #[tokio::test]
    async fn spaces_write_in_parallel_up_to_the_spaces_writing_window() {
        let scheduler = Scheduler::new(pools(2, 1, 1, 1), false);
        let admission = WriteAdmission::new(scheduler.writes());
        let first = admission.enter().await;
        let second = futures::poll!(std::pin::pin!(admission.enter()));
        let std::task::Poll::Ready(_second) = second else {
            panic!("a second space must start writing without waiting");
        };
        let mut third = std::pin::pin!(admission.enter());
        assert!(futures::poll!(third.as_mut()).is_pending());
        drop(first);
        assert!(futures::poll!(third.as_mut()).is_ready());
    }

    #[tokio::test]
    async fn a_settled_space_reads_while_another_space_holds_every_write_slot() {
        let scheduler = Scheduler::new(pools(1, 1, 1, 1), false);
        let admission = WriteAdmission::new(scheduler.writes());
        let writing = ConversationSlots::new(&scheduler, &admission, admission.enter().await);
        let mut waiting_writer = std::pin::pin!(admission.enter());
        assert!(futures::poll!(waiting_writer.as_mut()).is_pending());

        let question = scheduler.question().await;
        let read = scheduler.read().await;
        drop((read, question));
        assert!(futures::poll!(waiting_writer.as_mut()).is_pending());
        writing.writes_sent(false).await;
        assert!(futures::poll!(waiting_writer.as_mut()).is_ready());
    }

    #[tokio::test]
    async fn a_space_without_pending_terminals_takes_a_settle_slot_only_at_settlement() {
        let scheduler = Scheduler::new(pools(1, 1, 1, 1), false);
        let admission = WriteAdmission::new(scheduler.writes());
        let conversation = ConversationSlots::new(&scheduler, &admission, admission.enter().await);
        conversation.writes_sent(false).await;
        let held = scheduler.settle().await;
        let mut settlement = std::pin::pin!(conversation.into_settlement());
        assert!(futures::poll!(settlement.as_mut()).is_pending());
        drop(held);
        assert!(futures::poll!(settlement.as_mut()).is_ready());
    }

    #[test]
    fn ingest_admission_counts_writing_and_settling_spaces_against_both_windows() {
        let scheduler = Scheduler::new(pools(2, 3, 1, 1), false);
        assert!(scheduler.can_admit_ingest(0, 0, 0));
        assert!(scheduler.can_admit_ingest(2, 2, 9));
        assert!(!scheduler.can_admit_ingest(2, 3, 0));
        assert!(!scheduler.can_admit_ingest(5, 0, 0));
    }

    #[tokio::test]
    async fn a_serial_run_admits_one_conversation_one_read_and_one_question_at_a_time() {
        let scheduler = Scheduler::new(pools(4, 4, 8, 8), true);
        assert_eq!(scheduler.writes(), 1);
        assert_eq!(scheduler.conversations(), 1);
        assert_eq!(scheduler.question_window(), 1);
        assert_eq!(scheduler.read_concurrency(), 1);
        assert!(scheduler.can_admit_ingest(0, 0, 0));
        assert!(!scheduler.can_admit_ingest(1, 0, 0));
        assert!(!scheduler.can_admit_ingest(0, 1, 0));
        assert!(!scheduler.can_admit_ingest(0, 0, 1));
    }

    #[tokio::test]
    async fn a_space_waiting_for_terminals_releases_its_write_slot() {
        let config = PoolConfig::default().resolve(NonZeroUsize::MIN, None);
        let scheduler = Scheduler::new(config, false);
        let admission = super::super::pressure::WriteAdmission::new(scheduler.writes());
        let conversation = ConversationSlots::new(&scheduler, &admission, admission.enter().await);
        let mut next = std::pin::pin!(admission.enter());
        assert!(futures::poll!(next.as_mut()).is_pending());
        conversation.writes_sent(true).await;
        assert!(futures::poll!(next.as_mut()).is_ready());
        let mut settle = std::pin::pin!(scheduler.settle());
        assert!(futures::poll!(settle.as_mut()).is_pending());
        let permit = conversation.into_settlement().await;
        assert!(futures::poll!(settle.as_mut()).is_pending());
        drop(permit);
        assert!(futures::poll!(settle.as_mut()).is_ready());
    }
}
