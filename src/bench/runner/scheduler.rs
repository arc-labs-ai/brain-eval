//! Admission for the conversation dependency graph.

use std::num::NonZeroUsize;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, SemaphorePermit};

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
    use super::*;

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
