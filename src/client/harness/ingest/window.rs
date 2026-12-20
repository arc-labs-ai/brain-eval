//! The admission window and the lifecycle subscription feed of one space ingest.

use std::collections::{BTreeSet, HashMap};
use std::num::NonZeroUsize;

use brain_db_sdk::wire::types::{LifecycleState, SubscribeRequest, SubscriptionCursor};
use brain_db_sdk::CallOptions;
use tokio::time::Instant as Deadline;

use super::super::stages::{
    next_stage_event, record_stage_event, JournalEvent, MemoryWriteLifecycle,
};
use super::{WriteObservation, WriteObserver};

type StageSubscription = brain_db_sdk::Subscription<brain_db_sdk::transport::BrainStream>;

#[derive(Clone, Copy)]
pub struct PendingWrite {
    pub session: usize,
    pub turn: usize,
    pub evidence: usize,
    pub deadline: Option<Deadline>,
}

pub struct WriteWindow {
    capacity: NonZeroUsize,
    // Expiry releases admission while retaining the LSN for a late terminal.
    pending: HashMap<u64, PendingWrite>,
    active: BTreeSet<(Deadline, u64)>,
    historical: HashMap<u64, brain_db_sdk::wire::types::LifecycleEvent>,
    replay_capacity: usize,
}

impl WriteWindow {
    pub fn new(capacity: NonZeroUsize, replay_capacity: usize) -> Self {
        Self {
            capacity,
            pending: HashMap::new(),
            active: BTreeSet::new(),
            historical: HashMap::new(),
            replay_capacity,
        }
    }

    /// Take the replayed lifecycle event of `lsn`, if the subscription
    /// delivered it before the write was admitted.
    pub fn take_historical(
        &mut self,
        lsn: u64,
    ) -> Option<brain_db_sdk::wire::types::LifecycleEvent> {
        self.historical.remove(&lsn)
    }

    pub fn has_room(&self) -> bool {
        self.active.len() < self.capacity.get()
    }

    pub fn outstanding(&self) -> usize {
        self.pending.len()
    }

    pub fn admit(&mut self, lsn: u64, write: PendingWrite) {
        debug_assert!(self.has_room());
        self.active
            .insert((write.deadline.expect("new write deadline"), lsn));
        self.pending.insert(lsn, write);
    }

    pub fn next_deadline(&self) -> Option<Deadline> {
        self.active.first().map(|&(deadline, _)| deadline)
    }

    pub fn expire(&mut self, now: Deadline) -> Option<PendingWrite> {
        let &(deadline, lsn) = self
            .active
            .first()
            .filter(|&&(deadline, _)| deadline <= now)?;
        self.active.remove(&(deadline, lsn));
        let write = self.pending.get_mut(&lsn).expect("active write is pending");
        write.deadline = None;
        Some(*write)
    }

    pub async fn record(
        &mut self,
        event: brain_db_sdk::wire::types::LifecycleEvent,
        evidence: &mut [MemoryWriteLifecycle],
        observer: &impl WriteObserver,
    ) -> std::io::Result<()> {
        let Some(&write) = self.pending.get(&event.write_lsn) else {
            if self.historical.len() < self.replay_capacity
                && matches!(
                    event.state,
                    LifecycleState::Settled | LifecycleState::Failed { .. }
                )
            {
                self.historical.insert(event.write_lsn, event);
            }
            return Ok(());
        };
        let lsn = event.write_lsn;
        let lifecycle = &mut evidence[write.evidence];
        if record_stage_event(lifecycle, event) {
            self.pending.remove(&lsn);
            if let Some(deadline) = write.deadline {
                self.active.remove(&(deadline, lsn));
            }
            observer
                .observe(WriteObservation::Terminal(
                    write.session,
                    write.turn,
                    lifecycle,
                ))
                .await?;
        }
        Ok(())
    }
}

pub struct StageFeed {
    request: Option<SubscribeRequest>,
    subscription: Option<StageSubscription>,
}

impl StageFeed {
    pub fn new(request: Option<SubscribeRequest>, subscription: Option<StageSubscription>) -> Self {
        Self {
            request,
            subscription,
        }
    }

    /// Whether lifecycle events are still arriving.
    pub fn is_subscribed(&self) -> bool {
        self.subscription.is_some()
    }

    /// The subscription ended; no further events arrive.
    pub fn close(&mut self) {
        self.subscription = None;
    }

    /// The open subscription, for the caller to unsubscribe.
    pub fn into_subscription(self) -> Option<StageSubscription> {
        self.subscription
    }

    pub async fn next(&mut self) -> JournalEvent {
        match &mut self.subscription {
            Some(stream) => next_stage_event(stream).await,
            None => std::future::pending().await,
        }
    }

    pub async fn resume(
        &mut self,
        client: &brain_db_sdk::BrainClient,
        cursor: SubscriptionCursor,
        deadline: Deadline,
    ) {
        let Some(mut stream) = self.subscription.take() else {
            return;
        };
        tracing::warn!(
            position = cursor.position,
            "resuming lagged write lifecycle subscription"
        );
        let request = self
            .request
            .as_mut()
            .expect("open subscription has a request");
        request.from_cursor = Some(cursor);
        let options = CallOptions::default();
        let resumed = tokio::time::timeout_at(deadline, async {
            if let Err(error) = stream.unsubscribe(&options).await {
                tracing::warn!(%error, "lagged subscription unsubscribe failed");
            }
            client.subscribe(request, &options).await
        })
        .await;
        match resumed {
            Ok(Ok(answer)) => self.subscription = Some(answer.value),
            Ok(Err(error)) => tracing::warn!(%error, "write lifecycle resume failed"),
            Err(error) => tracing::warn!(%error, "write lifecycle resume deadline reached"),
        }
    }
}
