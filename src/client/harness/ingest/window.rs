//! The admission window and the lifecycle subscription feed of one space ingest.

use std::collections::{BTreeMap, HashMap};

use brain_db_sdk::wire::types::{LifecycleState, SubscribeRequest, SubscriptionCursor};
use brain_db_sdk::CallOptions;
use tokio::time::Instant as Deadline;

use super::super::stages::{
    next_stage_event, record_stage_event, JournalEvent, MemoryWriteLifecycle,
};
use super::capacity::SpaceWindow;
use super::{WriteObservation, WriteObserver};

type StageSubscription = brain_db_sdk::Subscription<brain_db_sdk::transport::BrainStream>;

#[derive(Clone, Copy)]
pub struct PendingWrite {
    pub session: usize,
    pub turn: usize,
    pub evidence: usize,
}

/// Unsettled writes of one space by LSN. Each holds a slot until Brain
/// settles it; the space's window decides how many slots there are now.
pub struct WriteWindow {
    capacity: SpaceWindow,
    pending: BTreeMap<u64, PendingWrite>,
    historical: HashMap<u64, brain_db_sdk::wire::types::LifecycleEvent>,
    replay_capacity: usize,
}

impl WriteWindow {
    pub fn new(capacity: SpaceWindow, replay_capacity: usize) -> Self {
        Self {
            capacity,
            pending: BTreeMap::new(),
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
        self.pending.len() < self.capacity.limit().get()
    }

    /// The space's window, to size from a status or report.
    pub fn capacity(&mut self) -> &mut SpaceWindow {
        &mut self.capacity
    }

    /// The unsettled writes the space may hold now.
    pub fn limit(&self) -> usize {
        self.capacity.limit().get()
    }

    pub fn outstanding(&self) -> usize {
        self.pending.len()
    }

    /// The oldest unsettled write's LSN and evidence index.
    pub fn oldest(&self) -> Option<(u64, PendingWrite)> {
        self.pending
            .first_key_value()
            .map(|(&lsn, &write)| (lsn, write))
    }

    pub fn admit(&mut self, lsn: u64, write: PendingWrite) {
        debug_assert!(self.has_room());
        self.pending.insert(lsn, write);
    }

    /// Release every write the space status reports settled through
    /// `settled_through_lsn`, oldest first.
    pub fn settle_through(&mut self, settled_through_lsn: u64) -> Vec<PendingWrite> {
        let later = self
            .pending
            .split_off(&settled_through_lsn.saturating_add(1));
        std::mem::replace(&mut self.pending, later)
            .into_values()
            .collect()
    }

    /// Record a lifecycle event; `true` when it was the write's terminal.
    pub async fn record(
        &mut self,
        event: brain_db_sdk::wire::types::LifecycleEvent,
        evidence: &mut [MemoryWriteLifecycle],
        observer: &impl WriteObserver,
    ) -> std::io::Result<bool> {
        let Some(&write) = self.pending.get(&event.write_lsn) else {
            if self.historical.len() < self.replay_capacity
                && matches!(
                    event.state,
                    LifecycleState::Settled | LifecycleState::Failed { .. }
                )
            {
                self.historical.insert(event.write_lsn, event);
            }
            return Ok(false);
        };
        let lsn = event.write_lsn;
        let lifecycle = &mut evidence[write.evidence];
        if record_stage_event(lifecycle, event) {
            self.pending.remove(&lsn);
            observer
                .observe(WriteObservation::Terminal(
                    write.session,
                    write.turn,
                    lifecycle,
                ))
                .await?;
            return Ok(true);
        }
        Ok(false)
    }
}

/// Consecutive reopenings of an ended lifecycle stream without a lifecycle
/// event in between before the stream counts as lost.
const MAX_REOPENS: u32 = 2;

pub struct StageFeed {
    request: Option<SubscribeRequest>,
    subscription: Option<StageSubscription>,
    reopens: u32,
}

impl StageFeed {
    pub fn new(request: Option<SubscribeRequest>, subscription: Option<StageSubscription>) -> Self {
        Self {
            request,
            subscription,
            reopens: 0,
        }
    }

    /// Whether lifecycle events are still arriving.
    pub fn is_subscribed(&self) -> bool {
        self.subscription.is_some()
    }

    /// The open subscription, for the caller to unsubscribe.
    pub fn into_subscription(self) -> Option<StageSubscription> {
        self.subscription
    }

    pub async fn next(&mut self) -> JournalEvent {
        match &mut self.subscription {
            Some(stream) => {
                let event = next_stage_event(stream).await;
                if matches!(event, JournalEvent::Lifecycle(_)) {
                    self.reopens = 0;
                }
                event
            }
            None => std::future::pending().await,
        }
    }

    /// Resubscribe from `cursor` after Brain reported missed events.
    pub async fn resume(
        &mut self,
        client: &brain_db_sdk::BrainClient,
        cursor: SubscriptionCursor,
        deadline: Deadline,
    ) {
        tracing::warn!(
            position = cursor.position,
            "resuming lagged write lifecycle subscription"
        );
        self.resubscribe(client, Some(cursor), true, deadline).await;
    }

    /// Resubscribe from the last delivered cursor after the stream ended. A
    /// stream that ends again before any lifecycle event arrives is lost.
    pub async fn reopen(&mut self, client: &brain_db_sdk::BrainClient, deadline: Deadline) {
        let Some(stream) = &self.subscription else {
            return;
        };
        if self.reopens == MAX_REOPENS {
            tracing::warn!(
                reopens = self.reopens,
                "write lifecycle stream lost; settlement is read from the space status"
            );
            self.subscription = None;
            return;
        }
        self.reopens += 1;
        let cursor = stream.last_cursor();
        tracing::warn!(
            position = cursor.map(|cursor| cursor.position),
            "reopening ended write lifecycle subscription"
        );
        self.resubscribe(client, cursor, false, deadline).await;
    }

    async fn resubscribe(
        &mut self,
        client: &brain_db_sdk::BrainClient,
        cursor: Option<SubscriptionCursor>,
        open: bool,
        deadline: Deadline,
    ) {
        let Some(mut stream) = self.subscription.take() else {
            return;
        };
        let request = self
            .request
            .as_mut()
            .expect("open subscription has a request");
        request.from_cursor = cursor;
        let options = CallOptions::default();
        let resumed = tokio::time::timeout_at(deadline, async {
            if open {
                if let Err(error) = stream.unsubscribe(&options).await {
                    tracing::warn!(%error, "lagged subscription unsubscribe failed");
                }
            }
            client.subscribe(request, &options).await
        })
        .await;
        match resumed {
            Ok(Ok(answer)) => self.subscription = Some(answer.value),
            Ok(Err(error)) => tracing::warn!(%error, "write lifecycle resubscribe failed"),
            Err(error) => tracing::warn!(%error, "write lifecycle resubscribe deadline reached"),
        }
    }
}
