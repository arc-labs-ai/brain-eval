//! Settlement waits that end on Brain's evidence, never on a wall-clock
//! deadline per write: a run that keeps settling its writes is waited for
//! however long it takes, and a run where Brain neither acknowledges nor
//! settles any write for the stall window fails, naming what it waited for.

use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use brain_db_sdk::wire::types::{permissions, SpaceStatusRequest, SpaceStatusResponse};
use brain_db_sdk::{BrainError, CallOptions};
use tokio::time::Instant;

use super::BrainEvalHarness;

/// Consecutive transient status failures a wait absorbs before it fails.
const STATUS_RETRIES: u32 = 3;
/// First and longest pause between space status polls.
const STATUS_POLL_FIRST: Duration = Duration::from_millis(25);
const STATUS_POLL_LONGEST: Duration = Duration::from_secs(1);

/// The run's progress clock, shared by every space of the run: the last
/// moment Brain acknowledged or settled one of the run's writes. A write
/// window is bounded by unsettled writes, so acknowledgements without
/// settlement stop after one window per space.
#[derive(Clone)]
pub struct SettlementProgress {
    window: Duration,
    last: Arc<Mutex<Instant>>,
}

impl SettlementProgress {
    /// A clock that starts now and declares a stall after `window` without
    /// progress.
    #[must_use]
    pub fn new(window: Duration) -> Self {
        Self {
            window,
            last: Arc::new(Mutex::new(Instant::now())),
        }
    }

    /// How long the run may go without progress.
    #[must_use]
    pub const fn window(&self) -> Duration {
        self.window
    }

    /// Brain acknowledged or settled one of the run's writes.
    pub fn advanced(&self) {
        let now = Instant::now();
        let mut last = self.last.lock().expect("settlement progress");
        *last = (*last).max(now);
    }

    /// When the run stalls unless Brain progresses first.
    #[must_use]
    pub fn stall_deadline(&self) -> Instant {
        *self.last.lock().expect("settlement progress") + self.window
    }

    /// Time since the run last progressed.
    #[must_use]
    pub fn idle(&self) -> Duration {
        Instant::now().saturating_duration_since(*self.last.lock().expect("settlement progress"))
    }

    /// Whether the stall window has passed without progress.
    #[must_use]
    pub fn stalled(&self) -> bool {
        Instant::now() >= self.stall_deadline()
    }
}

/// The lifecycle stream a stalled wait was listening to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LifecycleStream {
    /// Lifecycle events could still arrive.
    Open,
    /// The subscription ended or could not be resumed; settlement was read
    /// from the space status alone.
    Lost,
    /// The wait read settlement from the space status alone.
    NotUsed,
}

/// The space's settlement the last status poll reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StatusAtStall {
    accepted_write_lsn: u64,
    settled_through_lsn: u64,
    extraction_pending: u64,
    processing_lag: u64,
    failed_writes: u64,
}

impl From<&SpaceStatusResponse> for StatusAtStall {
    fn from(status: &SpaceStatusResponse) -> Self {
        Self {
            accepted_write_lsn: status.accepted_write_lsn,
            settled_through_lsn: status.settled_through_lsn,
            extraction_pending: status.extraction_pending,
            processing_lag: status.processing_lag,
            failed_writes: status.failed_writes,
        }
    }
}

/// Why a settlement wait gave up: no write of the run was acknowledged or
/// settled for the stall window. Names the space's oldest unsettled write,
/// its last reported settlement and the lifecycle stream's state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettlementStall {
    idle: Duration,
    target: Option<u64>,
    outstanding: usize,
    oldest: Option<(u64, u128)>,
    status: Option<StatusAtStall>,
    stream: LifecycleStream,
}

impl SettlementStall {
    /// A stall while writes of this space were still outstanding.
    #[must_use]
    pub fn in_ingest(
        progress: &SettlementProgress,
        outstanding: usize,
        oldest: Option<(u64, u128)>,
        status: Option<&SpaceStatusResponse>,
        stream: LifecycleStream,
    ) -> Self {
        Self {
            idle: progress.idle(),
            target: None,
            outstanding,
            oldest,
            status: status.map(StatusAtStall::from),
            stream,
        }
    }

    /// A stall while waiting for the space to settle through `target`.
    #[must_use]
    pub fn at_barrier(
        progress: &SettlementProgress,
        target: u64,
        status: Option<&SpaceStatusResponse>,
    ) -> Self {
        Self {
            idle: progress.idle(),
            target: Some(target),
            outstanding: 0,
            oldest: None,
            status: status.map(StatusAtStall::from),
            stream: LifecycleStream::NotUsed,
        }
    }
}

impl fmt::Display for SettlementStall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Brain neither acknowledged nor settled any write of the run for {} s",
            self.idle.as_secs()
        )?;
        if let Some(target) = self.target {
            write!(f, "; waiting for the space to settle through lsn {target}")?;
        }
        if self.outstanding != 0 {
            write!(f, "; {} writes of this space unsettled", self.outstanding)?;
        }
        if let Some((lsn, memory_id)) = self.oldest {
            write!(f, ", oldest lsn {lsn} memory {memory_id:032x}")?;
        }
        match self.status {
            Some(status) => write!(
                f,
                "; space settled through lsn {} of {} accepted, extraction pending {}, \
                 processing lag {}, failed writes {}",
                status.settled_through_lsn,
                status.accepted_write_lsn,
                status.extraction_pending,
                status.processing_lag,
                status.failed_writes
            )?,
            None => f.write_str("; space status unavailable")?,
        }
        match self.stream {
            LifecycleStream::Open => f.write_str("; lifecycle stream open"),
            LifecycleStream::Lost => f.write_str("; lifecycle stream lost"),
            LifecycleStream::NotUsed => Ok(()),
        }
    }
}

/// Why a settlement wait failed.
#[derive(Debug, thiserror::Error)]
pub enum SettlementError {
    /// Brain made no progress on the run's writes for the stall window.
    #[error("settlement stalled: {0}")]
    Stalled(Box<SettlementStall>),
    /// Brain refused the status request.
    #[error(transparent)]
    Brain(#[from] BrainError),
}

fn is_transient(error: &BrainError) -> bool {
    error.is_overloaded() || matches!(error, BrainError::Io(_) | BrainError::Timeout(_))
}

impl BrainEvalHarness {
    /// The space's settlement snapshot.
    pub async fn space_settlement(&self) -> Result<SpaceStatusResponse, BrainError> {
        let request = SpaceStatusRequest {
            act_as: self.act_as(permissions::RECALL),
        };
        self.client
            .space_status(&request, &CallOptions::default())
            .await
            .map(|answer| answer.value)
    }

    /// Return the space snapshot once every write through `target` (or the
    /// accepted watermark of the first snapshot) is settled. Each advance of
    /// the space's settled watermark is run progress; the wait fails only
    /// when the run's progress clock passes its stall window. A write whose
    /// derivation failed terminally is settled with its failure: read
    /// `failed_writes`, `first_failure` and `latest_failure` on the snapshot.
    pub async fn await_settlement(
        &self,
        target: Option<u64>,
    ) -> Result<SpaceStatusResponse, SettlementError> {
        let progress = self.identity.ingest_options().ingest_policy().progress();
        let mut target = target;
        let mut settled = None;
        let mut last = None;
        let mut pause = STATUS_POLL_FIRST;
        let mut transient = 0;
        loop {
            match self.space_settlement().await {
                Ok(status) => {
                    transient = 0;
                    let target = *target.get_or_insert(status.accepted_write_lsn);
                    if settled.is_some_and(|before| status.settled_through_lsn > before) {
                        progress.advanced();
                        pause = STATUS_POLL_FIRST;
                    }
                    settled = Some(status.settled_through_lsn);
                    if status.settled_through_lsn >= target {
                        return Ok(status);
                    }
                    last = Some(status);
                }
                Err(error) if is_transient(&error) && transient < STATUS_RETRIES => {
                    transient += 1;
                }
                Err(error) => return Err(error.into()),
            }
            if progress.stalled() {
                return Err(SettlementError::Stalled(Box::new(
                    SettlementStall::at_barrier(
                        &progress,
                        target.unwrap_or_default(),
                        last.as_ref(),
                    ),
                )));
            }
            let wake = (Instant::now() + pause).min(progress.stall_deadline());
            tokio::time::sleep_until(wake).await;
            pause = (pause * 2).min(STATUS_POLL_LONGEST);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn progress_anywhere_in_the_run_defers_every_space_stall() {
        let progress = SettlementProgress::new(Duration::from_secs(60));
        let other_space = progress.clone();
        tokio::time::advance(Duration::from_secs(50)).await;
        assert!(!progress.stalled());
        other_space.advanced();
        tokio::time::advance(Duration::from_secs(50)).await;
        assert!(!progress.stalled());
        assert_eq!(progress.idle(), Duration::from_secs(50));
        tokio::time::advance(Duration::from_secs(10)).await;
        assert!(progress.stalled());
    }

    #[test]
    fn a_stall_names_the_oldest_unsettled_write_the_space_watermark_and_the_stream() {
        let progress = SettlementProgress::new(Duration::from_secs(1));
        let stall = SettlementStall {
            idle: Duration::from_secs(1200),
            target: None,
            outstanding: 102,
            oldest: Some((27081, 0x18a3)),
            status: Some(StatusAtStall {
                accepted_write_lsn: 27500,
                settled_through_lsn: 27080,
                extraction_pending: 102,
                processing_lag: 102,
                failed_writes: 0,
            }),
            stream: LifecycleStream::Lost,
        };
        assert_eq!(
            stall.to_string(),
            "Brain neither acknowledged nor settled any write of the run for 1200 s; 102 writes of this \
             space unsettled, oldest lsn 27081 memory 000000000000000000000000000018a3; space \
             settled through lsn 27080 of 27500 accepted, extraction pending 102, processing \
             lag 102, failed writes 0; lifecycle stream lost"
        );
        let barrier = SettlementStall::at_barrier(&progress, 9, None).to_string();
        assert!(
            barrier.contains("settle through lsn 9; space status unavailable"),
            "{barrier}"
        );
    }
}
