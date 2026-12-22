//! A turn Brain refused as overloaded, held until its space can admit it.

use std::fmt;
use std::time::Duration;

use brain_db_sdk::wire::types::SpaceStatusResponse;
use tokio::time::Instant as Deadline;

/// The turn of one space ingest that Brain last refused as overloaded.
///
/// An overloaded refusal is admission backpressure, not a failed write: the
/// turn is re-sent, never dropped. It becomes due when a space status
/// reports the space's processing lag within its budget, or when the
/// refusal's `retry_after` has passed, whichever comes first. No later turn
/// is sent while one is held, so the space's write order is kept.
pub struct Backpressure<T> {
    held: Option<Held<T>>,
    retries: u64,
}

struct Held<T> {
    turn: T,
    retry_after: Option<Duration>,
    resend_at: Option<Deadline>,
    admissible: bool,
}

impl<T> Backpressure<T> {
    pub const fn new() -> Self {
        Self {
            held: None,
            retries: 0,
        }
    }

    /// Brain refused `turn` as overloaded, asking the client to wait
    /// `retry_after` when it named a wait.
    pub fn refused(&mut self, turn: T, retry_after: Option<Duration>) {
        debug_assert!(self.held.is_none(), "one turn is held at a time");
        self.held = Some(Held {
            turn,
            retry_after,
            resend_at: retry_after.and_then(|delay| Deadline::now().checked_add(delay)),
            admissible: false,
        });
    }

    /// Whether a refused turn waits to be re-sent.
    pub const fn is_holding(&self) -> bool {
        self.held.is_some()
    }

    /// When the held turn's `retry_after` passes, if Brain named one.
    pub fn resend_at(&self) -> Option<Deadline> {
        self.held.as_ref().and_then(|held| held.resend_at)
    }

    /// A space status read while a turn is held: a lag within the budget
    /// means Brain admits writes to the space again.
    pub fn observe(&mut self, status: &SpaceStatusResponse) {
        if let Some(held) = &mut self.held {
            held.admissible |= status.processing_lag <= status.processing_lag_budget;
        }
    }

    /// The held turn, once it is due for re-sending; each one taken counts as
    /// one overloaded retry.
    pub fn take_due(&mut self) -> Option<T> {
        let due = self.held.as_ref().is_some_and(|held| {
            held.admissible || held.resend_at.is_some_and(|at| Deadline::now() >= at)
        });
        if !due {
            return None;
        }
        self.retries += 1;
        self.held.take().map(|held| held.turn)
    }

    /// Give up on the held turn: the run stopped progressing while Brain
    /// kept refusing it.
    pub fn abandon(&mut self, idle: Duration) -> Option<(T, BackpressureStall)> {
        let retries = self.retries;
        self.held.take().map(|held| {
            (
                held.turn,
                BackpressureStall {
                    idle,
                    retries,
                    retry_after: held.retry_after,
                },
            )
        })
    }

    /// Overloaded refusals re-sent so far.
    pub const fn retries(&self) -> u64 {
        self.retries
    }
}

/// Why an ingest stopped re-sending a turn Brain refused as overloaded: the
/// run made no progress for its stall window while the turn was held.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackpressureStall {
    idle: Duration,
    retries: u64,
    retry_after: Option<Duration>,
}

impl fmt::Display for BackpressureStall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Brain refused a write as overloaded and the run made no progress for {} ms; \
             {} overloaded refusals re-sent in this space",
            self.idle.as_millis(),
            self.retries
        )?;
        match self.retry_after {
            Some(delay) => write!(f, "; last retry_after {} ms", delay.as_millis()),
            None => f.write_str("; the last refusal named no retry_after"),
        }
    }
}
