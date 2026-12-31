//! How many unsettled writes one space may hold: the operator's fixed
//! window, a share of Brain's run-wide resident bound, or the space's own
//! processing-lag budget.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use tracing::info;

/// Where the per-space window of a run comes from. Cloned into every space;
/// clones of a resident share count the same ingesting spaces.
#[derive(Clone)]
pub struct IngestWindow(Source);

#[derive(Clone)]
enum Source {
    Configured(NonZeroUsize),
    Resident(ResidentShare),
    LagBudget,
}

impl IngestWindow {
    /// The operator's fixed window of unsettled writes per space.
    #[must_use]
    pub fn configured(window: NonZeroUsize) -> Self {
        Self(Source::Configured(window))
    }

    /// Brain's resident bound of in-flight memories, shared by every space
    /// of the run that is ingesting at the same moment.
    #[must_use]
    pub fn resident(capacity: NonZeroUsize) -> Self {
        Self(Source::Resident(ResidentShare::new(capacity)))
    }

    /// Each space's processing-lag budget, as its status reports it.
    #[must_use]
    pub fn lag_budget() -> Self {
        Self(Source::LagBudget)
    }

    /// Open the window of one space's ingest session. A resident share
    /// counts the space as ingesting until the returned window drops.
    pub fn open(&self) -> SpaceWindow {
        match &self.0 {
            Source::Configured(window) => SpaceWindow::Configured(*window),
            Source::Resident(share) => SpaceWindow::Resident(share.join()),
            Source::LagBudget => SpaceWindow::LagBudget(None),
        }
    }
}

impl Default for IngestWindow {
    fn default() -> Self {
        Self::lag_budget()
    }
}

/// A run-wide capacity of unsettled writes and the number of spaces
/// ingesting under it now.
#[derive(Clone)]
struct ResidentShare {
    capacity: NonZeroUsize,
    ingesting: Arc<AtomicUsize>,
}

impl ResidentShare {
    fn new(capacity: NonZeroUsize) -> Self {
        Self {
            capacity,
            ingesting: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn join(&self) -> ResidentSeat {
        self.ingesting.fetch_add(1, Ordering::AcqRel);
        ResidentSeat {
            share: self.clone(),
        }
    }
}

/// One ingesting space's claim on a resident share, released on drop.
pub struct ResidentSeat {
    share: ResidentShare,
}

impl ResidentSeat {
    /// The capacity divided among the spaces ingesting now, rounded up; at
    /// least one slot.
    fn limit(&self) -> NonZeroUsize {
        let spaces = self.share.ingesting.load(Ordering::Acquire).max(1);
        NonZeroUsize::new(self.share.capacity.get().div_ceil(spaces)).unwrap_or(NonZeroUsize::MIN)
    }

    fn spaces(&self) -> usize {
        self.share.ingesting.load(Ordering::Acquire)
    }
}

impl Drop for ResidentSeat {
    fn drop(&mut self) {
        self.share.ingesting.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The window of one space's ingest session.
pub enum SpaceWindow {
    Configured(NonZeroUsize),
    Resident(ResidentSeat),
    /// The last lag budget the space reported; one slot until a status has
    /// been read.
    LagBudget(Option<NonZeroUsize>),
}

impl SpaceWindow {
    /// The unsettled writes the space may hold now.
    pub fn limit(&self) -> NonZeroUsize {
        match self {
            Self::Configured(window) => *window,
            Self::Resident(seat) => seat.limit(),
            Self::LagBudget(budget) => budget.unwrap_or(NonZeroUsize::MIN),
        }
    }

    /// Whether the window is sized by the space's status, so a status must
    /// be read before the first write.
    pub fn needs_status(&self) -> bool {
        matches!(self, Self::LagBudget(None))
    }

    /// Take the lag budget of a space status. A zero budget still admits
    /// one write.
    pub fn observe_lag_budget(&mut self, budget: u64) {
        if let Self::LagBudget(current) = self {
            let budget = usize::try_from(budget).unwrap_or(usize::MAX);
            *current = Some(NonZeroUsize::new(budget).unwrap_or(NonZeroUsize::MIN));
        }
    }

    /// Log which source sized the window and its size at open.
    pub fn log_opened(&self) {
        let window = self.limit().get();
        match self {
            Self::Configured(_) => info!(source = "configured", window, "space ingest window"),
            Self::Resident(seat) => info!(
                source = "brain_resident_bound",
                window,
                capacity = seat.share.capacity.get(),
                spaces_ingesting = seat.spaces(),
                "space ingest window"
            ),
            Self::LagBudget(budget) => info!(
                source = "space_lag_budget",
                window,
                budget_read = budget.is_some(),
                "space ingest window"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(value: usize) -> NonZeroUsize {
        NonZeroUsize::new(value).unwrap()
    }

    #[test]
    fn one_ingesting_space_holds_the_whole_resident_bound() {
        let source = IngestWindow::resident(n(64));
        let space = source.open();
        assert_eq!(space.limit(), n(64));
    }

    #[test]
    fn spaces_ingesting_together_split_the_resident_bound_rounding_up() {
        let source = IngestWindow::resident(n(64));
        let spaces = [source.open(), source.clone().open(), source.open()];
        for space in &spaces {
            assert_eq!(space.limit(), n(22));
        }
    }

    #[test]
    fn a_finished_space_returns_its_share_to_the_spaces_still_ingesting() {
        let source = IngestWindow::resident(n(64));
        let first = source.open();
        let second = source.open();
        let third = source.open();
        assert_eq!(first.limit(), n(22));
        drop(third);
        assert_eq!(first.limit(), n(32));
        assert_eq!(second.limit(), n(32));
        drop(second);
        assert_eq!(first.limit(), n(64));
    }

    #[test]
    fn every_space_keeps_one_slot_when_spaces_outnumber_the_resident_bound() {
        let source = IngestWindow::resident(n(2));
        let spaces: Vec<_> = (0..5).map(|_| source.open()).collect();
        for space in &spaces {
            assert_eq!(space.limit(), n(1));
        }
    }

    #[test]
    fn the_configured_window_ignores_other_spaces_and_status() {
        let source = IngestWindow::configured(n(6));
        let mut space = source.open();
        let _other = source.open();
        space.observe_lag_budget(1024);
        assert_eq!(space.limit(), n(6));
        assert!(!space.needs_status());
    }

    #[test]
    fn without_brain_bounds_the_window_is_the_space_lag_budget() {
        let mut space = IngestWindow::default().open();
        assert!(space.needs_status());
        space.observe_lag_budget(1024);
        assert!(!space.needs_status());
        assert_eq!(space.limit(), n(1024));
        space.observe_lag_budget(48);
        assert_eq!(space.limit(), n(48));
    }

    #[test]
    fn an_unread_lag_budget_admits_one_write_until_a_status_arrives() {
        let mut space = IngestWindow::lag_budget().open();
        assert_eq!(space.limit(), n(1));
        space.observe_lag_budget(0);
        assert_eq!(space.limit(), n(1));
        space.observe_lag_budget(30);
        assert_eq!(space.limit(), n(30));
    }
}
