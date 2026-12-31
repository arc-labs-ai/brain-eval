//! Adjust admission of new conversations under extraction pressure.

use std::sync::Mutex;
use std::time::Duration;

use tokio::sync::Notify;
use tokio::time::Instant;

use crate::client::drain::ResolvedMetrics;
use crate::run::{Event, Journal};

pub struct WriteAdmission {
    ceiling: usize,
    state: Mutex<Window>,
    activity: Notify,
}

struct Window {
    active: usize,
    capacity: usize,
    queue: Option<u64>,
    deferred_until: Instant,
}

pub struct WritePermit<'a>(&'a WriteAdmission);

impl WriteAdmission {
    pub fn new(ceiling: usize) -> Self {
        Self {
            ceiling,
            state: Mutex::new(Window {
                active: 0,
                capacity: ceiling,
                queue: None,
                deferred_until: Instant::now(),
            }),
            activity: Notify::new(),
        }
    }

    pub async fn enter(&self) -> WritePermit<'_> {
        loop {
            let activity = self.activity.notified();
            let wait = {
                let mut window = self.state.lock().expect("write admission");
                let now = Instant::now();
                if now < window.deferred_until {
                    Some(window.deferred_until)
                } else if window.active < window.capacity {
                    window.active += 1;
                    return WritePermit(self);
                } else {
                    None
                }
            };
            if let Some(wait) = wait {
                tokio::select! {
                    _ = activity => {}
                    _ = tokio::time::sleep_until(wait) => {}
                }
            } else {
                activity.await;
            }
        }
    }

    fn sample(&self, queued: u64) {
        let mut window = self.state.lock().expect("write admission");
        let previous = window.queue.replace(queued);
        match previous {
            Some(previous) if queued > previous => window.capacity = (window.capacity / 2).max(1),
            Some(previous) if queued < previous || queued == 0 => {
                window.capacity = window.capacity.saturating_add(1).min(self.ceiling);
            }
            _ => {}
        }
        drop(window);
        self.activity.notify_waiters();
    }

    pub fn overload(&self, delay: Option<Duration>) {
        let mut window = self.state.lock().expect("write admission");
        if let Some(deadline) = delay.and_then(|delay| Instant::now().checked_add(delay)) {
            window.deferred_until = window.deferred_until.max(deadline);
        }
        window.capacity = (window.capacity / 2).max(1);
        drop(window);
        self.activity.notify_waiters();
    }

    pub async fn watch(
        &self,
        metrics: Option<ResolvedMetrics<'_>>,
        journal: Option<&Journal>,
    ) -> std::io::Result<()> {
        let Some(metrics) = metrics else {
            return std::future::pending().await;
        };
        let period = Duration::from_secs(2);
        let mut timer = tokio::time::interval_at(Instant::now() + period, period);
        timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            timer.tick().await;
            let Some(metrics) = metrics.scrape(period).await else {
                continue;
            };
            let Some(extraction_queue) = metrics.counter("brain_extraction_queue_depth").value()
            else {
                continue;
            };
            self.sample(extraction_queue);
            if let (Some(journal), Some(llm_in_flight)) = (
                journal,
                metrics.counter("brain_llm_calls_in_flight").value(),
            ) {
                journal
                    .record(Event::BrainMetrics {
                        extraction_queue,
                        llm_in_flight,
                    })
                    .await?;
            }
        }
    }
}

impl Drop for WritePermit<'_> {
    fn drop(&mut self) {
        self.0.state.lock().expect("write admission").active -= 1;
        self.0.activity.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn rising_extraction_queue_blocks_new_spaces_and_drain_reopens_admission() {
        let gate = WriteAdmission::new(4);
        let first = gate.enter().await;
        let second = gate.enter().await;
        gate.sample(1);
        gate.sample(2);
        let mut next = std::pin::pin!(gate.enter());
        assert!(futures::poll!(next.as_mut()).is_pending());
        drop(first);
        assert!(futures::poll!(next.as_mut()).is_ready());
        drop(second);
        gate.sample(1);
        let one = gate.enter().await;
        let two = gate.enter().await;
        let three = gate.enter().await;
        gate.overload(Some(Duration::from_secs(5)));
        drop((one, two, three));
        let start = Instant::now();
        let _permit = gate.enter().await;
        assert_eq!(start.elapsed(), Duration::from_secs(5));
    }
}
