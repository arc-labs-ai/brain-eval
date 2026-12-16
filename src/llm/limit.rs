use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::{Semaphore, SemaphorePermit};
use tokio::time::{sleep_until, Instant};

/// Limits shared by every evaluator request and retry in a run.
#[derive(Clone, Copy)]
pub struct ProviderBudget {
    concurrency: NonZeroUsize,
    rpm: Option<NonZeroUsize>,
    tpm: Option<NonZeroUsize>,
}

impl ProviderBudget {
    /// Omitted rates leave the corresponding bucket disabled.
    pub fn new(
        concurrency: NonZeroUsize,
        rpm: Option<NonZeroUsize>,
        tpm: Option<NonZeroUsize>,
    ) -> Self {
        Self {
            concurrency,
            rpm,
            tpm,
        }
    }
}

/// Shared provider admission and retry cooldown.
#[derive(Clone)]
pub struct ProviderLimiter(Arc<Limiter>);

struct Limiter {
    slots: Semaphore,
    quota: Mutex<Quota>,
}

struct Quota {
    requests: Option<Bucket>,
    tokens: Option<Bucket>,
    updated: Instant,
    blocked_until: Instant,
}

struct Bucket {
    capacity: f64,
    available: f64,
}

impl Bucket {
    fn new(limit: NonZeroUsize) -> Self {
        let capacity = limit.get() as f64;
        Self {
            capacity,
            available: capacity,
        }
    }

    fn refill(&mut self, minutes: f64) {
        self.available = (self.available + minutes * self.capacity).min(self.capacity);
    }

    fn wait(&self, cost: f64) -> Duration {
        Duration::from_secs_f64((cost - self.available).max(0.0) * 60.0 / self.capacity)
    }
}

impl ProviderLimiter {
    /// Construct the owner of the quota and in-flight permits.
    pub fn new(budget: ProviderBudget) -> Self {
        let now = Instant::now();
        Self(Arc::new(Limiter {
            slots: Semaphore::new(budget.concurrency.get().min(Semaphore::MAX_PERMITS)),
            quota: Mutex::new(Quota {
                requests: budget.rpm.map(Bucket::new),
                tokens: budget.tpm.map(Bucket::new),
                updated: now,
                blocked_until: now,
            }),
        }))
    }

    /// Admit an estimated token cost. An oversized request cannot fit the bucket.
    pub async fn acquire(&self, tokens: usize) -> Option<SemaphorePermit<'_>> {
        let tokens = tokens as f64;
        loop {
            let slot = self.0.slots.acquire().await.expect("owned pool stays open");
            let ready = {
                let mut quota = self.0.quota.lock().expect("quota lock");
                quota.reserve(Instant::now(), tokens)?
            };
            match ready {
                None => return Some(slot),
                Some(ready) => {
                    drop(slot);
                    sleep_until(ready).await;
                }
            }
        }
    }

    /// Defer admissions across every client using this limiter.
    pub fn delay(&self, duration: Duration) {
        let Some(until) = Instant::now().checked_add(duration) else {
            return;
        };
        let mut quota = self.0.quota.lock().expect("quota lock");
        quota.blocked_until = quota.blocked_until.max(until);
    }
}

impl Quota {
    fn reserve(&mut self, now: Instant, tokens: f64) -> Option<Option<Instant>> {
        if self
            .tokens
            .as_ref()
            .is_some_and(|bucket| tokens > bucket.capacity)
        {
            return None;
        }
        let minutes = now.duration_since(self.updated).as_secs_f64() / 60.0;
        self.updated = now;
        let mut wait = self.blocked_until.saturating_duration_since(now);
        for (bucket, cost) in [(&mut self.requests, 1.0), (&mut self.tokens, tokens)] {
            if let Some(bucket) = bucket {
                bucket.refill(minutes);
                wait = wait.max(bucket.wait(cost));
            }
        }
        if !wait.is_zero() {
            return Some(Some(now + wait));
        }
        for (bucket, cost) in [(&mut self.requests, 1.0), (&mut self.tokens, tokens)] {
            if let Some(bucket) = bucket {
                bucket.available = (bucket.available - cost).max(0.0);
            }
        }
        Some(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn callers_share_token_and_request_budgets_and_cooldown() {
        let limiter = ProviderLimiter::new(ProviderBudget::new(
            NonZeroUsize::new(2).unwrap(),
            NonZeroUsize::new(2),
            NonZeroUsize::new(10),
        ));
        let before = Instant::now();
        let first = limiter.acquire(10).await.unwrap();
        let other = limiter.clone();
        limiter.delay(Duration::from_secs(45));
        let second = other.acquire(5).await.unwrap();
        assert_eq!(before.elapsed(), Duration::from_secs(45));
        drop((first, second));
        assert!(limiter.acquire(11).await.is_none());
        let before = Instant::now();
        let _third = limiter.acquire(10).await.unwrap();
        assert_eq!(before.elapsed(), Duration::from_secs(45));
    }

    #[tokio::test(start_paused = true)]
    async fn the_request_rate_spaces_admissions_once_the_minute_budget_is_spent() {
        let limiter = ProviderLimiter::new(ProviderBudget::new(
            NonZeroUsize::new(8).unwrap(),
            NonZeroUsize::new(2),
            None,
        ));
        let started = Instant::now();
        let _first = limiter.acquire(1_000_000).await.unwrap();
        let _second = limiter.acquire(1).await.unwrap();
        assert_eq!(started.elapsed(), Duration::ZERO);
        let _third = limiter.acquire(1).await.unwrap();
        assert_eq!(started.elapsed(), Duration::from_secs(30));
    }

    #[tokio::test(start_paused = true)]
    async fn the_token_budget_holds_a_request_until_its_estimate_refills() {
        let limiter = ProviderLimiter::new(ProviderBudget::new(
            NonZeroUsize::new(8).unwrap(),
            None,
            NonZeroUsize::new(100),
        ));
        let started = Instant::now();
        let _first = limiter.acquire(100).await.unwrap();
        let _second = limiter.acquire(50).await.unwrap();
        assert_eq!(started.elapsed(), Duration::from_secs(30));
    }

    #[tokio::test(start_paused = true)]
    async fn a_waiting_request_does_not_hold_a_concurrency_slot() {
        let limiter = ProviderLimiter::new(ProviderBudget::new(
            NonZeroUsize::MIN,
            None,
            NonZeroUsize::new(10),
        ));
        drop(limiter.acquire(10).await.unwrap());
        let mut refilling = std::pin::pin!(limiter.acquire(10));
        assert!(futures::poll!(refilling.as_mut()).is_pending());
        let other = limiter.clone();
        let mut oversized = std::pin::pin!(other.acquire(11));
        assert!(matches!(
            futures::poll!(oversized.as_mut()),
            std::task::Poll::Ready(None)
        ));
    }

    #[tokio::test]
    async fn cancelling_an_attempt_returns_its_concurrency_slot() {
        let limiter = ProviderLimiter::new(ProviderBudget::new(NonZeroUsize::MIN, None, None));
        let first = limiter.acquire(1).await.unwrap();
        let mut next = std::pin::pin!(limiter.acquire(1));
        assert!(futures::poll!(next.as_mut()).is_pending());
        drop(first);
        assert!(futures::poll!(next.as_mut()).is_ready());
    }
}
