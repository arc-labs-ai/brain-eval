//! How much work a run admits at once: the ingest window and the worker
//! pools, from the configuration and the bounds Brain advertises.

use std::num::NonZeroUsize;
use std::time::Duration;

use serde::Deserialize;

use crate::client::harness::{IngestPolicy, IngestWindow};
use crate::config::RunConfig;
use crate::engine::PoolLimits;

/// The largest bounds document read.
const MAX_BOUNDS_BYTES: usize = 64 * 1024;

/// The bounds Brain advertises, as far as the run reads them.
#[derive(Clone, Copy, Default, Deserialize)]
struct AdvertisedBounds {
    tenant_llm_calls: Option<usize>,
    inflight_memories: Option<usize>,
}

impl AdvertisedBounds {
    /// Memories one shard keeps resident while they compose: the run-wide
    /// bound on unsettled writes, since every space of a run lives in one
    /// namespace on one shard.
    fn resident(self) -> Option<NonZeroUsize> {
        self.inflight_memories.and_then(NonZeroUsize::new)
    }

    /// The smaller of the model-call and in-flight-memory bounds, the
    /// default for Brain-facing pools.
    fn pool_default(self) -> Option<NonZeroUsize> {
        [self.tenant_llm_calls, self.inflight_memories]
            .into_iter()
            .flatten()
            .filter_map(NonZeroUsize::new)
            .min()
    }

    /// Each space's window: the configured one, else a share of Brain's
    /// resident bound, else the space's own lag budget.
    fn ingest_window(self, configured: Option<NonZeroUsize>) -> IngestWindow {
        match (configured, self.resident()) {
            (Some(window), _) => IngestWindow::configured(window),
            (None, Some(capacity)) => IngestWindow::resident(capacity),
            (None, None) => IngestWindow::lag_budget(),
        }
    }
}

/// The ingest policy and pool limits of `config`. Brain's bounds are asked
/// once, only when a pool or the ingest window is left to them; the ingest
/// window is not asked for a run that writes nothing. Without an answer
/// pools take the machine's parallelism and each space its lag budget.
pub async fn execution_policies(config: &RunConfig) -> (IngestPolicy, PoolLimits) {
    let ingest = config.ingest();
    let execution = config.execution();
    let pools = execution.pools();
    let writes = config.target().ingest().is_some();
    let bounds = if pools.needs_brain_defaults() || (writes && ingest.window().is_none()) {
        match ingest.bounds_url() {
            Some(url) => advertised_bounds(config, url).await.unwrap_or_else(|reason| {
                tracing::warn!(
                    url = %url,
                    reason,
                    "Brain bounds unreadable; pools take the machine's parallelism and each space its lag budget"
                );
                AdvertisedBounds::default()
            }),
            None => AdvertisedBounds::default(),
        }
    } else {
        AdvertisedBounds::default()
    };
    (
        IngestPolicy::new(
            bounds.ingest_window(ingest.window()),
            Duration::from_secs(ingest.stall_timeout_secs().get().into()),
        ),
        pools.resolve(execution.fallback(), bounds.pool_default()),
    )
}

/// Brain's advertised bounds at `url`, or why they could not be read: the
/// request failed or was refused, or the answer was slow (over 2 s), larger
/// than 64 KiB or malformed.
async fn advertised_bounds(
    config: &RunConfig,
    url: &reqwest::Url,
) -> Result<AdvertisedBounds, &'static str> {
    let ingest = config.ingest();
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .timeout(Duration::from_secs(2))
        .build()
        .map_err(|_| "http client unavailable")?;
    let mut request = client.get(url.clone());
    if let Some(token) = ingest
        .bounds_token_env()
        .and_then(|name| config.secret(name))
    {
        request = request.bearer_auth(token.expose_secret());
    }
    let mut response = request
        .send()
        .await
        .map_err(|_| "request failed")?
        .error_for_status()
        .map_err(|_| "request refused")?;
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|_| "body read failed")? {
        if chunk.len() > MAX_BOUNDS_BYTES - body.len() {
            return Err("document too large");
        }
        body.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&body).map_err(|_| "malformed document")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds(document: &str) -> AdvertisedBounds {
        serde_json::from_str(document).unwrap()
    }

    #[test]
    fn the_ingest_window_is_the_resident_bound_not_the_model_call_bound() {
        let bounds = bounds(r#"{"inflight_memories":64,"tenant_llm_calls":15,"llm_fanout":30}"#);
        assert_eq!(bounds.resident(), NonZeroUsize::new(64));
        assert_eq!(bounds.ingest_window(None).open_for_test(), 64);
        assert_eq!(
            bounds.ingest_window(NonZeroUsize::new(6)).open_for_test(),
            6
        );
    }

    #[test]
    fn pools_still_default_to_the_smaller_advertised_bound() {
        let bounds = bounds(r#"{"inflight_memories":64,"tenant_llm_calls":15}"#);
        assert_eq!(bounds.pool_default(), NonZeroUsize::new(15));
    }

    #[test]
    fn without_a_resident_bound_each_space_takes_its_lag_budget() {
        let bounds = bounds(r#"{"tenant_llm_calls":15}"#);
        assert_eq!(bounds.resident(), None);
        assert_eq!(bounds.ingest_window(None).open_for_test(), 1);
        assert_eq!(
            AdvertisedBounds::default()
                .ingest_window(None)
                .open_for_test(),
            1
        );
    }

    trait OpenForTest {
        fn open_for_test(&self) -> usize;
    }

    impl OpenForTest for IngestWindow {
        fn open_for_test(&self) -> usize {
            self.open().limit().get()
        }
    }
}
