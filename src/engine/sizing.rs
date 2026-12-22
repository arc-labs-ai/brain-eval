//! How much work a run admits at once: the ingest window and the worker
//! pools, from the configuration and the bounds Brain advertises.

use std::num::NonZeroUsize;
use std::time::Duration;

use serde::Deserialize;

use crate::client::harness::IngestPolicy;
use crate::config::RunConfig;
use crate::engine::PoolLimits;

/// The largest bounds document read.
const MAX_BOUNDS_BYTES: usize = 64 * 1024;

#[derive(Deserialize)]
struct AdvertisedBounds {
    tenant_llm_calls: Option<usize>,
    inflight_memories: Option<usize>,
}

/// The ingest policy and pool limits of `config`. Brain's bounds are asked
/// once, only when a pool or the ingest window is left to them; the ingest
/// window is not asked for a run that writes nothing. Without an answer the
/// machine's parallelism applies.
pub async fn execution_policies(config: &RunConfig) -> (IngestPolicy, PoolLimits) {
    let ingest = config.ingest();
    let execution = config.execution();
    let pools = execution.pools();
    let writes = config.target().ingest().is_some();
    let brain = if pools.needs_brain_defaults() || (writes && ingest.window().is_none()) {
        advertised_window(config).await
    } else {
        None
    };
    let window = ingest
        .window()
        .or(brain)
        .unwrap_or_else(IngestPolicy::machine_window);
    (
        IngestPolicy::new(
            window,
            Duration::from_secs(ingest.stall_timeout_secs().get().into()),
        ),
        pools.resolve(execution.fallback(), brain),
    )
}

/// The smaller of Brain's advertised model-call and in-flight-memory bounds;
/// `None` when no bounds URL is set or the answer is missing, slow (over
/// 2 s), larger than 64 KiB or malformed.
async fn advertised_window(config: &RunConfig) -> Option<NonZeroUsize> {
    let ingest = config.ingest();
    let url = ingest.bounds_url()?;
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .timeout(Duration::from_secs(2))
        .build()
        .ok()?;
    let mut request = client.get(url.clone());
    if let Some(token) = ingest
        .bounds_token_env()
        .and_then(|name| config.secret(name))
    {
        request = request.bearer_auth(token.expose_secret());
    }
    let mut response = request.send().await.ok()?.error_for_status().ok()?;
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.ok()? {
        if chunk.len() > MAX_BOUNDS_BYTES - body.len() {
            return None;
        }
        body.extend_from_slice(&chunk);
    }
    let bounds: AdvertisedBounds = serde_json::from_slice(&body).ok()?;
    [bounds.tenant_llm_calls, bounds.inflight_memories]
        .into_iter()
        .flatten()
        .filter_map(NonZeroUsize::new)
        .min()
}
