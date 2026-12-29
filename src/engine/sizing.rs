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

/// Why a run could not read its configured Brain bounds.
#[derive(Debug, thiserror::Error)]
pub enum SizingError {
    /// The configured route has no bound credential.
    #[error("Brain bounds require a bound ingest.bounds_token_env")]
    MissingToken,
    /// The HTTP client could not be built.
    #[error("Brain bounds HTTP client unavailable: {0}")]
    Client(#[source] reqwest::Error),
    /// The request did not receive a response.
    #[error("Brain bounds request failed: {0}")]
    Request(#[source] reqwest::Error),
    /// Brain returned a failed HTTP status.
    #[error("Brain bounds request refused: {0}")]
    Refused(#[source] reqwest::Error),
    /// The response body could not be read.
    #[error("Brain bounds body read failed: {0}")]
    Body(#[source] reqwest::Error),
    /// The response exceeded the bounds document size limit.
    #[error("Brain bounds document exceeds {MAX_BOUNDS_BYTES} bytes")]
    TooLarge,
    /// The body could not be decoded as a bounds document.
    #[error("Brain bounds document malformed: {0}")]
    Decode(#[source] serde_json::Error),
}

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
/// once, when an unset pool or the window of an ingesting run needs them.
/// Without a bounds URL, unset pools use the machine's parallelism and
/// each space uses its own lag budget.
///
/// # Errors
/// Refuses the run if the configured bounds are needed and cannot be read.
pub async fn execution_policies(
    config: &RunConfig,
) -> Result<(IngestPolicy, PoolLimits), SizingError> {
    let ingest = config.ingest();
    let execution = config.execution();
    let pools = execution.pools();
    let writes = config.target().ingest().is_some();
    let bounds = if pools.needs_brain_defaults() || (writes && ingest.window().is_none()) {
        match ingest.bounds_url() {
            Some(url) => advertised_bounds(config, url).await?,
            None => AdvertisedBounds::default(),
        }
    } else {
        AdvertisedBounds::default()
    };
    Ok((
        IngestPolicy::new(
            bounds.ingest_window(ingest.window()),
            Duration::from_secs(ingest.stall_timeout_secs().get().into()),
        ),
        pools.resolve(execution.fallback(), bounds.pool_default()),
    ))
}

/// Brain's advertised bounds at `url`, or why they could not be read: the
/// request failed or was refused, or the answer was slow (over 2 s), larger
/// than 64 KiB or malformed.
async fn advertised_bounds(
    config: &RunConfig,
    url: &reqwest::Url,
) -> Result<AdvertisedBounds, SizingError> {
    let token = config
        .ingest()
        .bounds_token_env()
        .and_then(|name| config.secret(name))
        .ok_or(SizingError::MissingToken)?;
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .timeout(Duration::from_secs(2))
        .build()
        .map_err(SizingError::Client)?;
    let mut response = client
        .get(url.clone())
        .bearer_auth(token.expose_secret())
        .send()
        .await
        .map_err(SizingError::Request)?
        .error_for_status()
        .map_err(SizingError::Refused)?;
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(SizingError::Body)? {
        if chunk.len() > MAX_BOUNDS_BYTES - body.len() {
            return Err(SizingError::TooLarge);
        }
        body.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&body).map_err(SizingError::Decode)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{resolve_run, CliLayer, EnvLayer};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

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

    #[tokio::test]
    async fn unreadable_configured_bounds_refuse_the_run() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1/bounds", listener.local_addr().unwrap());
        let cli = CliLayer::new(
            [
                ("bench", "smoke"),
                ("brain.endpoint", "127.0.0.1:9090"),
                ("brain.namespace", "eval-ns"),
                (
                    "brain.service_space",
                    "15a99947-619a-4e8d-b116-0a02e1283ab1",
                ),
                ("brain.data_token_env", "EVAL_FIXTURE_DATA_TOKEN"),
                ("ingest.bounds_token_env", "EVAL_FIXTURE_BOUNDS_TOKEN"),
                ("ingest.bounds_url", &url),
            ]
            .map(|(key, value)| (key, value.to_owned())),
        )
        .unwrap();
        let env = EnvLayer::new(|name| match name {
            "EVAL_FIXTURE_DATA_TOKEN" => Some("fixture-data-token".into()),
            "EVAL_FIXTURE_BOUNDS_TOKEN" => Some("fixture-bounds-token".into()),
            _ => None,
        })
        .unwrap();
        let config = resolve_run(&cli, &env, None).unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut stream = BufReader::new(stream);
            let mut request = String::new();
            loop {
                let mut line = String::new();
                assert_ne!(stream.read_line(&mut line).await.unwrap(), 0);
                if line == "\r\n" {
                    break;
                }
                request.push_str(&line);
            }
            assert!(request.starts_with("GET /v1/bounds "));
            assert!(request.contains("authorization: Bearer fixture-bounds-token\r\n"));
            stream
                .get_mut()
                .write_all(
                    b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .await
                .unwrap();
        });

        let error = execution_policies(&config)
            .await
            .err()
            .expect("an unreadable bounds document refuses the run");
        let SizingError::Refused(cause) = &error else {
            panic!("expected an HTTP refusal, got {error}");
        };
        assert_eq!(cause.status(), Some(reqwest::StatusCode::UNAUTHORIZED));
        assert!(error.to_string().contains("401"));
        server.await.unwrap();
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
