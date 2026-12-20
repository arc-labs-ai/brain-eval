//! Metrics sources a wait scrapes: a bare socket or a resolved endpoint.

use std::net::SocketAddr;
use std::time::Duration;

use reqwest::{Client, Url};

use crate::client::metrics::PrometheusMetrics;

/// Bounded Prometheus scrapes against a resolved endpoint.
pub struct ResolvedMetrics<'a> {
    client: Client,
    url: &'a Url,
}

impl<'a> ResolvedMetrics<'a> {
    /// Build the run's metrics sampler with redirect and proxy forwarding disabled.
    pub fn new(url: &'a Url) -> Option<Self> {
        let client = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .ok()?;
        Some(Self { client, url })
    }

    /// Fetch and parse one bounded scrape.
    pub async fn scrape(&self, remaining: Duration) -> Option<PrometheusMetrics> {
        MetricsSource::Resolved {
            client: self.client.clone(),
            url: self.url,
        }
        .scrape(remaining)
        .await
    }
}

pub enum MetricsSource<'a> {
    Socket(SocketAddr),
    Resolved { client: Client, url: &'a Url },
}

impl MetricsSource<'_> {
    pub async fn scrape(&self, remaining: Duration) -> Option<PrometheusMetrics> {
        match self {
            Self::Socket(addr) => PrometheusMetrics::scrape(*addr).await.ok(),
            Self::Resolved { client, url } => {
                const MAX_SCRAPE_BYTES: usize = 8 * 1024 * 1024;
                let mut response = client
                    .get((*url).clone())
                    .timeout(remaining.min(Duration::from_secs(5)))
                    .send()
                    .await
                    .ok()?;
                if !response.status().is_success() {
                    return None;
                }
                let mut body = Vec::new();
                while let Some(chunk) = response.chunk().await.ok()? {
                    if chunk.len() > MAX_SCRAPE_BYTES - body.len() {
                        return None;
                    }
                    body.extend_from_slice(&chunk);
                }
                Some(PrometheusMetrics::parse(std::str::from_utf8(&body).ok()?))
            }
        }
    }
}
