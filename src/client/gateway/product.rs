//! Product namespace provisioning. The returned control-plane ID is the
//! selector the gateway and native worker both use to address the space.

use std::time::Duration;

use reqwest::{Client, StatusCode, Url};
use serde::Deserialize;

use crate::client::Secret;
use crate::domain::ProviderBaseUrl;

use super::{bounded_body, http_client, other_status, BodyError};

/// Gateway adapter for a dashboard-owned namespace.
#[derive(Clone)]
pub struct ProductNamespace {
    client: Client,
    gateway: Url,
    namespace_key: Secret,
    proxy: Option<(ProviderBaseUrl, Secret)>,
}

impl ProductNamespace {
    /// Bind the gateway and its credentials without contacting it.
    pub fn new(
        gateway: Url,
        namespace_key: Secret,
        proxy: Option<(ProviderBaseUrl, Secret)>,
    ) -> Result<Self, String> {
        let client = http_client().map_err(|_| "could not configure the product gateway client")?;
        Ok(Self {
            client,
            gateway,
            namespace_key,
            proxy,
        })
    }

    /// Ensure product operations and native workers target the same namespace.
    pub async fn verify_namespace(
        &self,
        service: &crate::client::harness::CheckedService,
    ) -> Result<(), crate::client::harness::HarnessError> {
        service.verify_namespace_key(&self.namespace_key).await
    }

    /// Register the proxy credential only for a namespace with no existing credential.
    pub async fn ensure_provider(&self) -> Result<(), String> {
        let url = self
            .gateway
            .join("/v1/llm-credential")
            .expect("validated gateway");
        let response = self
            .client
            .get(url.clone())
            .bearer_auth(self.namespace_key.expose_secret())
            .send()
            .await
            .map_err(|_| "could not check the namespace provider credential")?;
        if response.status().is_success() {
            return Ok(());
        }
        if response.status() != StatusCode::NOT_FOUND {
            return Err(other_status("namespace provider lookup", &response));
        }
        let (base, key) = self.proxy.as_ref().ok_or(
            "the namespace has no provider credential; configure providers.proxy to register one",
        )?;
        let response = self
            .client
            .put(url)
            .bearer_auth(self.namespace_key.expose_secret())
            .json(&serde_json::json!({
                "provider": "openai",
                "base_url": base.as_str(),
                "api_key": key.expose_secret(),
            }))
            .send()
            .await
            .map_err(|_| "could not register the namespace provider credential")?;
        if !response.status().is_success() {
            return Err(other_status("namespace provider registration", &response));
        }
        Ok(())
    }

    /// Provision the named product space and return its canonical UUID selector.
    pub async fn create_space(&self, slug: &str) -> Result<String, String> {
        let url = self.gateway.join("/v1/spaces").expect("validated gateway");
        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        let mut retry = Duration::from_millis(100);
        let response = loop {
            let response = self
                .client
                .post(url.clone())
                .bearer_auth(self.namespace_key.expose_secret())
                .header("x-brain-space", slug)
                .json(&serde_json::json!({}))
                .timeout(deadline.saturating_duration_since(tokio::time::Instant::now()))
                .send()
                .await
                .map_err(|_| "could not provision the product space")?;
            if response.status().is_success() {
                break response;
            }
            if !matches!(
                response.status(),
                StatusCode::SERVICE_UNAVAILABLE | StatusCode::TOO_MANY_REQUESTS
            ) {
                return Err(other_status("product space provisioning", &response));
            }
            let delay = response
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|header| header.to_str().ok())
                .and_then(|value| {
                    value
                        .parse::<u64>()
                        .ok()
                        .map(Duration::from_secs)
                        .or_else(|| {
                            httpdate::parse_http_date(value).ok().map(|deadline| {
                                deadline
                                    .duration_since(std::time::SystemTime::now())
                                    .unwrap_or_default()
                            })
                        })
                })
                .unwrap_or(retry)
                .max(retry);
            if delay >= deadline.saturating_duration_since(tokio::time::Instant::now()) {
                return Err(other_status("product space provisioning", &response));
            }
            tokio::time::sleep(delay).await;
            retry = (retry * 2).min(Duration::from_secs(2));
        };
        #[derive(Deserialize)]
        struct Space {
            space_id: uuid::Uuid,
        }
        let body = bounded_body(response).await.map_err(|error| match error {
            BodyError::Read => "invalid product space response",
            BodyError::TooLarge => "product space response exceeds size limit",
        })?;
        let space: Space =
            serde_json::from_slice(&body).map_err(|_| "invalid product space response")?;
        if space.space_id.is_nil() {
            return Err("invalid product space identity".into());
        }
        Ok(space.space_id.hyphenated().to_string())
    }

    /// Erase the named product space and everything stored under it. A
    /// space the gateway no longer holds is already deleted.
    pub async fn delete_space(&self, slug: &str) -> Result<(), String> {
        let url = self.gateway.join("/v1/spaces").expect("validated gateway");
        let response = self
            .client
            .delete(url)
            .bearer_auth(self.namespace_key.expose_secret())
            .header("x-brain-space", slug)
            .send()
            .await
            .map_err(|_| "could not delete the product space")?;
        if response.status() == StatusCode::NOT_FOUND {
            return Ok(());
        }
        if !response.status().is_success() {
            return Err(other_status("product space deletion", &response));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn product_path_registers_absent_credentials_and_creates_the_named_space() {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = Url::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
        let product = ProductNamespace::new(
            base,
            Secret::new("synthetic-namespace-key"),
            Some((
                ProviderBaseUrl::parse("https://proxy.example/v1", crate::domain::Provider::Proxy)
                    .unwrap(),
                Secret::new("synthetic-provider-key"),
            )),
        )
        .unwrap();
        let requests = tokio::spawn(async move {
            let replies = [
                ("404 Not Found", r#"{"code":"resource.not_found"}"#),
                ("200 OK", r#"{"provider":"openai"}"#),
                ("200 OK", r#"{"provider":"openai"}"#),
                (
                    "201 Created",
                    r#"{"space_id":"019bbaee-53f0-7f58-abc3-aba9a9bcaa76"}"#,
                ),
            ];
            let mut requests = Vec::new();
            for (status, body) in replies {
                let (stream, _) = listener.accept().await.unwrap();
                let mut stream = BufReader::new(stream);
                let mut request = String::new();
                let mut len = 0;
                loop {
                    let mut line = String::new();
                    assert_ne!(stream.read_line(&mut line).await.unwrap(), 0);
                    request.push_str(&line);
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(value) = line.strip_prefix("content-length: ") {
                        len = value.trim().parse().unwrap();
                    }
                }
                let mut bytes = vec![0; len];
                stream.read_exact(&mut bytes).await.unwrap();
                request.push_str(std::str::from_utf8(&bytes).unwrap());
                requests.push(request);
                let reply = format!("HTTP/1.1 {status}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len());
                stream.get_mut().write_all(reply.as_bytes()).await.unwrap();
            }
            requests
        });
        product.ensure_provider().await.unwrap();
        product.ensure_provider().await.unwrap();
        let selector = product
            .create_space("eval-locomo-conv-42-fixture")
            .await
            .unwrap();
        assert_eq!(selector, "019bbaee-53f0-7f58-abc3-aba9a9bcaa76");
        let requests = requests.await.unwrap();
        assert!(requests
            .iter()
            .all(|request| request.contains("authorization: Bearer synthetic-namespace-key")));
        assert!(requests[0].starts_with("GET /v1/llm-credential "));
        assert!(requests[1].starts_with("PUT /v1/llm-credential "));
        assert!(requests[1].contains(r#""base_url":"https://proxy.example/v1""#));
        assert!(requests[1].contains(r#""api_key":"synthetic-provider-key""#));
        assert!(requests[2].starts_with("GET /v1/llm-credential "));
        assert!(requests[3].starts_with("POST /v1/spaces "));
        assert!(requests[3].contains("x-brain-space: eval-locomo-conv-42-fixture"));
    }

    /// Deleting a product space names it to the gateway under the namespace
    /// key; a space the gateway no longer holds is already deleted, and a
    /// refusal names the operation and status.
    #[tokio::test]
    async fn deleting_a_product_space_names_it_under_the_namespace_key() {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = Url::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
        let product =
            ProductNamespace::new(base, Secret::new("synthetic-namespace-key"), None).unwrap();
        let requests = tokio::spawn(async move {
            let mut requests = Vec::new();
            for status in ["200 OK", "404 Not Found", "403 Forbidden"] {
                let (stream, _) = listener.accept().await.unwrap();
                let mut stream = BufReader::new(stream);
                let mut request = String::new();
                loop {
                    let mut line = String::new();
                    assert_ne!(stream.read_line(&mut line).await.unwrap(), 0);
                    request.push_str(&line);
                    if line == "\r\n" {
                        break;
                    }
                }
                requests.push(request);
                let body = "{}";
                let reply = format!("HTTP/1.1 {status}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len());
                stream.get_mut().write_all(reply.as_bytes()).await.unwrap();
            }
            requests
        });
        product
            .delete_space("eval-locomo-conv-42-fixture")
            .await
            .unwrap();
        product
            .delete_space("eval-locomo-conv-43-fixture")
            .await
            .expect("an absent space is already deleted");
        let refused = product
            .delete_space("eval-locomo-conv-44-fixture")
            .await
            .unwrap_err();
        assert_eq!(refused, "product space deletion returned HTTP 403");
        let requests = requests.await.unwrap();
        assert!(requests[0].starts_with("DELETE /v1/spaces "));
        assert!(requests[0].contains("authorization: Bearer synthetic-namespace-key"));
        assert!(requests[0].contains("x-brain-space: eval-locomo-conv-42-fixture"));
    }
}
