//! Product namespace provisioning. The returned control-plane ID is the
//! selector the gateway and native worker both use to address the space.

use std::time::Duration;

use reqwest::{Client, Response, StatusCode, Url};
use serde::Deserialize;

use crate::bench::datasets::ContentDigest;
use crate::client::Secret;
use crate::llm::ProviderBaseUrl;
use crate::run::RunId;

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
        let client = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|_| "could not configure the product gateway client")?;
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
            "the namespace has no provider credential; set OPENAI_PROXY_BASE_URL and OPENAI_PROXY_API_KEY",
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
        let mut response = loop {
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
        const MAX_SPACE_RESPONSE: usize = 64 * 1024;
        let mut body = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| "invalid product space response")?
        {
            if chunk.len() > MAX_SPACE_RESPONSE - body.len() {
                return Err("product space response exceeds size limit".into());
            }
            body.extend_from_slice(&chunk);
        }
        let space: Space =
            serde_json::from_slice(&body).map_err(|_| "invalid product space response")?;
        if space.space_id.is_nil() {
            return Err("invalid product space identity".into());
        }
        Ok(space.space_id.hyphenated().to_string())
    }
}

fn other_status(operation: &str, response: &Response) -> String {
    format!("{operation} returned HTTP {}", response.status().as_u16())
}

pub fn space_slug(suite: &str, conversation: &str, pass: usize, run_id: RunId) -> String {
    const GATEWAY_SLUG_BYTES: usize = 63;
    let run_id = run_id.to_string().replace('-', "");
    let run_id = if pass == 1 {
        run_id
    } else {
        format!("{run_id}-p{pass}")
    };
    let stem = conversation;
    let prefix = format!("eval-{suite}-");
    let capacity = GATEWAY_SLUG_BYTES.saturating_sub(prefix.len() + run_id.len() + 1);
    let valid = |byte: u8| {
        byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'-' | b'.' | b'_')
    };
    const HASHED: &str = ".h-";
    let name = if stem.len() <= capacity
        && stem.bytes().all(valid)
        && !stem.is_empty()
        && !stem.starts_with(HASHED)
    {
        stem.to_owned()
    } else {
        let digest = ContentDigest::from_bytes(stem.as_bytes()).into_hex();
        let suffix = &digest[..capacity.saturating_sub(HASHED.len()).min(12)];
        let label = stem
            .bytes()
            .filter(|byte| valid(*byte))
            .take(capacity.saturating_sub(HASHED.len() + suffix.len() + 1))
            .map(char::from)
            .collect::<String>();
        if label.is_empty() {
            format!("{HASHED}{suffix}")
        } else {
            format!("{HASHED}{label}-{suffix}")
        }
    };
    format!("{prefix}{name}-{run_id}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_slugs_keep_the_run_identity_and_distinguish_normalized_conversations() {
        let id = "019bbaee-53f0-7f58-abc3-aba9a9bcaa76".parse().unwrap();
        assert_eq!(
            space_slug("locomo", "conv-42", 1, id),
            "eval-locomo-conv-42-019bbaee53f07f58abc3aba9a9bcaa76"
        );
        let hashed = space_slug("beam", "foo?", 1, id);
        let name = hashed
            .strip_prefix("eval-beam-")
            .unwrap()
            .strip_suffix("-019bbaee53f07f58abc3aba9a9bcaa76")
            .unwrap();
        assert_ne!(hashed, space_slug("beam", name, 1, id));
        let one = space_slug(
            "longmemeval-s",
            "conversation-with-a-long-x-identifier",
            1,
            id,
        );
        let two = space_slug(
            "longmemeval-s",
            "conversation-with-a-long-y-identifier",
            1,
            id,
        );
        assert!(one.len() <= 63);
        assert_ne!(one, two);
        assert_ne!(
            space_slug("locomo", "foo-p2", 1, id),
            space_slug("locomo", "foo", 2, id)
        );
        assert_ne!(
            space_slug("locomo", "conv-42", 1, id),
            space_slug("locomo", "conv-42", 2, id)
        );
    }

    #[tokio::test]
    async fn product_path_registers_absent_credentials_and_creates_the_named_space() {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = Url::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
        let product = ProductNamespace::new(
            base,
            Secret::new("synthetic-namespace-key"),
            Some((
                ProviderBaseUrl::parse("https://proxy.example/v1").unwrap(),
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
}
