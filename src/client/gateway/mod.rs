//! The hosted gateway's HTTP surface the eval uses: dashboard namespace
//! provisioning ([`ProductNamespace`]) and space-key verification
//! ([`GatewaySpaces`]).
//!
//! Every request goes to the configured gateway only: no ambient proxy, no
//! redirects, a bounded deadline and a bounded response body. A refusal
//! names the operation and HTTP status, never a credential or a response
//! body.

mod product;
mod whoami;

use std::time::Duration;

use reqwest::{Client, Response};

pub use product::ProductNamespace;
pub use whoami::{GatewaySpaces, VerifiedSpace, WhoamiError};

/// The largest gateway response body read.
const MAX_RESPONSE_BYTES: usize = 64 * 1024;

/// The client every gateway adapter uses.
fn http_client() -> Result<Client, reqwest::Error> {
    Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(30))
        .build()
}

/// The response body, refused when it exceeds [`MAX_RESPONSE_BYTES`].
async fn bounded_body(mut response: Response) -> Result<Vec<u8>, BodyError> {
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|_| BodyError::Read)? {
        if chunk.len() > MAX_RESPONSE_BYTES - body.len() {
            return Err(BodyError::TooLarge);
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// Why a gateway response body was not read.
#[derive(Debug, Clone, Copy)]
enum BodyError {
    Read,
    TooLarge,
}

fn other_status(operation: &str, response: &Response) -> String {
    format!("{operation} returned HTTP {}", response.status().as_u16())
}
