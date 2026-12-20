//! Space-key verification through the gateway's `GET /v1/whoami`.
//!
//! An existing-space run names `<namespace>/<space>` and the variable
//! holding a key for it. The gateway resolves the key, addressed at that
//! space by `X-Brain-Space`, to the principal it authorises. The run is
//! admitted only when the resolved namespace and space name equal the
//! named ones exactly and the key grants both encode and recall. The
//! space's control-plane id is the selector native writes and reads use
//! through the service delegation, as for a dashboard-created space.

use reqwest::{StatusCode, Url};
use serde::Deserialize;

use crate::client::Secret;
use crate::domain::SpaceRef;

use super::{bounded_body, http_client, BodyError};

/// Gateway adapter that verifies space keys.
#[derive(Clone)]
pub struct GatewaySpaces {
    client: reqwest::Client,
    gateway: Url,
}

/// An existing space the key is verified to address and write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedSpace {
    space: SpaceRef,
    selector: String,
}

impl VerifiedSpace {
    /// The space the run named.
    #[must_use]
    pub fn space(&self) -> &SpaceRef {
        &self.space
    }

    /// The control-plane space id, hyphenated: the delegated selector.
    #[must_use]
    pub fn selector(&self) -> &str {
        &self.selector
    }
}

/// Why a space key was not admitted. No variant carries a credential or a
/// gateway response body.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum WhoamiError {
    /// The HTTP client could not be built.
    #[error("could not configure the gateway client")]
    Client,
    /// The gateway did not answer.
    #[error("could not reach the gateway to verify the space key")]
    Unreachable,
    /// The gateway refused the key.
    #[error("the gateway refused the space key (HTTP {0})")]
    KeyRefused(u16),
    /// The key's namespace holds no space of that name.
    #[error("the space key's namespace holds no space '{0}'")]
    SpaceNotFound(String),
    /// Any other gateway status.
    #[error("space key verification returned HTTP {0}")]
    Status(u16),
    /// The response was not a whoami identity.
    #[error("invalid whoami response")]
    InvalidResponse,
    /// The key belongs to another namespace.
    #[error("the space key belongs to namespace '{found}', not '{expected}'")]
    OtherNamespace {
        /// The namespace the run named.
        expected: String,
        /// The namespace the key resolved to.
        found: String,
    },
    /// The key resolved to another space.
    #[error("the space key addresses space '{found}', not '{expected}'")]
    OtherSpace {
        /// The space the run named.
        expected: String,
        /// The space the key resolved to.
        found: String,
    },
    /// The key lacks a permission the run needs.
    #[error("the space key does not grant {0}")]
    MissingGrant(&'static str),
}

/// The fields of the gateway's whoami answer this check reads.
#[derive(Debug, Deserialize)]
struct Whoami {
    namespace: String,
    space_id: uuid::Uuid,
    space: String,
    permissions: Grants,
}

#[derive(Debug, Deserialize)]
struct Grants {
    can_encode: bool,
    can_recall: bool,
}

impl GatewaySpaces {
    /// Bind the gateway without contacting it.
    ///
    /// # Errors
    /// Refuses when the HTTP client cannot be built.
    pub fn new(gateway: Url) -> Result<Self, WhoamiError> {
        let client = http_client().map_err(|_| WhoamiError::Client)?;
        Ok(Self { client, gateway })
    }

    /// Verify that `key` addresses `space` and may encode and recall in it.
    ///
    /// # Errors
    /// Refuses an unreachable gateway, a refused key, an unknown space, a
    /// namespace or space other than the named one, and a missing grant.
    pub async fn verify(
        &self,
        space: &SpaceRef,
        key: &Secret,
    ) -> Result<VerifiedSpace, WhoamiError> {
        let url = self
            .gateway
            .join("/v1/whoami")
            .map_err(|_| WhoamiError::Client)?;
        let response = self
            .client
            .get(url)
            .bearer_auth(key.expose_secret())
            .header("x-brain-space", space.space().as_str())
            .send()
            .await
            .map_err(|_| WhoamiError::Unreachable)?;
        match response.status() {
            status if status.is_success() => {}
            StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
                return Err(WhoamiError::KeyRefused(response.status().as_u16()))
            }
            StatusCode::NOT_FOUND => {
                return Err(WhoamiError::SpaceNotFound(space.space().to_string()))
            }
            status => return Err(WhoamiError::Status(status.as_u16())),
        }
        let body = bounded_body(response).await.map_err(|error| match error {
            BodyError::Read | BodyError::TooLarge => WhoamiError::InvalidResponse,
        })?;
        let whoami: Whoami =
            serde_json::from_slice(&body).map_err(|_| WhoamiError::InvalidResponse)?;
        admit(space, whoami)
    }
}

/// Admit a resolved identity for `space`: exact namespace and space name,
/// encode and recall granted, and a non-nil space id.
fn admit(space: &SpaceRef, whoami: Whoami) -> Result<VerifiedSpace, WhoamiError> {
    if whoami.namespace != space.namespace().as_str() {
        return Err(WhoamiError::OtherNamespace {
            expected: space.namespace().to_string(),
            found: whoami.namespace,
        });
    }
    if whoami.space != space.space().as_str() {
        return Err(WhoamiError::OtherSpace {
            expected: space.space().to_string(),
            found: whoami.space,
        });
    }
    if !whoami.permissions.can_encode {
        return Err(WhoamiError::MissingGrant("encode"));
    }
    if !whoami.permissions.can_recall {
        return Err(WhoamiError::MissingGrant("recall"));
    }
    if whoami.space_id.is_nil() {
        return Err(WhoamiError::InvalidResponse);
    }
    Ok(VerifiedSpace {
        space: space.clone(),
        selector: whoami.space_id.hyphenated().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn whoami(namespace: &str, space: &str, encode: bool, recall: bool) -> Whoami {
        serde_json::from_value(serde_json::json!({
            "namespace": namespace,
            "space_id": "01a2912d-cc90-7bf0-9df2-94f6f86bc2f8",
            "space": space,
            "permissions": {"can_encode": encode, "can_recall": recall, "can_admin": false},
        }))
        .unwrap()
    }

    #[test]
    fn a_space_key_is_admitted_only_for_its_exact_space_with_encode_and_recall() {
        let named: SpaceRef = "arc_labs/my-agent".parse().unwrap();
        let verified = admit(&named, whoami("arc_labs", "my-agent", true, true)).unwrap();
        assert_eq!(verified.selector(), "01a2912d-cc90-7bf0-9df2-94f6f86bc2f8");
        assert_eq!(verified.space(), &named);
        assert!(matches!(
            admit(&named, whoami("arc_labs_2", "my-agent", true, true)),
            Err(WhoamiError::OtherNamespace { .. })
        ));
        assert!(matches!(
            admit(&named, whoami("arc_labs", "My-Agent", true, true)),
            Err(WhoamiError::OtherSpace { .. })
        ));
        assert_eq!(
            admit(&named, whoami("arc_labs", "my-agent", false, true)),
            Err(WhoamiError::MissingGrant("encode"))
        );
        assert_eq!(
            admit(&named, whoami("arc_labs", "my-agent", true, false)),
            Err(WhoamiError::MissingGrant("recall"))
        );
    }
}
