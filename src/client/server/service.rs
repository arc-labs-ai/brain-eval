//! The service principal a run acts through on a server the caller
//! reaches: its endpoint, namespace, service space and data-plane token.

use std::net::SocketAddr;

use uuid::Uuid;

use crate::client::auth::Secret;

/// A service principal bound to one namespace of one server.
#[derive(Clone)]
pub struct ServiceBinding {
    endpoint: SocketAddr,
    namespace: String,
    space: Uuid,
    token: Secret,
    metrics: Option<SocketAddr>,
}

impl ServiceBinding {
    /// The principal holding `token`, whose own space is `space`, acting in
    /// `namespace` on the server at `endpoint`; `metrics` is the server's
    /// Prometheus listener when the caller knows it.
    #[must_use]
    pub fn new(
        endpoint: SocketAddr,
        namespace: impl Into<String>,
        space: Uuid,
        token: Secret,
        metrics: Option<SocketAddr>,
    ) -> Self {
        Self {
            endpoint,
            namespace: namespace.into(),
            space,
            token,
            metrics,
        }
    }

    /// The data-plane endpoint.
    #[must_use]
    pub const fn endpoint(&self) -> SocketAddr {
        self.endpoint
    }

    /// The namespace the principal acts in.
    #[must_use]
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    /// The principal's own space.
    #[must_use]
    pub const fn space(&self) -> Uuid {
        self.space
    }

    /// The data-plane token.
    #[must_use]
    pub const fn token(&self) -> &Secret {
        &self.token
    }

    /// The server's Prometheus listener, when known.
    #[must_use]
    pub const fn metrics(&self) -> Option<SocketAddr> {
        self.metrics
    }
}
