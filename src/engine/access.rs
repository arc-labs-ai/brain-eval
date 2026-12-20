//! How a run reaches Brain, and how one conversation reaches its space.

use std::sync::Arc;

use super::target::{SpaceSource, TargetSource};
use crate::client::harness::{BrainEvalHarness, CheckedService, HarnessError};
use crate::domain::TurnCap;

/// The run's connection: admin-minted keys, or the checked service
/// delegation acting in the spaces its target names.
#[derive(Clone)]
pub enum RunAccess {
    /// Data-plane keys minted per space through the admin plane.
    Direct,
    /// The checked service, the spaces its target names, and the metrics
    /// endpoint the write path is observed through.
    Delegated {
        /// The checked service delegation.
        service: CheckedService,
        /// Where this pass's conversations live.
        target: Arc<TargetSource>,
        /// The Brain metrics endpoint, when configured.
        metrics_url: Option<Arc<reqwest::Url>>,
    },
}

impl RunAccess {
    /// Whether the run acts through the service delegation.
    pub const fn delegated(&self) -> bool {
        matches!(self, Self::Delegated { .. })
    }

    /// How many turns of each conversation the run ingests.
    pub fn turn_cap(&self) -> TurnCap {
        match self {
            Self::Delegated { target, .. } => {
                target.ingest().map_or(TurnCap::All, |scope| scope.turns())
            }
            Self::Direct => TurnCap::All,
        }
    }
}

/// One conversation's opened space.
#[derive(Clone)]
pub enum ConversationAccess<'a> {
    /// A space addressed by its own minted key.
    Direct {
        /// The space id.
        space_id: [u8; 16],
        /// The space's data-plane key.
        token: String,
    },
    /// A space the delegation addresses by selector.
    Delegated {
        /// The checked service delegation.
        service: &'a CheckedService,
        /// The delegated selector.
        selector: String,
    },
}

impl ConversationAccess<'_> {
    /// A fresh native connection to the space.
    pub async fn connect(
        &self,
        endpoint: std::net::SocketAddr,
    ) -> Result<BrainEvalHarness, HarnessError> {
        match self {
            Self::Direct { space_id, token } => {
                BrainEvalHarness::connect_with_token(endpoint, *space_id, token.clone()).await
            }
            Self::Delegated { service, selector } => {
                service.connect_conversation(selector.clone()).await
            }
        }
    }
}
