//! How a run reaches Brain, and how one conversation reaches its space.

use std::sync::Arc;

use super::target::{SpaceSource, TargetSource};
use crate::client::harness::{BrainEvalHarness, CheckedService, HarnessError};
use crate::domain::TurnCap;

/// The run's connection: the checked service delegation, the spaces its
/// target names and the metrics endpoint the write path is observed
/// through.
#[derive(Clone)]
pub struct RunAccess {
    service: CheckedService,
    target: Arc<TargetSource>,
    metrics_url: Option<Arc<reqwest::Url>>,
}

impl RunAccess {
    /// The delegation `service` acting in the spaces `target` names.
    pub fn new(
        service: CheckedService,
        target: TargetSource,
        metrics_url: Option<reqwest::Url>,
    ) -> Self {
        Self {
            service,
            target: Arc::new(target),
            metrics_url: metrics_url.map(Arc::new),
        }
    }

    /// The same connection with `target` in place of the run's target.
    pub fn with_target(&self, target: TargetSource) -> Self {
        Self {
            service: self.service.clone(),
            target: Arc::new(target),
            metrics_url: self.metrics_url.clone(),
        }
    }

    /// The checked service delegation.
    pub const fn service(&self) -> &CheckedService {
        &self.service
    }

    /// Where this pass's conversations live.
    pub fn target(&self) -> &TargetSource {
        &self.target
    }

    /// The Brain metrics endpoint, when configured.
    pub fn metrics_url(&self) -> Option<&reqwest::Url> {
        self.metrics_url.as_deref()
    }

    /// How many turns of each conversation the run ingests.
    pub fn turn_cap(&self) -> TurnCap {
        self.target
            .ingest()
            .map_or(TurnCap::All, |scope| scope.turns())
    }
}

/// One conversation's opened space: a selector the delegation addresses.
#[derive(Clone)]
pub struct ConversationAccess<'a> {
    service: &'a CheckedService,
    selector: String,
}

impl<'a> ConversationAccess<'a> {
    /// The space `selector` names, reached through `service`.
    pub const fn new(service: &'a CheckedService, selector: String) -> Self {
        Self { service, selector }
    }

    /// The delegated selector.
    pub fn selector(&self) -> &str {
        &self.selector
    }

    /// A fresh native connection to the space.
    pub async fn connect(&self) -> Result<BrainEvalHarness, HarnessError> {
        self.service
            .connect_conversation(self.selector.clone())
            .await
    }
}
