//! An existing space: one space the run did not create, named
//! `<namespace>/<space>` and authorised by its own space key.
//!
//! The gateway verifies the key: it must resolve to exactly the named
//! namespace and space and grant encode and recall. The verified space id
//! is the selector native writes and reads use through the service
//! delegation, the same transport a dashboard-created space uses; the space
//! key itself only authorises and resolves the space. The service namespace
//! must be the space's namespace, and the delegation must see the space.
//!
//! The space's current memories are counted before anything is ingested.
//! When it already held some, the report names the count and the ingest
//! scope and marks the result not comparable to a fresh-corpus run.

use crate::bench::core::benchmark::EvalError;
use crate::client::gateway::GatewaySpaces;
use crate::client::Secret;
use crate::domain::{ExistingSpace, IngestScope, SpaceRef};

use super::{held_memories, space_exists, PassScope, PreparedSpaces, SpacePlan, SpaceSource};

/// One existing space.
#[derive(Clone)]
pub struct ExistingSource {
    space: SpaceRef,
    key: Secret,
    gateway: GatewaySpaces,
    ingest: Option<IngestScope>,
}

impl ExistingSource {
    /// The source of `target`, verified with `key` through `gateway`.
    #[must_use]
    pub fn new(target: &ExistingSpace, key: Secret, gateway: GatewaySpaces) -> Self {
        Self {
            space: target.space().clone(),
            key,
            gateway,
            ingest: target.ingest(),
        }
    }
}

impl SpaceSource for ExistingSource {
    fn ingest(&self) -> Option<IngestScope> {
        self.ingest
    }

    async fn prepare(
        &self,
        scope: &PassScope<'_>,
        conversations: &[&str],
    ) -> Result<PreparedSpaces, EvalError> {
        let space = &self.space;
        let refuse =
            |reason: String| EvalError::Pipeline(format!("target existing:{space}: {reason}"));
        let [conversation] = conversations else {
            return Err(refuse(format!(
                "one space holds one conversation, but {} are selected",
                conversations.len()
            )));
        };
        if scope.service.namespace() != space.namespace().as_str() {
            return Err(refuse(format!(
                "the service namespace is {}",
                scope.service.namespace()
            )));
        }
        let verified = self
            .gateway
            .verify(space, &self.key)
            .await
            .map_err(|error| refuse(error.to_string()))?;
        let selector = verified.selector().to_owned();
        if !space_exists(scope.service, &selector).await? {
            return Err(refuse(format!(
                "the service delegation does not see space {selector}"
            )));
        }
        let held = held_memories(scope.service, &selector).await?;
        let ingested = self.ingest.map_or_else(
            || "nothing ingested; the space is scored as it is".to_owned(),
            |ingest| format!("ingest {} of conversation {conversation}", ingest.turns()),
        );
        let caveat = if held == 0 {
            format!(
                "existing space {space} ({selector}) held no memories before this run; \
                 corpus scope: {ingested}"
            )
        } else {
            format!(
                "existing space {space} ({selector}) held {held} memories before this run; \
                 corpus scope: {ingested}; not comparable to a fresh-corpus run"
            )
        };
        Ok(PreparedSpaces {
            spaces: vec![((*conversation).to_owned(), SpacePlan::Ready(selector))],
            caveats: vec![caveat],
            held: Some(held),
        })
    }
}
