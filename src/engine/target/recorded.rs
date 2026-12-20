//! A recorded corpus: for each selected conversation, the one space earlier
//! runs of this suite recorded in the run namespace and Brain still holds.
//!
//! Candidates come from the runs directory's journals, oldest run first, one
//! per distinct selector. None or several held candidates is a refusal
//! naming them. The spaces are read with no ingest, no settlement and no
//! corpus check, which the report states as a caveat.

use crate::bench::core::benchmark::EvalError;
use crate::client::harness::CheckedService;
use crate::domain::{IngestScope, Namespace, RecordedCorpus};
use crate::run::Journal;

use super::{space_slug, PassScope, PreparedSpaces, SpacePlan, SpaceSource};

/// Spaces earlier runs recorded.
#[derive(Clone)]
pub struct RecordedSource {
    namespace: Namespace,
}

/// A space an earlier run of the suite recorded for a conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedSpace {
    name: String,
    selector: String,
}

impl RecordedSpace {
    /// The space name the recording run gave it.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The delegated selector.
    #[must_use]
    pub fn selector(&self) -> &str {
        &self.selector
    }
}

impl RecordedSource {
    /// The source of `corpus`.
    #[must_use]
    pub fn new(corpus: &RecordedCorpus) -> Self {
        Self {
            namespace: corpus.namespace().clone(),
        }
    }
}

impl SpaceSource for RecordedSource {
    fn ingest(&self) -> Option<IngestScope> {
        None
    }

    async fn prepare(
        &self,
        scope: &PassScope<'_>,
        conversations: &[&str],
    ) -> Result<PreparedSpaces, EvalError> {
        let namespace = self.namespace.as_str();
        if scope.service.namespace() != namespace {
            return Err(EvalError::Pipeline(format!(
                "target recorded:{namespace} is not the service namespace {}",
                scope.service.namespace()
            )));
        }
        let mut spaces = Vec::with_capacity(conversations.len());
        let mut named = Vec::with_capacity(conversations.len());
        for conversation in conversations {
            let mut held = Vec::new();
            for candidate in
                recorded_spaces(namespace, scope.benchmark, conversation, scope.journal).await?
            {
                if space_exists(scope.service, &candidate.selector).await? {
                    held.push(candidate);
                }
            }
            let one = match held.as_slice() {
                [one] => one,
                [] => {
                    return Err(EvalError::Pipeline(format!(
                        "target recorded:{namespace}: no recorded eval space for conversation \
                         {conversation} exists in namespace {namespace}"
                    )))
                }
                several => {
                    let names = several
                        .iter()
                        .map(|candidate| format!("{} ({})", candidate.name, candidate.selector))
                        .collect::<Vec<_>>()
                        .join(", ");
                    return Err(EvalError::Pipeline(format!(
                        "target recorded:{namespace}: conversation {conversation} has {} eval \
                         spaces in namespace {namespace}: {names}; choose one with \
                         existing:{namespace}/<space>",
                        several.len()
                    )));
                }
            };
            named.push(format!("{conversation}={}", one.selector));
            spaces.push((
                (*conversation).to_owned(),
                SpacePlan::Ready(one.selector.clone()),
            ));
        }
        let caveat = format!(
            "read-only run against the spaces earlier runs recorded in namespace {namespace}: \
             {}; no ingest, no settlement and no corpus check",
            named.join(", ")
        );
        Ok(PreparedSpaces {
            spaces,
            caveats: vec![caveat],
            held: None,
        })
    }
}

/// The distinct spaces earlier runs of `benchmark` recorded for
/// `conversation` in `namespace`, oldest run first.
///
/// # Errors
/// Refuses a run without a durable runs directory, and a journal that
/// cannot be read.
pub async fn recorded_spaces(
    namespace: &str,
    benchmark: &str,
    conversation: &str,
    journal: Option<&Journal>,
) -> Result<Vec<RecordedSpace>, EvalError> {
    let journal = journal.ok_or_else(|| {
        EvalError::Pipeline("a recorded target needs the durable runs directory".into())
    })?;
    let mut runs = journal
        .recorded_selectors(namespace, conversation)
        .await
        .map_err(EvalError::Io)?;
    runs.sort_by_key(|(run, _)| *run);
    let mut found: Vec<RecordedSpace> = Vec::with_capacity(runs.len());
    for (run, selector) in runs {
        if found.iter().any(|candidate| candidate.selector == selector) {
            continue;
        }
        found.push(RecordedSpace {
            name: space_slug(benchmark, conversation, 1, run),
            selector,
        });
    }
    Ok(found)
}

/// How many current memories the space `selector` holds.
///
/// # Errors
/// Refuses a connection or listing failure.
pub async fn held_memories(service: &CheckedService, selector: &str) -> Result<u64, EvalError> {
    let harness = service
        .connect_conversation(selector.to_owned())
        .await
        .map_err(EvalError::Harness)?;
    let held = harness.current_memories().await;
    if let Err(error) = harness.close().await {
        tracing::debug!(%error, "memory count close failed");
    }
    held.map_err(|error| {
        EvalError::Pipeline(format!(
            "counting memories in space '{selector}' failed: {error}"
        ))
    })
}

/// Whether Brain holds the space the delegation addresses as `selector`.
///
/// # Errors
/// Refuses a connection or probe failure.
pub async fn space_exists(service: &CheckedService, selector: &str) -> Result<bool, EvalError> {
    let harness = service
        .connect_conversation(selector.to_owned())
        .await
        .map_err(EvalError::Harness)?;
    let exists = harness.space_exists().await;
    if let Err(error) = harness.close().await {
        tracing::debug!(%error, "space probe close failed");
    }
    exists.map_err(|error| {
        EvalError::Pipeline(format!("checking space '{selector}' failed: {error}"))
    })
}
