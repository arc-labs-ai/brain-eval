//! Resolve an operator-named read target to the delegated selector each
//! selected conversation reads.
//!
//! A space id is its own selector. A space name is matched against the eval
//! space names earlier runs recorded for the conversation, and is otherwise
//! taken as a delegated selector. A namespace alone reads the one recorded
//! eval space for each conversation that Brain still holds; none or several
//! is a refusal naming the candidates.

use std::collections::BTreeMap;

use crate::bench::config::ReadTarget;
use crate::bench::core::benchmark::EvalError;
use crate::client::harness::CheckedService;
use crate::run::Journal;

use super::product::space_slug;

/// A space earlier runs of this suite recorded for a conversation.
struct Recorded {
    name: String,
    selector: String,
}

/// One selector per conversation, in conversation order.
pub async fn resolve(
    target: &ReadTarget,
    namespace: &str,
    benchmark: &str,
    conversations: &[&String],
    service: &CheckedService,
    journal: Option<&Journal>,
) -> Result<BTreeMap<String, String>, EvalError> {
    let mut selectors = BTreeMap::new();
    if let Some(space) = target.space() {
        let [conversation] = conversations else {
            return Err(EvalError::Pipeline(format!(
                "read target {target} names one space but {} conversations are selected",
                conversations.len()
            )));
        };
        let selector = match uuid::Uuid::parse_str(space) {
            Ok(id) => id.hyphenated().to_string(),
            Err(_) => recorded(namespace, benchmark, conversation, journal)
                .await?
                .into_iter()
                .find(|candidate| candidate.name == space)
                .map_or_else(|| space.to_owned(), |candidate| candidate.selector),
        };
        if !exists(service, &selector).await? {
            return Err(EvalError::Pipeline(format!(
                "read target {target}: Brain has no space '{selector}' in namespace {namespace}"
            )));
        }
        selectors.insert((*conversation).clone(), selector);
        return Ok(selectors);
    }
    for conversation in conversations {
        let mut held = Vec::new();
        for candidate in recorded(namespace, benchmark, conversation, journal).await? {
            if exists(service, &candidate.selector).await? {
                held.push(candidate);
            }
        }
        match held.as_slice() {
            [one] => {
                println!(
                    "eval: read target {target} — conversation {conversation} reads {} ({})",
                    one.name, one.selector
                );
                selectors.insert((*conversation).clone(), one.selector.clone());
            }
            [] => {
                return Err(EvalError::Pipeline(format!(
                    "read target {target}: no recorded eval space for conversation \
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
                    "read target {target}: conversation {conversation} has {} eval spaces in \
                     namespace {namespace}: {names}; choose one with space=<name or id>",
                    several.len()
                )));
            }
        }
    }
    Ok(selectors)
}

/// The distinct spaces earlier runs recorded for a conversation, oldest run first.
async fn recorded(
    namespace: &str,
    benchmark: &str,
    conversation: &str,
    journal: Option<&Journal>,
) -> Result<Vec<Recorded>, EvalError> {
    let journal = journal.ok_or_else(|| {
        EvalError::Pipeline("a read target needs the durable runs directory".into())
    })?;
    let mut runs = journal
        .recorded_selectors(namespace, conversation)
        .await
        .map_err(EvalError::Io)?;
    runs.sort_by_key(|(run, _)| *run);
    let mut found: Vec<Recorded> = Vec::with_capacity(runs.len());
    for (run, selector) in runs {
        if found.iter().any(|candidate| candidate.selector == selector) {
            continue;
        }
        found.push(Recorded {
            name: space_slug(benchmark, conversation, 1, run),
            selector,
        });
    }
    Ok(found)
}

async fn exists(service: &CheckedService, selector: &str) -> Result<bool, EvalError> {
    let harness = service
        .connect_conversation(selector.to_owned())
        .await
        .map_err(EvalError::Harness)?;
    let exists = harness.space_exists().await;
    if let Err(error) = harness.close().await {
        tracing::debug!(%error, "read target probe close failed");
    }
    exists.map_err(|error| {
        EvalError::Pipeline(format!(
            "read target: checking space '{selector}' failed: {error}"
        ))
    })
}
