//! A replayed corpus: the spaces a recorded manifest names, read and never
//! written.
//!
//! The manifest is reusable only while its corpus fingerprint answers this
//! run's corpus, and it must name a delegated selector for every selected
//! conversation. What the recording run observed about its own ingest
//! reaches this run's report only as the manifest's reuse caveats.

use crate::bench::core::benchmark::EvalError;
use std::path::PathBuf;

use crate::domain::{IngestScope, ReplayCorpus};
use crate::engine::provision::load_delegated_manifest;

use super::{PassScope, PreparedSpaces, SpacePlan, SpaceSource};

/// Spaces a manifest names.
#[derive(Clone)]
pub struct ReplaySource {
    manifest: PathBuf,
}

impl ReplaySource {
    /// The source of `corpus`.
    #[must_use]
    pub fn new(corpus: &ReplayCorpus) -> Self {
        Self::at(corpus.manifest().as_path().to_owned())
    }

    /// The spaces the manifest at `manifest` names.
    #[must_use]
    pub const fn at(manifest: PathBuf) -> Self {
        Self { manifest }
    }
}

impl SpaceSource for ReplaySource {
    fn ingest(&self) -> Option<IngestScope> {
        None
    }

    async fn prepare(
        &self,
        scope: &PassScope<'_>,
        conversations: &[&str],
    ) -> Result<PreparedSpaces, EvalError> {
        let manifest = load_delegated_manifest(self.manifest.clone(), scope.corpus.clone()).await?;
        let mut spaces = Vec::with_capacity(conversations.len());
        for conversation in conversations {
            let selector = manifest.selector_for(conversation).ok_or_else(|| {
                EvalError::Pipeline(format!(
                    "replay manifest has no selector for conversation '{conversation}'"
                ))
            })?;
            spaces.push((
                (*conversation).to_owned(),
                SpacePlan::Ready(selector.to_owned()),
            ));
        }
        Ok(PreparedSpaces {
            spaces,
            caveats: manifest.reuse_caveats(),
            held: None,
        })
    }
}
