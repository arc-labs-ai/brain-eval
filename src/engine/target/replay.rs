//! A replayed corpus: the spaces a recorded manifest names, read and never
//! written.
//!
//! The manifest is reusable only while its corpus fingerprint answers this
//! run's corpus, and it must name a delegated selector for every selected
//! conversation. What the recording run observed about its own ingest
//! reaches this run's report only as the manifest's reuse caveats.

use crate::bench::core::benchmark::EvalError;
use crate::bench::runner::load_delegated_manifest;
use crate::domain::{IngestScope, ManifestPath, ReplayCorpus};

use super::{PassScope, PreparedSpaces, SpacePlan, SpaceSource};

/// Spaces a manifest names.
pub struct ReplaySource {
    manifest: ManifestPath,
}

impl ReplaySource {
    /// The source of `corpus`.
    #[must_use]
    pub fn new(corpus: &ReplayCorpus) -> Self {
        Self {
            manifest: corpus.manifest().clone(),
        }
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
        let manifest =
            load_delegated_manifest(self.manifest.as_path().to_owned(), scope.corpus.clone())
                .await?;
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
        })
    }
}
