//! The conversation → space record of a corpus the pass records for later
//! runs, published once the corpus is written.

use std::path::PathBuf;

use crate::bench::core::benchmark::EvalError;
use crate::bench::space_manifest::{ConversationIngest, SpaceManifest};
use crate::client::drain::DrainBarrierStats;
use crate::engine::access::ConversationAccess;
use crate::engine::manifest_publication::ManifestPublisher;
use crate::engine::provision::save_space_manifest;
use crate::engine::target::CorpusRecorder;

/// Where a recorded corpus's spaces are written down, if it is recorded.
pub enum CorpusLedger {
    /// The corpus is not recorded.
    Unrecorded,
    /// Admin-minted spaces, recorded by space id at `path`.
    Direct {
        /// The manifest being filled.
        manifest: Box<SpaceManifest>,
        /// Where it is published.
        path: PathBuf,
    },
    /// Delegated spaces, recorded by selector.
    Delegated(Box<CorpusRecorder>),
}

impl CorpusLedger {
    /// Record the admin-minted space of a conversation.
    pub fn record_minted(&mut self, conversation: &str, space: [u8; 16]) {
        if let Self::Direct { manifest, .. } = self {
            manifest.record(conversation, space);
        }
    }

    /// Record the space a conversation was written under, then what its
    /// ingest achieved. A conversation with no recorded space (its key mint
    /// or provisioning failed) records no ingest.
    ///
    /// # Errors
    /// Refuses a blank selector.
    pub fn record_written(
        &mut self,
        conversation: &str,
        access: Option<&ConversationAccess<'_>>,
        ingest: ConversationIngest,
    ) -> Result<(), EvalError> {
        match self {
            Self::Unrecorded => {}
            Self::Direct { manifest, .. } => {
                if manifest.space_for(conversation).is_some() {
                    manifest.record_ingest(conversation, ingest);
                }
            }
            Self::Delegated(recorder) => {
                if let Some(ConversationAccess::Delegated { selector, .. }) = access {
                    recorder.record_space(conversation, selector.clone())?;
                }
                if recorder.holds(conversation) {
                    recorder.record_ingest(conversation, ingest);
                }
            }
        }
        Ok(())
    }

    /// Record the drain verdict of the write phase.
    pub fn record_drain(&mut self, drain: Option<&DrainBarrierStats>) {
        let Some(drain) = drain else {
            return;
        };
        match self {
            Self::Unrecorded => {}
            Self::Direct { manifest, .. } => manifest.record_drain(drain.clone()),
            Self::Delegated(recorder) => recorder.record_drain(drain.clone()),
        }
    }

    /// Publish the record durably.
    ///
    /// # Errors
    /// Refuses a busy publisher and a filesystem failure.
    pub async fn publish(self, publisher: &ManifestPublisher) -> Result<(), EvalError> {
        match self {
            Self::Unrecorded => {}
            Self::Direct { manifest, path } => {
                let receipt = save_space_manifest(publisher, *manifest, path).await?;
                println!(
                    "eval: wrote {} spaces to {} (reuse with BRAIN_EVAL_READ_ONLY_SPACES={})",
                    receipt.spaces(),
                    receipt.path().display(),
                    receipt.path().display()
                );
            }
            Self::Delegated(recorder) => {
                recorder.publish(publisher).await?;
            }
        }
        Ok(())
    }
}
