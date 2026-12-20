//! The conversation → space record of a corpus the pass records for later
//! runs, published once the corpus is written.

use crate::bench::core::benchmark::EvalError;
use crate::bench::space_manifest::ConversationIngest;
use crate::client::drain::DrainBarrierStats;
use crate::engine::access::ConversationAccess;
use crate::engine::manifest_publication::ManifestPublisher;
use crate::engine::target::CorpusRecorder;

/// Where a recorded corpus's spaces are written down, if it is recorded.
pub enum CorpusLedger {
    /// The corpus is not recorded.
    Unrecorded,
    /// The spaces, recorded by selector.
    Recorded(Box<CorpusRecorder>),
}

impl CorpusLedger {
    /// Record the space a conversation was written under, then what its
    /// ingest achieved. A conversation with no recorded space (its
    /// provisioning failed) records no ingest.
    ///
    /// # Errors
    /// Refuses a blank selector.
    pub fn record_written(
        &mut self,
        conversation: &str,
        access: Option<&ConversationAccess<'_>>,
        ingest: ConversationIngest,
    ) -> Result<(), EvalError> {
        if let Self::Recorded(recorder) = self {
            if let Some(access) = access {
                recorder.record_space(conversation, access.selector().to_owned())?;
            }
            if recorder.holds(conversation) {
                recorder.record_ingest(conversation, ingest);
            }
        }
        Ok(())
    }

    /// Record the drain verdict of the write phase.
    pub fn record_drain(&mut self, drain: Option<&DrainBarrierStats>) {
        if let (Self::Recorded(recorder), Some(drain)) = (self, drain) {
            recorder.record_drain(drain.clone());
        }
    }

    /// Publish the record durably.
    ///
    /// # Errors
    /// Refuses a busy publisher and a filesystem failure.
    pub async fn publish(self, publisher: &ManifestPublisher) -> Result<(), EvalError> {
        if let Self::Recorded(recorder) = self {
            recorder.publish(publisher).await?;
        }
        Ok(())
    }
}
