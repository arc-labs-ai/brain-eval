//! The write side of a pass: every conversation's ingest is accounted for
//! as it finishes, and a conversation that wrote goes on to settlement.

use super::{CorpusLedger, IngestOutcome, Ingested};
use crate::bench::core::benchmark::EvalError;
use crate::bench::report::run_report::QuestionRecord;
use crate::bench::space_manifest::ConversationIngest;
use crate::client::drain::{merge_declared_stages, DeclaredStageLedger};

/// What the pass's ingests wrote, over every conversation: the write-side
/// evidence of the run report and the rows of questions whose conversation
/// failed before it could be read.
pub struct WriteLedger {
    /// What the writes declared outstanding at ENCODE and how much of it the
    /// completion stream reported.
    pub declared_stages: Option<DeclaredStageLedger>,
    /// Whether any conversation wrote; a read-only pass has no write-side
    /// health to scrape.
    pub ingested_any: bool,
    /// Conversations whose ingest failed.
    pub failed_conversations: usize,
    /// The first ingest failure's cause.
    pub failure_cause: Option<String>,
    /// Whether every writing conversation observed its lifecycle stream.
    pub lifecycle_observed: Option<bool>,
    /// The server version the first connection reported.
    pub server_version: Option<String>,
    /// Rows of questions whose conversation failed before reading.
    pub failed_records: Vec<QuestionRecord>,
}

impl WriteLedger {
    /// An empty ledger.
    pub fn new() -> Self {
        Self {
            declared_stages: Some(DeclaredStageLedger::default()),
            ingested_any: false,
            failed_conversations: 0,
            failure_cause: None,
            lifecycle_observed: None,
            server_version: None,
            failed_records: Vec::new(),
        }
    }

    /// Account for one conversation's ingest; the conversation goes on to
    /// settlement unless it failed.
    ///
    /// # Errors
    /// The ingest's own error, and a corpus record that refuses the space.
    pub fn admit<'run>(
        &mut self,
        outcome: Result<IngestOutcome<'run>, EvalError>,
        corpus: &mut CorpusLedger,
        read_only: bool,
    ) -> Result<Option<Ingested<'run>>, EvalError> {
        let (conv_key, idxs, access, mut cw, failure, server_version, failed_records, settlement) =
            outcome?.into_parts();
        if !read_only && cw.attempted() > 0 {
            self.lifecycle_observed =
                Some(self.lifecycle_observed.unwrap_or(true) && cw.stage_events_subscribed());
        }
        if self.server_version.is_none() {
            self.server_version = server_version;
        }
        // A space id is recorded BEFORE the first write, so on its own it
        // says only "a space was minted for this key": a conversation whose
        // writes all failed leaves exactly the same manifest entry as one
        // that stored every turn. Record what the ingest achieved next to
        // it, so a later read-only run can tell the two apart.
        if !read_only {
            corpus.record_written(
                &conv_key,
                access.as_ref(),
                ConversationIngest {
                    attempted: cw.attempted(),
                    stored: cw.stored(),
                    failed: cw.ingest_failed() || failure.is_some(),
                },
            )?;
        }
        self.declared_stages =
            merge_declared_stages(self.declared_stages.take(), cw.take_declared_stages());
        match (access, failure) {
            (Some(access), None) => {
                if !read_only {
                    self.ingested_any = true;
                }
                Ok(Some(Ingested::new(
                    conv_key,
                    idxs,
                    access,
                    cw,
                    settlement.expect("accepted ingest owns its settlement permit"),
                )))
            }
            (_, failure) => {
                if !read_only {
                    self.failed_conversations += 1;
                    if self.failure_cause.is_none() {
                        self.failure_cause = failure;
                    }
                }
                self.failed_records.extend(failed_records);
                Ok(None)
            }
        }
    }
}
