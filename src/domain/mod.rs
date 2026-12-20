//! The run's domain: what it targets, which questions it selects, how it
//! scores them — pure values whose constructors refuse illegal combinations.
//! No I/O and no environment access.

mod names;
mod scoring;
mod selection;
mod target;

pub use names::{KeyEnv, ManifestPath, NameError, Namespace, SpaceName};
pub use selection::{Answerability, ConversationId, Selection, SelectionError};
pub use target::{
    ExistingSpace, FreshCorpus, IngestScope, Provisioning, RecordedCorpus, ReplayCorpus, RunTarget,
    SpaceRef, TargetError, TurnCap,
};
