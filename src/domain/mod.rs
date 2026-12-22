//! The run's domain: what it targets, which questions it selects, how it
//! scores them, how often and what it captures — pure values whose
//! constructors refuse illegal combinations. No I/O and no environment
//! access.

mod count;
mod methodology;
mod names;
mod provider;
mod question;
mod repetition;
mod scoring;
mod selection;
mod target;
mod trace;
mod url;

pub use methodology::{Methodology, ProfilePin, PromptPins};
pub use names::{KeyEnv, ManifestPath, NameError, Namespace, SpaceName};
pub use provider::{Dialect, Endpoint, ModelId, Provider, ProviderBaseUrl, ProviderSet, Role};
pub use question::QuestionType;
pub use repetition::{RepeatScope, Repetition, RepetitionError, Tolerance, MAX_REPETITIONS};
pub use scoring::{ListVerification, ModelChoice, Models, Scorers, ScoringError, ScoringMode};
pub use selection::{
    Answerability, ConversationId, IdSet, Limit, Selection, SelectionError, TypeSet, Window,
};
pub use target::{
    ExistingSpace, FreshCorpus, IngestScope, Provisioning, RecordedCorpus, ReplayCorpus, RunTarget,
    SpaceRef, TargetError, TurnCap,
};
pub use trace::{Trace, TraceError, TraceSet};
pub use url::{HttpUrl, HttpUrlError};
