//! What a run reads and writes: a fresh corpus, an existing space, the spaces
//! earlier runs recorded, or a recorded manifest — one per run.

use std::fmt;
use std::num::NonZeroUsize;
use std::str::FromStr;

use super::count::canonical_count;
use super::names::{KeyEnv, ManifestPath, NameError, Namespace, SpaceName};
use super::selection::{Answerability, Selection};

/// Why a target or ingest scope was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TargetError {
    /// A space reference is not `<namespace>/<space>`.
    #[error("requires <namespace>/<space>")]
    SpaceRef,
    /// A part of the target is not a valid name.
    #[error("{0}")]
    Name(NameError),
    /// The target names a namespace other than the run's.
    #[error("names a namespace other than the run namespace")]
    OtherNamespace,
    /// An existing space is written and read for exactly one conversation.
    #[error("an existing space requires exactly one conversation selected")]
    ExistingWithoutConversation,
    /// A turn cap is not `all` or `turns:<N>` with N ≥ 1 in canonical decimal.
    #[error("requires all or turns:<N> with N at least 1, written without sign or leading zero")]
    TurnCap,
    /// A turn cap scores questions its turns cannot answer unless the
    /// selection keeps only answerable ones.
    #[error("turns:<N> requires scoring only the questions the ingested turns answer")]
    TurnCapScoresAll,
    /// Answerability is judged against the turns this run ingests.
    #[error("answerable questions require a target this run ingests into")]
    AnswerableWithoutIngest,
    /// Only a fresh target creates spaces to keep.
    #[error("requires a fresh target")]
    KeepWithoutFresh,
}

impl TargetError {
    /// The setting the refusal is reported against.
    #[must_use]
    pub const fn setting(&self) -> &'static str {
        match self {
            Self::SpaceRef
            | Self::Name(_)
            | Self::OtherNamespace
            | Self::ExistingWithoutConversation => "target",
            Self::TurnCap | Self::TurnCapScoresAll => "ingest",
            Self::AnswerableWithoutIngest => "select.answerable",
            Self::KeepWithoutFresh => "target.keep_space",
        }
    }
}

impl From<NameError> for TargetError {
    fn from(error: NameError) -> Self {
        Self::Name(error)
    }
}

/// How a fresh run obtains its spaces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Provisioning {
    /// The service delegation creates one space per conversation.
    Service,
    /// The dashboard gateway creates them in a product namespace authorised
    /// by the namespace key.
    Dashboard {
        /// Variable holding the product namespace key.
        namespace_key: KeyEnv,
    },
}

/// A space named by namespace and space, written `<namespace>/<space>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceRef {
    namespace: Namespace,
    space: SpaceName,
}

impl SpaceRef {
    /// The namespace holding the space.
    #[must_use]
    pub fn namespace(&self) -> &Namespace {
        &self.namespace
    }

    /// The space.
    #[must_use]
    pub fn space(&self) -> &SpaceName {
        &self.space
    }
}

impl FromStr for SpaceRef {
    type Err = TargetError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let (namespace, space) = text.split_once('/').ok_or(TargetError::SpaceRef)?;
        Ok(Self {
            namespace: namespace.parse()?,
            space: space.parse()?,
        })
    }
}

impl fmt::Display for SpaceRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.namespace, self.space)
    }
}

/// How many turns of each selected conversation are ingested.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TurnCap {
    /// Every encode-eligible turn.
    #[default]
    All,
    /// The first N encode-eligible turns, in source order.
    First(NonZeroUsize),
}

impl FromStr for TurnCap {
    type Err = TargetError;

    /// Accepts `all` or `turns:<N>` with N a positive count in canonical
    /// decimal (no sign, no leading zero).
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        if text == "all" {
            return Ok(Self::All);
        }
        text.strip_prefix("turns:")
            .and_then(canonical_count)
            .map(Self::First)
            .ok_or(TargetError::TurnCap)
    }
}

impl fmt::Display for TurnCap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::All => f.write_str("all"),
            Self::First(count) => write!(f, "turns:{count}"),
        }
    }
}

/// What a run ingests into its target. The conversations come from the
/// run's [`Selection`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IngestScope {
    turns: TurnCap,
}

impl IngestScope {
    /// Ingest the selected conversations up to `turns`.
    #[must_use]
    pub const fn new(turns: TurnCap) -> Self {
        Self { turns }
    }

    /// The turn cap.
    #[must_use]
    pub const fn turns(&self) -> TurnCap {
        self.turns
    }

    fn admits(self, selection: &Selection) -> Result<Self, TargetError> {
        if matches!(self.turns, TurnCap::First(_))
            && selection.answerable() != Answerability::FromIngested
        {
            return Err(TargetError::TurnCapScoresAll);
        }
        Ok(self)
    }
}

/// A corpus this run builds in spaces it creates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FreshCorpus {
    provisioning: Provisioning,
    record: Option<ManifestPath>,
    ingest: IngestScope,
    keep_spaces: bool,
}

impl FreshCorpus {
    /// How the spaces are created.
    #[must_use]
    pub fn provisioning(&self) -> &Provisioning {
        &self.provisioning
    }

    /// Where the conversation → space map is recorded for later runs.
    #[must_use]
    pub fn record(&self) -> Option<&ManifestPath> {
        self.record.as_ref()
    }

    /// What is ingested.
    #[must_use]
    pub fn ingest(&self) -> IngestScope {
        self.ingest
    }

    /// Whether the run deletes the spaces it created once it ends. A
    /// recorded corpus is kept for the runs that read it, and the operator
    /// can keep any corpus for inspection.
    #[must_use]
    pub fn deletes_spaces(&self) -> bool {
        !self.keep_spaces && self.record.is_none()
    }
}

/// A space that already exists, authorised by its own space key. It may hold
/// memories from before the run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExistingSpace {
    space: SpaceRef,
    key: KeyEnv,
    ingest: Option<IngestScope>,
}

impl ExistingSpace {
    /// The space.
    #[must_use]
    pub fn space(&self) -> &SpaceRef {
        &self.space
    }

    /// Variable holding the space key.
    #[must_use]
    pub fn key(&self) -> &KeyEnv {
        &self.key
    }

    /// What is ingested before scoring; `None` scores the space as it is.
    #[must_use]
    pub fn ingest(&self) -> Option<IngestScope> {
        self.ingest
    }
}

/// The spaces earlier runs recorded for the selected conversations in the
/// run namespace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedCorpus {
    namespace: Namespace,
}

impl RecordedCorpus {
    /// The namespace the spaces were recorded in.
    #[must_use]
    pub fn namespace(&self) -> &Namespace {
        &self.namespace
    }
}

/// The spaces a recorded manifest names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayCorpus {
    manifest: ManifestPath,
}

impl ReplayCorpus {
    /// The manifest read.
    #[must_use]
    pub fn manifest(&self) -> &ManifestPath {
        &self.manifest
    }
}

/// The corpus a run reads, and whether and how it writes one first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunTarget {
    /// Ingest into spaces the run creates.
    Fresh(FreshCorpus),
    /// Optionally ingest into, then read, one existing space.
    Existing(ExistingSpace),
    /// Read the spaces earlier runs recorded; never writes.
    Recorded(RecordedCorpus),
    /// Read the spaces a manifest names; never writes.
    Replay(ReplayCorpus),
}

impl RunTarget {
    /// A fresh corpus.
    ///
    /// # Errors
    /// Refuses a turn cap unless the selection scores only answerable
    /// questions.
    pub fn fresh(
        provisioning: Provisioning,
        record: Option<ManifestPath>,
        ingest: IngestScope,
        selection: &Selection,
    ) -> Result<Self, TargetError> {
        Ok(Self::Fresh(FreshCorpus {
            provisioning,
            record,
            ingest: ingest.admits(selection)?,
            keep_spaces: false,
        }))
    }

    /// The same target, keeping the spaces a fresh corpus creates after the
    /// run ends when `keep` is set.
    ///
    /// # Errors
    /// Refuses keeping spaces for a target that creates none.
    pub fn keeping_spaces(self, keep: bool) -> Result<Self, TargetError> {
        match self {
            Self::Fresh(corpus) => Ok(Self::Fresh(FreshCorpus {
                keep_spaces: keep,
                ..corpus
            })),
            other if !keep => Ok(other),
            _ => Err(TargetError::KeepWithoutFresh),
        }
    }

    /// An existing space in the run namespace.
    ///
    /// # Errors
    /// Refuses a space in another namespace, a selection without exactly one
    /// conversation, a turn cap that would score unanswerable questions, and
    /// answerable-only scoring when nothing is ingested.
    pub fn existing(
        space: SpaceRef,
        key: KeyEnv,
        ingest: Option<IngestScope>,
        run_namespace: &Namespace,
        selection: &Selection,
    ) -> Result<Self, TargetError> {
        if space.namespace() != run_namespace {
            return Err(TargetError::OtherNamespace);
        }
        if selection.conversation().is_none() {
            return Err(TargetError::ExistingWithoutConversation);
        }
        let ingest = match ingest {
            Some(scope) => Some(scope.admits(selection)?),
            None => read_only(selection).map(|()| None)?,
        };
        Ok(Self::Existing(ExistingSpace { space, key, ingest }))
    }

    /// The spaces earlier runs recorded in the run namespace.
    ///
    /// # Errors
    /// Refuses another namespace and answerable-only scoring.
    pub fn recorded(
        namespace: Namespace,
        run_namespace: &Namespace,
        selection: &Selection,
    ) -> Result<Self, TargetError> {
        if &namespace != run_namespace {
            return Err(TargetError::OtherNamespace);
        }
        read_only(selection)?;
        Ok(Self::Recorded(RecordedCorpus { namespace }))
    }

    /// The spaces a manifest names.
    ///
    /// # Errors
    /// Refuses answerable-only scoring.
    pub fn replay(manifest: ManifestPath, selection: &Selection) -> Result<Self, TargetError> {
        read_only(selection)?;
        Ok(Self::Replay(ReplayCorpus { manifest }))
    }

    /// What the run ingests; `None` when it only reads.
    #[must_use]
    pub fn ingest(&self) -> Option<IngestScope> {
        match self {
            Self::Fresh(fresh) => Some(fresh.ingest),
            Self::Existing(existing) => existing.ingest,
            Self::Recorded(_) | Self::Replay(_) => None,
        }
    }

    /// Stable identifier recorded in plans and reports.
    #[must_use]
    pub const fn id(&self) -> &'static str {
        match self {
            Self::Fresh(_) => "fresh",
            Self::Existing(_) => "existing",
            Self::Recorded(_) => "recorded",
            Self::Replay(_) => "replay",
        }
    }
}

fn read_only(selection: &Selection) -> Result<(), TargetError> {
    match selection.answerable() {
        Answerability::Any => Ok(()),
        Answerability::FromIngested => Err(TargetError::AnswerableWithoutIngest),
    }
}

#[cfg(test)]
mod tests;
