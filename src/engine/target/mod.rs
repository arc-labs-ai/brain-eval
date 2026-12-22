//! Where a run's conversations live: one [`SpaceSource`] per target kind.
//!
//! Every target reaches its spaces through the service delegation, acting
//! as a per-conversation selector in the run namespace. The strategies
//! differ in how a selector is found and whether the run creates the space:
//!
//! | Target     | Selector                                   | Creates | Writes |
//! |------------|--------------------------------------------|---------|--------|
//! | `fresh`    | minted per conversation, or the dashboard space id | yes | yes |
//! | `existing` | the space id the gateway verifies the space key for | no | when ingest is set |
//! | `recorded` | the one space earlier runs recorded and Brain still holds | no | no |
//! | `replay`   | the space a manifest recorded for the same corpus | no | no |

mod existing;
mod fresh;
mod recorded;
mod release;
mod replay;

use std::future::Future;
use std::num::NonZeroUsize;
use std::path::PathBuf;

use crate::bench::core::benchmark::EvalError;
use crate::bench::space_manifest::CorpusFingerprint;
use crate::client::gateway::GatewaySpaces;
use crate::client::harness::CheckedService;
use crate::client::Secret;
use crate::config::{ConfigError, RunConfig};
use crate::domain::{IngestScope, KeyEnv, RunTarget};
use crate::run::{Journal, RunId, SpaceJournal};

pub use existing::ExistingSource;
pub use fresh::{product_namespace, space_slug, CorpusRecorder, FreshSource};
pub use recorded::{held_memories, recorded_spaces, space_exists, RecordedSource, RecordedSpace};
pub use release::{release_spaces, CreatedSpace, CreatedSpaces, DeleteRetry, SpaceRelease};
pub use replay::ReplaySource;

/// How one conversation reaches its space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpacePlan {
    /// A space that already exists, addressed by its selector.
    Ready(String),
    /// A space the delegation creates before the first write.
    Create(String),
    /// A dashboard space the gateway creates, named by its slug.
    Product(String),
}

impl SpacePlan {
    /// Open a plan that needs no gateway: a ready or delegated-create space.
    ///
    /// # Errors
    /// Refuses a dashboard plan, which only its fresh source can open.
    pub fn open_delegated(self) -> Result<OpenedSpace, EvalError> {
        match self {
            Self::Ready(selector) => Ok(OpenedSpace::new(selector, false)),
            Self::Create(selector) => Ok(OpenedSpace {
                created: Some(CreatedSpace::Delegated {
                    selector: selector.clone(),
                }),
                selector,
                create: true,
            }),
            Self::Product(slug) => Err(EvalError::Pipeline(format!(
                "dashboard space {slug} has no gateway provisioner"
            ))),
        }
    }
}

/// A conversation's space once the target opened it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenedSpace {
    selector: String,
    create: bool,
    created: Option<CreatedSpace>,
}

impl OpenedSpace {
    fn new(selector: String, create: bool) -> Self {
        Self {
            selector,
            create,
            created: None,
        }
    }

    /// The space this run created, when it created this one.
    #[must_use]
    pub fn created(&self) -> Option<&CreatedSpace> {
        self.created.as_ref()
    }

    /// The delegated selector.
    #[must_use]
    pub fn selector(&self) -> &str {
        &self.selector
    }

    /// Whether the delegation must create the space before the first write.
    #[must_use]
    pub const fn creates(&self) -> bool {
        self.create
    }
}

/// What a source needs to know about the pass it prepares.
pub struct PassScope<'a> {
    service: &'a CheckedService,
    benchmark: &'a str,
    run: RunId,
    pass: NonZeroUsize,
    corpus: &'a CorpusFingerprint,
    endpoint: &'a str,
    journal: Option<&'a Journal>,
}

impl<'a> PassScope<'a> {
    /// The pass `pass` of run `run` of `benchmark` over `corpus`, served by
    /// `service` at `endpoint`; `journal` is the durable run folder.
    #[must_use]
    pub const fn new(
        service: &'a CheckedService,
        benchmark: &'a str,
        run: RunId,
        pass: NonZeroUsize,
        corpus: &'a CorpusFingerprint,
        endpoint: &'a str,
        journal: Option<&'a Journal>,
    ) -> Self {
        Self {
            service,
            benchmark,
            run,
            pass,
            corpus,
            endpoint,
            journal,
        }
    }
}

/// Each selected conversation's space plan, in conversation order, and the
/// report caveats the target implies.
#[derive(Debug, Default)]
pub struct PreparedSpaces {
    spaces: Vec<(String, SpacePlan)>,
    caveats: Vec<String>,
    /// Current memories the target held before ingest, when it is a space
    /// the run did not create.
    held: Option<u64>,
}

impl PreparedSpaces {
    /// The conversation → plan pairs.
    #[must_use]
    pub fn spaces(&self) -> &[(String, SpacePlan)] {
        &self.spaces
    }

    /// Caveats the report must carry.
    #[must_use]
    pub fn caveats(&self) -> &[String] {
        &self.caveats
    }

    /// The current memories a space the run did not create held before
    /// ingest; `None` for spaces this corpus filled.
    #[must_use]
    pub const fn held(&self) -> Option<u64> {
        self.held
    }

    /// The pairs and the caveats.
    #[must_use]
    pub fn into_parts(self) -> (Vec<(String, SpacePlan)>, Vec<String>) {
        (self.spaces, self.caveats)
    }
}

/// How a run finds, verifies and opens its conversations' spaces.
pub trait SpaceSource {
    /// What is ingested before scoring; `None` when the target only reads.
    fn ingest(&self) -> Option<IngestScope>;

    /// Verify the target and plan each conversation's space, before any
    /// conversation is written or read.
    fn prepare(
        &self,
        scope: &PassScope<'_>,
        conversations: &[&str],
    ) -> impl Future<Output = Result<PreparedSpaces, EvalError>> + Send;

    /// Open one conversation's planned space; `journal` makes a created
    /// space survive a resume.
    fn open(
        &self,
        plan: SpacePlan,
        journal: Option<&SpaceJournal>,
    ) -> impl Future<Output = Result<OpenedSpace, EvalError>> + Send {
        let _ = journal;
        async move { plan.open_delegated() }
    }
}

/// The run's one space source, chosen by its target.
#[derive(Clone)]
pub enum TargetSource {
    /// Spaces the run creates.
    Fresh(FreshSource),
    /// One existing space.
    Existing(ExistingSource),
    /// Spaces earlier runs recorded.
    Recorded(RecordedSource),
    /// Spaces a manifest names.
    Replay(ReplaySource),
}

impl TargetSource {
    /// The source of `config`'s target, with its credentials bound.
    ///
    /// # Errors
    /// Refuses an unbound credential variable and a gateway client that
    /// cannot be built.
    pub fn from_config(config: &RunConfig) -> Result<Self, ConfigError> {
        Ok(match config.target() {
            RunTarget::Fresh(fresh) => {
                Self::Fresh(FreshSource::new(fresh, product_namespace(config)?))
            }
            RunTarget::Existing(existing) => {
                let key = bound_secret(config, "target.space_key_env", existing.key())?;
                let gateway =
                    GatewaySpaces::new(config.connection().gateway_url().as_url().clone())
                        .map_err(|error| {
                            ConfigError::new("brain.gateway_url", error.to_string())
                        })?;
                Self::Existing(ExistingSource::new(existing, key.clone(), gateway))
            }
            RunTarget::Recorded(recorded) => Self::Recorded(RecordedSource::new(recorded)),
            RunTarget::Replay(replay) => Self::Replay(ReplaySource::new(replay)),
        })
    }

    /// The source of a pass that ingests this corpus and records it at
    /// `manifest`; `None` unless the run creates its spaces.
    #[must_use]
    pub fn recording(&self, manifest: PathBuf) -> Option<Self> {
        match self {
            Self::Fresh(source) => Some(Self::Fresh(source.recording(manifest))),
            Self::Existing(_) | Self::Recorded(_) | Self::Replay(_) => None,
        }
    }

    /// The source of a pass that reads the corpus recorded at `manifest`.
    #[must_use]
    pub const fn replaying(manifest: PathBuf) -> Self {
        Self::Replay(ReplaySource::at(manifest))
    }

    /// The recorder of a fresh corpus recorded for later runs.
    ///
    /// # Errors
    /// Refuses a corpus namespace a delegated manifest cannot hold.
    pub fn recorder(&self, scope: &PassScope<'_>) -> Result<Option<CorpusRecorder>, EvalError> {
        match self {
            Self::Fresh(source) => source.recorder(scope),
            Self::Existing(_) | Self::Recorded(_) | Self::Replay(_) => Ok(None),
        }
    }

    /// Whether the spaces hold memories this corpus did not write: their
    /// settlement status is a data-quality note, not a barrier.
    #[must_use]
    pub const fn reads_foreign_spaces(&self) -> bool {
        matches!(self, Self::Existing(_) | Self::Recorded(_))
    }
}

impl SpaceSource for TargetSource {
    fn ingest(&self) -> Option<IngestScope> {
        match self {
            Self::Fresh(source) => source.ingest(),
            Self::Existing(source) => source.ingest(),
            Self::Recorded(source) => source.ingest(),
            Self::Replay(source) => source.ingest(),
        }
    }

    async fn prepare(
        &self,
        scope: &PassScope<'_>,
        conversations: &[&str],
    ) -> Result<PreparedSpaces, EvalError> {
        match self {
            Self::Fresh(source) => source.prepare(scope, conversations).await,
            Self::Existing(source) => source.prepare(scope, conversations).await,
            Self::Recorded(source) => source.prepare(scope, conversations).await,
            Self::Replay(source) => source.prepare(scope, conversations).await,
        }
    }

    async fn open(
        &self,
        plan: SpacePlan,
        journal: Option<&SpaceJournal>,
    ) -> Result<OpenedSpace, EvalError> {
        match self {
            Self::Fresh(source) => source.open(plan, journal).await,
            Self::Existing(source) => source.open(plan, journal).await,
            Self::Recorded(source) => source.open(plan, journal).await,
            Self::Replay(source) => source.open(plan, journal).await,
        }
    }
}

/// The credential bound to `name`, refused as `setting` when unbound.
fn bound_secret<'c>(
    config: &'c RunConfig,
    setting: &str,
    name: &KeyEnv,
) -> Result<&'c Secret, ConfigError> {
    config
        .secret(name)
        .ok_or_else(|| ConfigError::new(setting, "references an unbound credential variable"))
}
