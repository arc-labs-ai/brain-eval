//! A provisioned pass: the target verified, every selected conversation
//! given the space it writes or reads, the corpus ledger opened, and the
//! live progress started.
//!
//! Delegated runs take their spaces from the run's [`SpaceSource`]; a
//! dashboard space is created, and a fresh space is created, only when the
//! conversation is first written. Admin-minted runs mint one key per space
//! here.

use std::net::SocketAddr;

use super::direct::{direct_conversations, direct_corpus};
use super::{assembly_refused, CorpusLedger, PassRun, Planned, RunPass};
use crate::bench::config::EvalArm;
use crate::bench::core::benchmark::EvalError;
use crate::bench::report::shape::BenchmarkMeta;
use crate::bench::space_manifest::{CorpusFingerprint, SpaceManifest};
use crate::client::harness::CheckedService;
use crate::engine::access::{ConversationAccess, RunAccess};
use crate::engine::ingest::capped_writes;
use crate::engine::progress::LiveProgress;
use crate::engine::target::{PassScope, SpacePlan, SpaceSource, TargetSource};
use crate::run::{Event, Phase, RunId};

/// How one conversation reaches its space, before the space is opened.
pub enum PlannedSpace<'run> {
    /// An admin-minted key, or why the conversation has none.
    Direct(Result<ConversationAccess<'run>, &'static str>),
    /// The target's plan, opened through the service delegation.
    Target {
        /// The checked service delegation.
        service: &'run CheckedService,
        /// The space the target planned.
        plan: SpacePlan,
    },
}

/// One selected conversation and its planned space.
pub struct ConversationPlan<'run> {
    /// The conversation key.
    pub conv_key: String,
    /// Indexes of its questions in the prepared section.
    pub idxs: Vec<usize>,
    /// How it reaches its space.
    pub space: PlannedSpace<'run>,
}

/// The pass with every conversation's space chosen.
pub struct Provisioned<'run> {
    /// The report metadata, now carrying the target's caveats.
    pub meta: BenchmarkMeta,
    /// The selected conversations, in conversation order.
    pub conversations: Vec<ConversationPlan<'run>>,
    /// The record of a recorded corpus.
    pub ledger: CorpusLedger,
    /// Whether the pass reads spaces without writing them.
    pub read_only: bool,
    /// Whether the spaces hold memories this corpus did not write.
    pub foreign_spaces: bool,
    /// The live progress files.
    pub progress: LiveProgress,
    /// The arm whose rows the live progress follows.
    pub progress_arm: Option<EvalArm>,
    /// Whether every read captures the full stage trace.
    pub full_trace: bool,
    /// The admin-minted run's drain metrics listener.
    pub drain_metrics_addr: Option<SocketAddr>,
}

/// What the target resolved: the spaces, whether they are only read, and
/// the ledger a recorded corpus fills.
pub struct TargetSpaces<'run> {
    /// The planned conversations; empty until an admin-minted run mints.
    pub conversations: Vec<ConversationPlan<'run>>,
    /// Whether the pass reads spaces without writing them.
    pub read_only: bool,
    /// Whether the spaces hold memories this corpus did not write.
    pub foreign_spaces: bool,
    /// The record of a recorded corpus.
    pub ledger: CorpusLedger,
    /// The admin-minted run's reused manifest.
    pub reused: Option<SpaceManifest>,
    /// Current memories a space the run did not create held before ingest.
    pub held: Option<u64>,
}

impl<'run> RunPass<'run, Planned> {
    /// Verify the target, choose each conversation's space and start the
    /// live progress.
    ///
    /// # Errors
    /// Refuses a target that cannot be verified, a manifest that does not
    /// answer this corpus, and admin-plane key minting that fails.
    pub async fn provision(self) -> Result<RunPass<'run, Provisioned<'run>>, EvalError> {
        let Self { run, state } = self;
        let (mut meta, corpus) = state.into_parts();
        let runner = run.runner();
        let (spaces, caveats) = match &runner.access {
            RunAccess::Direct => direct_corpus(&run, corpus).await?,
            RunAccess::Delegated {
                service, target, ..
            } => target_spaces(&run, service, target.as_ref(), &corpus).await?,
        };
        if !caveats.is_empty() {
            meta = meta
                .with_corpus_caveats(caveats)
                .map_err(assembly_refused)?;
        }
        if let Some(held) = spaces.held {
            meta = meta
                .with_preexisting_memories(held)
                .map_err(assembly_refused)?;
        }
        let TargetSpaces {
            mut conversations,
            read_only,
            foreign_spaces,
            mut ledger,
            reused,
            held: _,
        } = spaces;
        let config = &runner.config;
        let instances = run.dataset().instances();
        runner.phase(Phase::Provisioning).await?;
        if let Some(journal) = &runner.journal {
            for (name, indexes) in run.dataset().groups() {
                let writes = if read_only {
                    0
                } else {
                    capped_writes(&instances[indexes[0]].sessions, runner.access.turn_cap())
                };
                let questions = if config.verify_memory_list {
                    0
                } else {
                    indexes.len()
                };
                journal
                    .space(run.pass(), name)
                    .record(|space| Event::SpaceSelected {
                        space,
                        questions,
                        writes,
                    })
                    .await?;
            }
        }
        let progress_arm = config
            .arms
            .iter()
            .copied()
            .find(|&arm| arm == EvalArm::Measured)
            .or_else(|| config.arms.first().copied());
        let progress = LiveProgress::start_redacted(
            &config.output_dir,
            &meta,
            (run.pass().get(), run.repetitions()),
            read_only,
            config.verify_memory_list,
            (progress_arm, runner.redactor()),
            instances
                .iter()
                .map(|instance| instance.question_id.clone())
                .collect(),
        )
        .await;
        let delegated = runner.access.delegated();
        let full_trace = if delegated {
            config.full_trace()
        } else {
            full_trace_enabled()
        };
        let drain_metrics_addr = (!delegated).then(|| config.drain_metrics());
        if !delegated {
            conversations = direct_conversations(&run, reused.as_ref(), &mut ledger).await?;
        }
        Ok(RunPass {
            run,
            state: Provisioned {
                meta,
                conversations,
                ledger,
                read_only,
                foreign_spaces,
                progress,
                progress_arm,
                full_trace,
                drain_metrics_addr,
            },
        })
    }
}

/// The delegated target's spaces and caveats.
async fn target_spaces<'run>(
    run: &PassRun<'run>,
    service: &'run CheckedService,
    target: &TargetSource,
    corpus: &CorpusFingerprint,
) -> Result<(TargetSpaces<'run>, Vec<String>), EvalError> {
    let runner = run.runner();
    let journal = runner.journal.as_ref();
    let run_id = match journal {
        Some(journal) => journal.run_id(),
        None => uuid::Uuid::now_v7()
            .to_string()
            .parse::<RunId>()
            .map_err(EvalError::Io)?,
    };
    let endpoint = runner.config.endpoint.to_string();
    let scope = PassScope::new(
        service,
        run.benchmark().id(),
        run_id,
        run.pass(),
        corpus,
        &endpoint,
        journal,
    );
    let groups = run.dataset().groups();
    let keys = groups.keys().map(String::as_str).collect::<Vec<_>>();
    let ledger = target
        .recorder(&scope)?
        .map_or(CorpusLedger::Unrecorded, |recorder| {
            CorpusLedger::Delegated(Box::new(recorder))
        });
    let prepared = target.prepare(&scope, &keys).await?;
    let held = prepared.held();
    let (spaces, caveats) = prepared.into_parts();
    let conversations = spaces
        .into_iter()
        .map(|(conv_key, plan)| {
            let idxs = groups.get(&conv_key).cloned().ok_or_else(|| {
                EvalError::Pipeline(format!("target planned unselected conversation {conv_key}"))
            })?;
            Ok(ConversationPlan {
                conv_key,
                idxs,
                space: PlannedSpace::Target { service, plan },
            })
        })
        .collect::<Result<Vec<_>, EvalError>>()?;
    if target.ingest().is_none() {
        println!(
            "eval: read-only — reading {} existing spaces (no ingest)",
            conversations.len()
        );
    }
    let redactor = runner.redactor();
    for caveat in &caveats {
        println!("eval: corpus caveat — {}", redactor.text(caveat));
    }
    let spaces = TargetSpaces {
        conversations,
        read_only: target.ingest().is_none(),
        foreign_spaces: target.reads_foreign_spaces(),
        ledger,
        reused: None,
        held,
    };
    Ok((spaces, caveats))
}

/// Whether full-trace stage capture is enabled. An affirmative value opts in;
/// falsey values retain the existing opt-out spelling.
fn full_trace_enabled() -> bool {
    match std::env::var("BRAIN_EVAL_FULL_TRACE") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}
