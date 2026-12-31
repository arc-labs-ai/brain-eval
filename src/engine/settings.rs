//! What one pass of the engine reads from the run's configuration: the
//! connection, the selection, the read and scoring options, the repetition
//! policy and the corpus the pass ingests, records or replays.
//!
//! Built once from a [`RunConfig`]; a repeated run derives each pass's
//! settings from the run's, changing only the repetition count and the
//! corpus manifest.

use std::net::SocketAddr;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use brain_db_sdk::wire::types::{RecallTimeWindowWire, WantWire};

use crate::bench::config::{EvalArm, RepeatScope, ReporterKind};
use crate::bench::core::EvalInstance;
use crate::bench::datasets::Admission;
use crate::bench::space_manifest::{CorpusFingerprint, CorpusSelector};
use crate::config::{ConfigError, RunConfig};
use crate::domain::{self, Answerability, Limit, RunTarget, ScoringMode, Trace, TurnCap};
use crate::report::run_report::{RunMode, RunScope};
use crate::report::shape::DatasetBundle;

/// The corpus a pass writes or reads.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PassCorpus {
    /// New spaces, not recorded.
    Fresh,
    /// New spaces, recorded in the manifest at this path.
    Record(PathBuf),
    /// The spaces the manifest at this path recorded; nothing is written.
    Replay(PathBuf),
}

/// The settings of one pass.
#[derive(Debug, Clone)]
pub struct RunSettings {
    endpoint: SocketAddr,
    namespace: String,
    arms: Vec<EvalArm>,
    datasets_dir: Option<PathBuf>,
    output_dir: PathBuf,
    reporters: Vec<ReporterKind>,
    only_conversation: Option<String>,
    question_ids: Option<Vec<String>>,
    question_types: Option<Vec<String>>,
    offset: usize,
    max_questions: Option<usize>,
    turn_cap: TurnCap,
    answerable: Answerability,
    top_k: u32,
    question_time: bool,
    measured_recall_want: Option<WantWire>,
    retrieval_only: bool,
    list_only: bool,
    full_trace: bool,
    concurrency: usize,
    question_error_limit: Option<NonZeroUsize>,
    repetitions: usize,
    repeat_scope: RepeatScope,
    tolerance: f64,
    corpus: PassCorpus,
}

impl RunSettings {
    /// The engine's settings for `config`.
    ///
    /// # Errors
    /// Refuses a `read.top_k` beyond one recall.
    pub fn from_config(config: &RunConfig) -> Result<Self, ConfigError> {
        let target = config.target();
        let corpus = match target {
            RunTarget::Fresh(fresh) => fresh.record().map_or(PassCorpus::Fresh, |path| {
                PassCorpus::Record(path.as_path().to_owned())
            }),
            RunTarget::Replay(replay) => PassCorpus::Replay(replay.manifest().as_path().to_owned()),
            RunTarget::Recorded(_) | RunTarget::Existing(_) => PassCorpus::Fresh,
        };
        let selection = config.selection();
        let window = selection.window();
        let repetition = config.repetition();
        let scoring = config.scoring();
        let execution = config.execution();
        let files = config.files();
        let connection = config.connection();
        let top_k = u32::try_from(config.top_k().get())
            .ok()
            .filter(|&top_k| top_k <= crate::client::MAX_RECALL_RESULTS)
            .ok_or_else(|| {
                ConfigError::new(
                    "read.top_k",
                    format!("must be at most {}", crate::client::MAX_RECALL_RESULTS),
                )
            })?;
        Ok(Self {
            endpoint: connection.endpoint(),
            namespace: connection.namespace().as_str().to_owned(),
            arms: execution.arms().to_vec(),
            datasets_dir: files.datasets_dir().map(ToOwned::to_owned),
            output_dir: files.output_dir().to_owned(),
            reporters: files.formats().to_vec(),
            only_conversation: selection.conversation().map(|id| id.as_str().to_owned()),
            question_ids: selection.ids().map(|ids| ids.ids().to_vec()),
            question_types: selection.types().map(|types| {
                types
                    .types()
                    .iter()
                    .map(|kind| kind.tag().to_owned())
                    .collect()
            }),
            offset: window.offset(),
            max_questions: match window.limit() {
                Limit::N(count) => Some(count.get()),
                Limit::All => None,
            },
            turn_cap: target.ingest().map_or(TurnCap::All, |scope| scope.turns()),
            answerable: selection.answerable(),
            top_k,
            question_time: config.sends_question_time(),
            measured_recall_want: config.checked_recall().then_some(WantWire::Checked),
            retrieval_only: matches!(scoring, ScoringMode::RetrievalOnly(_)),
            list_only: matches!(scoring, ScoringMode::ListOnly(_)),
            full_trace: config.trace().contains(Trace::Full),
            concurrency: execution.fallback().get(),
            question_error_limit: execution.question_error_limit(),
            repetitions: usize::from(repetition.count().get()),
            repeat_scope: match repetition.scope() {
                domain::RepeatScope::Read => RepeatScope::Read,
                domain::RepeatScope::Full => RepeatScope::Full,
            },
            tolerance: repetition.tolerance().get(),
            corpus,
        })
    }

    /// The Brain data-plane endpoint.
    #[must_use]
    pub const fn endpoint(&self) -> SocketAddr {
        self.endpoint
    }

    /// The namespace the service delegation acts in.
    #[must_use]
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    /// The retrieval arms, the measured arm first.
    #[must_use]
    pub fn arms(&self) -> &[EvalArm] {
        &self.arms
    }

    /// The dataset directory, when the benchmark reads files.
    #[must_use]
    pub fn datasets_dir(&self) -> Option<&Path> {
        self.datasets_dir.as_deref()
    }

    /// Where reports are written.
    #[must_use]
    pub fn output_dir(&self) -> &Path {
        &self.output_dir
    }

    /// The report formats written.
    #[must_use]
    pub fn reporters(&self) -> &[ReporterKind] {
        &self.reporters
    }

    /// The question-type tags scored; `None` scores every type.
    #[must_use]
    pub fn question_types(&self) -> Option<&[String]> {
        self.question_types.as_deref()
    }

    /// The question cap; `None` scores every selected question.
    #[must_use]
    pub const fn max_questions(&self) -> Option<usize> {
        self.max_questions
    }

    /// The recall result cap.
    #[must_use]
    pub const fn top_k(&self) -> u32 {
        self.top_k
    }

    /// The native selector for the measured arm.
    #[must_use]
    pub const fn measured_recall_want(&self) -> Option<WantWire> {
        self.measured_recall_want
    }

    /// The window each recall of `instance` carries: the instant its question
    /// is asked, when the dataset defines one and the run sends it.
    #[must_use]
    pub fn question_window(&self, instance: &EvalInstance) -> Option<RecallTimeWindowWire> {
        instance
            .asked_at
            .filter(|_| self.question_time)
            .map(|asked_at| asked_at.time_window())
    }

    /// Whether answers are neither synthesised nor judged.
    #[must_use]
    pub const fn retrieval_only(&self) -> bool {
        self.retrieval_only
    }

    /// Whether the pass lists each space's memories instead of scoring.
    #[must_use]
    pub const fn list_only(&self) -> bool {
        self.list_only
    }

    /// Whether every read captures its stage trace and graph.
    #[must_use]
    pub const fn full_trace(&self) -> bool {
        self.full_trace
    }

    /// Conversations in flight at once when no scheduler pools are set.
    #[must_use]
    pub const fn concurrency(&self) -> usize {
        self.concurrency
    }

    /// Terminal question errors allowed before the run stops.
    #[must_use]
    pub const fn question_error_limit(&self) -> Option<NonZeroUsize> {
        self.question_error_limit
    }

    /// Passes the run observes.
    #[must_use]
    pub const fn repetitions(&self) -> usize {
        self.repetitions
    }

    /// Whether a repeated run re-reads one corpus or re-ingests.
    #[must_use]
    pub const fn repeat_scope(&self) -> RepeatScope {
        self.repeat_scope
    }

    /// The accuracy spread the stability gate accepts.
    #[must_use]
    pub const fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// The manifest a replaying pass reads.
    #[must_use]
    pub fn replay_manifest(&self) -> Option<&Path> {
        match &self.corpus {
            PassCorpus::Replay(path) => Some(path),
            PassCorpus::Fresh | PassCorpus::Record(_) => None,
        }
    }

    /// The manifest a recording pass writes.
    #[must_use]
    pub fn record_manifest(&self) -> Option<&Path> {
        match &self.corpus {
            PassCorpus::Record(path) => Some(path),
            PassCorpus::Fresh | PassCorpus::Replay(_) => None,
        }
    }

    /// Which filter-matched questions are scored, given the turns ingested.
    #[must_use]
    pub const fn admission(&self) -> Admission {
        Admission::new(self.turn_cap, self.answerable)
    }

    /// The selection that decides which instances the corpus covers.
    #[must_use]
    pub fn corpus_selector(&self) -> CorpusSelector<'_> {
        CorpusSelector {
            question_types: self.question_types.as_deref(),
            max_questions: self.max_questions,
            only_conversation: self.only_conversation.as_deref(),
            question_ids: self.question_ids.as_deref(),
            offset: self.offset,
            turns: self.turn_cap,
            answerable: self.answerable,
        }
    }

    /// The identity of the corpus this pass's inputs describe.
    #[must_use]
    pub fn corpus_fingerprint(
        &self,
        benchmark: &str,
        bundles: &[DatasetBundle],
        instance_count: usize,
    ) -> CorpusFingerprint {
        CorpusFingerprint::new(
            benchmark,
            self.namespace.clone(),
            bundles,
            &self.corpus_selector(),
            instance_count,
            self.repetitions,
        )
    }

    /// What the run report records about the run's target and selection.
    #[must_use]
    pub fn run_scope(&self) -> RunScope {
        RunScope {
            endpoint: self.endpoint.to_string(),
            namespace: self.namespace.clone(),
            max_results: self.top_k,
            max_questions: self.max_questions,
            question_types: self.question_types.clone(),
            mode: match self.corpus {
                PassCorpus::Replay(_) => RunMode::ReadOnly,
                PassCorpus::Record(_) => RunMode::Persist,
                PassCorpus::Fresh => RunMode::Ingest,
            },
        }
    }

    /// The single pass that ingests a repeated run's corpus into `manifest`.
    #[must_use]
    pub fn for_recording_pass(&self, manifest: &Path) -> Self {
        self.for_pass(PassCorpus::Record(manifest.to_owned()))
    }

    /// One repetition that reads the corpus recorded in `manifest`.
    #[must_use]
    pub fn for_replaying_pass(&self, manifest: &Path) -> Self {
        self.for_pass(PassCorpus::Replay(manifest.to_owned()))
    }

    /// One repetition that ingests its own corpus.
    #[must_use]
    pub fn for_fresh_pass(&self) -> Self {
        self.for_pass(PassCorpus::Fresh)
    }

    fn for_pass(&self, corpus: PassCorpus) -> Self {
        Self {
            repetitions: 1,
            corpus,
            ..self.clone()
        }
    }
}

/// Settings of a run through a fixture service binding, with `values` set.
#[cfg(test)]
pub fn settings_fixture(values: &[(&'static str, &str)]) -> RunSettings {
    let binding = crate::client::ServiceBinding::new(
        "127.0.0.1:9090".parse().expect("fixture endpoint"),
        "eval",
        uuid::Uuid::from_u128(1),
        crate::client::Secret::new("fixture-service-token"),
        None,
    );
    let config = values
        .iter()
        .fold(RunConfig::for_server(&binding), |run, (key, value)| {
            run.set(key, *value)
        })
        .build()
        .expect("fixture settings resolve");
    RunSettings::from_config(&config).expect("fixture settings fit the engine")
}

#[cfg(test)]
mod question_window_tests {
    use brain_db_sdk::wire::types::WantWire;

    use super::settings_fixture;
    use crate::bench::core::{AskedAt, EvalInstance};
    use crate::bench::datasets::Evidence;
    use crate::domain::QuestionType;

    fn instance(asked_at: Option<AskedAt>) -> EvalInstance {
        EvalInstance {
            question_id: "q".to_owned(),
            question: "what happened last week?".to_owned(),
            answer: "a".to_owned(),
            question_type: QuestionType::Temporal,
            dataset_category: None,
            conversation_id: None,
            sessions: Vec::new().into(),
            evidence: Evidence::Unknown,
            asked_at,
        }
    }

    #[test]
    fn a_recall_carries_the_instant_its_question_is_asked() {
        let asked_at = AskedAt::from_unix_nanos(1_706_865_300_000_000_000);
        let window = settings_fixture(&[]).question_window(&instance(Some(asked_at)));
        assert_eq!(window, Some(asked_at.time_window()));
    }

    #[test]
    fn a_question_without_an_asked_instant_sends_no_window() {
        assert_eq!(settings_fixture(&[]).question_window(&instance(None)), None);
    }

    #[test]
    fn a_run_with_question_time_off_sends_no_window() {
        let asked_at = AskedAt::from_unix_nanos(1_706_865_300_000_000_000);
        let settings = settings_fixture(&[("read.question_time", "false")]);
        assert_eq!(settings.question_window(&instance(Some(asked_at))), None);
    }

    #[test]
    fn local_recall_request_selects_the_measured_want() {
        for (options, want) in [
            (&[][..], None),
            (&[("read.checked", "true")][..], Some(WantWire::Checked)),
        ] {
            assert_eq!(settings_fixture(options).measured_recall_want(), want);
        }
    }
}
