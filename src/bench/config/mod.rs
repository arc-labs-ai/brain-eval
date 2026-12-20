//! Run-time configuration — endpoint, smoke-mode caps, output paths,
//! reporter selection. Also the env-var parser so an operator can
//! drive a run from a shell.

mod env;
mod estimate;
mod limits;
mod modes;
mod provenance;
mod read_target;

pub use estimate::{
    estimate_ingest_minutes, MEASURED_INGEST_THROUGHPUT_MEMORIES_PER_MINUTE,
    MEASURED_SEQUENTIAL_INGEST_RATE_MEMORIES_PER_MINUTE,
};
pub use limits::{
    normalize_concurrency, ANSWER_INPUT_BUDGET_TOKENS, ANSWER_OUTPUT_RESERVED_TOKENS,
    ANSWER_SAFETY_RESERVED_TOKENS, ANSWER_WINDOW_TOKENS, DEFAULT_CONCURRENCY, DEFAULT_REPETITIONS,
    DEFAULT_STABILITY_TOLERANCE,
};
pub use modes::{
    parse_arms, parse_ingest_wait, parse_repeat_scope, EvalArm, IngestWaitMode, RepeatScope,
    ReporterKind,
};
pub use provenance::{pipeline_code_provenance, PipelineCodeProvenance};
pub use read_target::{ReadTarget, ReadTargetError};

use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use crate::client::auth::{
    KeyMinter, Secret, DEFAULT_ADMIN_PORT, DEFAULT_NAMESPACE, ENV_ADMIN_PORT, ENV_ADMIN_SECRET,
    ENV_NAMESPACE,
};
use crate::client::server::ServerHandle;
use crate::client::{clamp_top_k, MAX_RECALL_RESULTS};

use env::ENV_RETRIEVAL_ONLY;

/// Runtime configuration for [`crate::bench::EvalRunner::run`].
#[derive(Debug, Clone)]
pub struct RunConfig {
    /// Retrieval arms to execute. The measured arm is always included.
    pub arms: Vec<EvalArm>,
    /// Brain-server endpoint the harness connects to.
    pub endpoint: SocketAddr,
    drain_metrics_port: Option<u16>,
    full_trace: bool,
    datasets_dir: Option<PathBuf>,
    question_ids: Option<Vec<String>>,
    question_offset: usize,
    /// Cap question count (smoke runs). `None` = run all.
    pub max_questions: Option<usize>,
    /// Safety cap on returned set members / episodic hits per RECALL —
    /// NOT a ranking knob. The answer's shape comes from the stored data
    /// (one value, a set, or honest "don't know"); this only bounds how
    /// many episodic snippets the synthesizer sees on the fallback path.
    /// Generous on purpose: long-corpus benchmarks (LoCoMo ≈ 588
    /// turns/conversation) need a wide episodic set for the synthesizer.
    /// Measured on LoCoMo: cap-10 → 0.42 accuracy, cap-50 → 0.75.
    /// Override with `BRAIN_EVAL_TOP_K`, which [`RunConfig::from_env`]
    /// clamps to the server's RECALL ceiling
    /// ([`crate::client::MAX_RECALL_RESULTS`]) — the server clamps an
    /// over-cap value silently, so an unclamped one here would be a reported
    /// number the server never honoured.
    pub max_results: u32,
    /// Where to write report files.
    pub output_dir: PathBuf,
    /// Reporters to activate.
    pub reporters: Vec<ReporterKind>,
    /// Restrict the run to these question-type tags (e.g. `single_hop`).
    /// `None` runs every type. Lets a run isolate one dimension — e.g.
    /// single-fact retrieval, where the answer is one item and "is it in
    /// the retrieved list at all" is a clean signal.
    pub question_types: Option<Vec<String>>,
    /// When set, write the per-conversation `space_id` manifest to this
    /// path during an ingesting run, so a later `read_only_spaces` run can
    /// re-query the populated store without re-ingesting.
    /// `BRAIN_EVAL_PERSIST_SPACES`.
    pub persist_spaces: Option<PathBuf>,
    /// When set, SKIP ingest and reconnect to the spaces in this manifest,
    /// running only retrieval + judging against the already-populated
    /// store — read-path iteration with no write cost.
    /// `BRAIN_EVAL_READ_ONLY_SPACES`.
    pub read_only_spaces: Option<PathBuf>,
    /// When set, SKIP ingest and settlement and read the operator-named
    /// corpus in [`Self::namespace`]. No manifest and no corpus check stand
    /// behind it. `read` in the run config.
    pub read_target: Option<ReadTarget>,
    /// Tenant namespace minted data-plane keys bind to. `BRAIN_EVAL_NAMESPACE`,
    /// default `eval`.
    pub namespace: String,
    /// Admin bearer secret for minting data-plane keys against the endpoint's
    /// admin plane. `BRAIN_EVAL_ADMIN_SECRET`. `None` ⇒ minting unavailable
    /// (only meaningful against an external server the operator gated).
    pub admin_secret: Option<Secret>,
    /// Admin listener port on the endpoint host. `BRAIN_EVAL_ADMIN_PORT`,
    /// default `9092`.
    pub admin_port: u16,
    /// RETRIEVAL-ONLY: skip answer synthesis and both judges.
    ///
    /// The only accuracy number this harness produces today is end-to-end —
    /// retrieval PLUS a synthesiser PLUS a judge. Three runs over identically
    /// ingested data scored 0.628 / 0.648 / 0.673: a 4.5-point spread with the
    /// inputs held constant. That is the noise floor, and it is wider than
    /// most retrieval changes worth making would produce, so a real 2-point
    /// gain is indistinguishable from judge jitter.
    ///
    /// Every retrieval metric — recall@K, NDCG@K, MRR — is computed from the
    /// ranked memory list and the ground truth alone. None of them needs an
    /// LLM. This flag drops the three per-question model calls, which is what
    /// turns a run that costs money and minutes into one that costs neither
    /// and can be repeated until the variance is understood.
    ///
    /// What it does NOT do is change retrieval: the same RECALL, the same
    /// ranking, the same captured memories. Only the scoring downstream of
    /// them is skipped. `accuracy` and the fail-stage attribution are
    /// meaningless in this mode and are reported as absent rather than as
    /// zero — a zero would read as "everything was wrong".
    ///
    /// `BRAIN_EVAL_RETRIEVAL_ONLY=1`.
    pub retrieval_only: bool,
    /// When set, restrict the run to instances whose `conversation_id`
    /// equals this value (applied before grouping, so only that
    /// conversation's haystack is ingested). `None` runs every
    /// conversation. `BRAIN_EVAL_ONLY_CONVERSATION`.
    pub only_conversation: Option<String>,
    /// After the ingest pass, enumerate each conversation's stored memories
    /// on its authenticated space with `MEMORY_LIST`. Skip the scored read
    /// pass. `BRAIN_EVAL_VERIFY_MEMORY_LIST`.
    pub verify_memory_list: bool,
    /// How many conversations the runner drives at once.
    ///
    /// Conversations are independent by construction — each gets its own
    /// `SpaceId`, so their ingests and recalls cannot observe one another.
    /// The runner was nonetheless strictly sequential, which made a run cost
    /// the SUM of every conversation's server round-trips, LLM judge calls,
    /// and extraction-drain wait rather than their overlap.
    ///
    /// `1` reproduces the old strictly-sequential behaviour exactly, and is
    /// the escape hatch when a server is too small to take the load or a run
    /// has to be bisected. Higher values bound in-flight work: connections,
    /// concurrent server requests, and concurrent judge calls are all capped
    /// by this one number, so it is also the LLM rate-limit control.
    ///
    /// `BRAIN_EVAL_CONCURRENCY`.
    pub concurrency: usize,
    /// ENCODE acknowledgement policy for the run.
    pub ingest_wait: IngestWaitMode,
    /// Terminal question errors allowed before stopping a run early.
    pub question_error_limit: Option<std::num::NonZeroUsize>,
    /// Number of repetitions the stability gate observes.
    /// `BRAIN_EVAL_REPETITIONS`.
    ///
    /// `1` produces NO stability report at all — one draw, published as if it
    /// were a measurement, which is the failure
    /// [`DEFAULT_REPETITIONS`] exists to avoid. Above `1` the runner takes its
    /// stability branch, which OWNS [`Self::persist_spaces`] and
    /// [`Self::read_only_spaces`]: under [`RepeatScope::Read`] it ingests once
    /// and reads back `repetitions - 1` more times; under
    /// [`RepeatScope::Full`] it ingests fresh every time.
    ///
    /// What each scope does with the two space fields, because they are not
    /// symmetric (`guard_repetitions` in `crate::bench::runner`):
    ///
    /// - `Read` honours both. A caller-supplied [`Self::read_only_spaces`]
    ///   means no repetition ingests anything — the cheapest stability
    ///   measurement there is, and the one that produced the measured 0.045
    ///   LoCoMo spread. A caller-supplied [`Self::persist_spaces`] has the
    ///   first repetition ingest to that path and the rest read it. With
    ///   neither, the branch uses a private manifest under the output dir.
    /// - `Full` refuses both, because every repetition must ingest fresh: a
    ///   read-only manifest would make the scope a lie, and a persist path
    ///   would have each repetition overwrite the last.
    ///
    /// The refusal is therefore about `Full`, not about repetition.
    pub repetitions: usize,
    /// Maximum spread permitted before a figure is labelled unstable.
    /// `BRAIN_EVAL_STABILITY_TOLERANCE`. Defaults to
    /// [`DEFAULT_STABILITY_TOLERANCE`].
    pub stability_tolerance: f64,
    /// Stability repetition scope. `read` bounds reads over one ingest;
    /// `full` includes ingest-induced variance. See [`RepeatScope`] for why
    /// the two are not interchangeable.
    /// `BRAIN_EVAL_REPEAT_SCOPE`.
    pub repeat_scope: RepeatScope,
}

/// Maximum number of passes in a delegated benchmark run.
pub const MAX_DELEGATED_REPETITIONS: usize = 1_000;

#[derive(Debug, Clone)]
enum DelegatedManifest {
    Fresh,
    Persist(PathBuf),
    Replay(PathBuf),
    Read(ReadTarget),
}

/// Validated manifest and repetition policy for a delegated run.
#[derive(Debug, Clone)]
pub struct DelegatedRunSettings {
    manifest: DelegatedManifest,
    repetitions: usize,
    repeat_scope: RepeatScope,
    stability_tolerance: f64,
}

impl DelegatedRunSettings {
    /// Resolve a single manifest mode and validate the repetition policy.
    pub fn new(
        persist_spaces: Option<PathBuf>,
        read_only_spaces: Option<PathBuf>,
        repetitions: usize,
        repeat_scope: RepeatScope,
        stability_tolerance: f64,
    ) -> Result<Self, DelegatedRunSettingsError> {
        use DelegatedRunSettingsError as Error;

        let (manifest, field) = match (persist_spaces, read_only_spaces) {
            (Some(_), Some(_)) => return Err(Error::ManifestConflict),
            (Some(path), None) => (DelegatedManifest::Persist(path), Some("persist_spaces")),
            (None, Some(path)) => (DelegatedManifest::Replay(path), Some("read_only_spaces")),
            (None, None) => (DelegatedManifest::Fresh, None),
        };
        if repetitions == 0 {
            return Err(Error::ZeroRepetitions);
        }
        if repetitions > MAX_DELEGATED_REPETITIONS {
            return Err(Error::TooManyRepetitions);
        }
        if !stability_tolerance.is_finite() || stability_tolerance < 0.0 {
            return Err(Error::InvalidTolerance);
        }
        if let Some(field) = field.filter(|_| repetitions > 1 && repeat_scope == RepeatScope::Full)
        {
            return Err(Error::FullScopeManifest { field });
        }
        Ok(Self {
            manifest,
            repetitions,
            repeat_scope,
            stability_tolerance,
        })
    }

    /// Read an operator-named corpus instead of ingesting.
    ///
    /// # Errors
    /// Refuses a manifest setting alongside it and more than one repetition.
    pub fn with_read_target(
        mut self,
        target: Option<ReadTarget>,
    ) -> Result<Self, DelegatedRunSettingsError> {
        let Some(target) = target else {
            return Ok(self);
        };
        if !matches!(self.manifest, DelegatedManifest::Fresh) {
            return Err(DelegatedRunSettingsError::ReadTargetConflict);
        }
        if self.repetitions != 1 {
            return Err(DelegatedRunSettingsError::ReadTargetRepetitions);
        }
        self.manifest = DelegatedManifest::Read(target);
        Ok(self)
    }
}

/// Invalid retrieval or concurrency settings for a delegated run.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum DelegatedExecutionError {
    /// The requested result cap must fit in one recall.
    #[error("top_k must be between 1 and {}", MAX_RECALL_RESULTS)]
    InvalidTopK,
    /// At least one conversation can execute at a time.
    #[error("concurrency must be positive")]
    ZeroConcurrency,
}

/// Runner config built from validated delegated settings.
#[derive(Debug, Clone)]
pub struct DelegatedRunConfig(RunConfig);

impl DelegatedRunConfig {
    /// Bind validated settings to an endpoint and namespace for a measured run.
    #[must_use]
    pub fn new(endpoint: SocketAddr, namespace: String, settings: DelegatedRunSettings) -> Self {
        let mut config = RunConfig::execution_defaults(endpoint, namespace);
        config.arms = vec![EvalArm::Measured];
        match settings.manifest {
            DelegatedManifest::Fresh => {}
            DelegatedManifest::Persist(path) => config.persist_spaces = Some(path),
            DelegatedManifest::Replay(path) => config.read_only_spaces = Some(path),
            DelegatedManifest::Read(target) => config.read_target = Some(target),
        }
        config.repetitions = settings.repetitions;
        config.repeat_scope = settings.repeat_scope;
        config.stability_tolerance = settings.stability_tolerance;
        Self(config)
    }

    /// Apply the resolved ENCODE wait policy.
    #[must_use]
    pub fn with_ingest_wait(mut self, wait: IngestWaitMode) -> Self {
        self.0.ingest_wait = wait;
        self
    }

    /// Set the maximum terminal question errors before the run stops.
    #[must_use]
    pub fn with_question_error_limit(mut self, limit: Option<std::num::NonZeroUsize>) -> Self {
        self.0.question_error_limit = limit;
        self
    }

    /// Apply the resolved dataset selection.
    #[must_use]
    pub fn with_selection(
        self,
        only_conversation: Option<String>,
        question_ids: Option<Vec<String>>,
        question_types: Option<Vec<String>>,
        offset: usize,
        max_questions: Option<usize>,
    ) -> Self {
        let mut config = self.0.with_question_window(question_ids, offset);
        config.only_conversation = only_conversation;
        config.question_types = question_types;
        config.max_questions = max_questions;
        Self(config)
    }

    /// Apply resolved retrieval and execution options.
    pub fn with_execution(
        mut self,
        top_k: u32,
        concurrency: usize,
        retrieval_only: bool,
        full_trace: bool,
    ) -> Result<Self, DelegatedExecutionError> {
        if !(1..=MAX_RECALL_RESULTS).contains(&top_k) {
            return Err(DelegatedExecutionError::InvalidTopK);
        }
        if concurrency == 0 {
            return Err(DelegatedExecutionError::ZeroConcurrency);
        }
        self.0.max_results = top_k;
        self.0.concurrency = concurrency;
        self.0.retrieval_only = retrieval_only;
        Ok(Self(self.0.with_full_trace(full_trace)))
    }

    /// Write these report formats and run these retrieval arms, the
    /// measured arm first.
    #[must_use]
    pub fn with_outputs(mut self, reporters: Vec<ReporterKind>, arms: Vec<EvalArm>) -> Self {
        self.0.reporters = reporters;
        self.0.arms = arms;
        self
    }

    /// Switch to memory-list verification without grading questions.
    #[must_use]
    pub fn with_memory_list_verification(mut self, enabled: bool) -> Self {
        self.0.verify_memory_list = enabled;
        self
    }

    /// Apply resolved dataset and report paths.
    #[must_use]
    pub fn with_paths(mut self, datasets_dir: Option<PathBuf>, output_dir: PathBuf) -> Self {
        self.0.datasets_dir = datasets_dir;
        self.0.output_dir = output_dir;
        self
    }

    /// Read the effective settings for dataset selection and reporting.
    #[must_use]
    pub fn as_run_config(&self) -> &RunConfig {
        &self.0
    }

    /// Consume the delegated config and hand its settings to the runner.
    #[must_use]
    pub fn into_run_config(self) -> RunConfig {
        self.0
    }
}

/// Invalid persistence or repetition settings for a delegated run.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum DelegatedRunSettingsError {
    /// Persistence and replay require separate runs.
    #[error("persist_spaces conflicts with read_only_spaces")]
    ManifestConflict,
    /// An operator-named corpus replaces every manifest setting.
    #[error("read conflicts with persist_spaces and read_only_spaces")]
    ReadTargetConflict,
    /// An operator-named corpus is read once.
    #[error("read requires repetitions = 1")]
    ReadTargetRepetitions,
    /// Each Full-scope repetition ingests a fresh corpus.
    #[error("{field} conflicts with repeat_scope = full when repetitions exceeds 1")]
    FullScopeManifest {
        /// The conflicting manifest setting.
        field: &'static str,
    },
    /// At least one run is required.
    #[error("repetitions must be positive")]
    ZeroRepetitions,
    /// Delegated passes must fit within the run limit.
    #[error("repetitions must be at most {}", MAX_DELEGATED_REPETITIONS)]
    TooManyRepetitions,
    /// The spread threshold must be finite and nonnegative.
    #[error("stability_tolerance requires a nonnegative finite number")]
    InvalidTolerance,
}

impl RunConfig {
    /// Sensible defaults for the given endpoint.
    ///
    /// The admin plane (`admin_secret` / `admin_port`) is read from the
    /// environment (`BRAIN_EVAL_ADMIN_SECRET`, `BRAIN_EVAL_ADMIN_PORT`)
    /// exactly as [`RunConfig::from_env`] and
    /// [`KeyMinter::from_external_env`](crate::client::auth::KeyMinter::from_external_env)
    /// do: `default_for` is the "attach to an already-running external
    /// server" constructor, and for such a server the admin credentials are
    /// inherently environmental — the eval did not boot it, so it cannot know
    /// the secret any other way. Callers that own the boot (docker harness)
    /// set the fields explicitly afterward.
    #[must_use]
    pub fn default_for(endpoint: SocketAddr) -> Self {
        let admin_secret = std::env::var(ENV_ADMIN_SECRET)
            .ok()
            .filter(|s| !s.is_empty())
            .map(Secret::new);
        let admin_port = std::env::var(ENV_ADMIN_PORT)
            .ok()
            .and_then(|p| p.parse::<u16>().ok())
            .unwrap_or(DEFAULT_ADMIN_PORT);

        Self {
            arms: parse_arms(std::env::var("BRAIN_EVAL_ARMS").ok().as_deref()),
            drain_metrics_port: drain_metrics_port_from_env(),
            admin_secret,
            admin_port,
            retrieval_only: std::env::var(ENV_RETRIEVAL_ONLY)
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
            ingest_wait: parse_ingest_wait(std::env::var("BRAIN_EVAL_INGEST_WAIT").ok().as_deref()),
            repetitions: std::env::var("BRAIN_EVAL_REPETITIONS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| v > 0)
                .unwrap_or(DEFAULT_REPETITIONS),
            stability_tolerance: std::env::var("BRAIN_EVAL_STABILITY_TOLERANCE")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(DEFAULT_STABILITY_TOLERANCE),
            repeat_scope: parse_repeat_scope(
                std::env::var("BRAIN_EVAL_REPEAT_SCOPE").ok().as_deref(),
            ),
            ..Self::execution_defaults(endpoint, DEFAULT_NAMESPACE.to_owned())
        }
    }

    /// Build Eval execution defaults without consulting the environment.
    #[must_use]
    fn execution_defaults(endpoint: SocketAddr, namespace: String) -> Self {
        Self {
            arms: parse_arms(None),
            endpoint,
            drain_metrics_port: None,
            full_trace: false,
            datasets_dir: None,
            question_ids: None,
            question_offset: 0,
            max_questions: None,
            max_results: 100,
            retrieval_only: false,
            output_dir: PathBuf::from("target/eval-reports"),
            reporters: vec![ReporterKind::Json, ReporterKind::Text, ReporterKind::Html],
            question_types: None,
            persist_spaces: None,
            read_only_spaces: None,
            read_target: None,
            namespace,
            admin_secret: None,
            admin_port: DEFAULT_ADMIN_PORT,
            only_conversation: None,
            verify_memory_list: false,
            concurrency: DEFAULT_CONCURRENCY,
            ingest_wait: IngestWaitMode::default(),
            question_error_limit: None,
            repetitions: DEFAULT_REPETITIONS,
            stability_tolerance: DEFAULT_STABILITY_TOLERANCE,
            repeat_scope: RepeatScope::default(),
        }
    }

    /// Build a runner against a server whose endpoint and credentials are known.
    #[must_use]
    pub fn for_server(server: &ServerHandle) -> Self {
        Self::default_for(server.endpoint()).with_server(server)
    }

    /// Bind this run to the given server while retaining its benchmark options.
    #[must_use]
    pub fn with_server(mut self, server: &ServerHandle) -> Self {
        self.endpoint = server.endpoint();
        let (port, secret) = server.admin_settings();
        self.admin_port = port;
        self.admin_secret = (!secret.is_empty()).then_some(secret);
        self.namespace = server.namespace().to_owned();
        if server.is_docker_backed() || self.drain_metrics_port.is_none() {
            self.drain_metrics_port = Some(server.metrics_endpoint().port());
        }
        self
    }

    /// The metrics address used to settle writes and capture extraction health.
    #[must_use]
    pub fn drain_metrics(&self) -> SocketAddr {
        SocketAddr::new(
            self.endpoint.ip(),
            self.drain_metrics_port
                .unwrap_or(crate::client::DEFAULT_METRICS_PORT),
        )
    }

    /// Use this metrics port for drain checks on the configured endpoint's host.
    #[must_use]
    pub fn with_drain_metrics_port(mut self, port: u16) -> Self {
        self.drain_metrics_port = Some(port);
        self
    }

    /// Select per-read trace and graph capture for a delegated run.
    #[must_use]
    pub fn with_full_trace(mut self, enabled: bool) -> Self {
        self.full_trace = enabled;
        self
    }

    /// Whether the resolved run requests per-read trace and graph capture.
    #[must_use]
    pub fn full_trace(&self) -> bool {
        self.full_trace
    }

    /// Use an explicit dataset root for loading and report provenance.
    #[must_use]
    pub fn with_datasets_dir(mut self, path: PathBuf) -> Self {
        self.datasets_dir = Some(path);
        self
    }

    /// The dataset root supplied by the caller, when present.
    #[must_use]
    pub fn datasets_dir_override(&self) -> Option<&Path> {
        self.datasets_dir.as_deref()
    }

    /// Select exact question IDs and skip the given number of filtered rows
    /// in dataset order before applying the question cap.
    #[must_use]
    pub fn with_question_window(mut self, ids: Option<Vec<String>>, offset: usize) -> Self {
        self.question_ids = ids;
        self.question_offset = offset;
        self
    }

    /// Exact question IDs required by this run.
    #[must_use]
    pub fn question_ids(&self) -> Option<&[String]> {
        self.question_ids.as_deref()
    }

    /// Number of matching questions to skip.
    #[must_use]
    pub fn question_offset(&self) -> usize {
        self.question_offset
    }

    /// A [`KeyMinter`] for this run's endpoint, namespace, and admin plane.
    /// Used to mint per-space data-plane keys before connecting.
    #[must_use]
    pub fn key_minter(&self) -> KeyMinter {
        KeyMinter::new(
            format!(
                "http://{}",
                SocketAddr::new(self.endpoint.ip(), self.admin_port)
            ),
            self.admin_secret.clone().unwrap_or_default(),
            self.namespace.clone(),
        )
    }

    /// Build a config from env vars (`BRAIN_EVAL_ENDPOINT`,
    /// `BRAIN_EVAL_MAX_QUESTIONS`, `BRAIN_EVAL_TOP_K`,
    /// `BRAIN_EVAL_OUTPUT_DIR`, `BRAIN_EVAL_FORMATS`).
    ///
    /// # Errors
    ///
    /// Returns an error if `BRAIN_EVAL_ENDPOINT` is set to an
    /// unparseable address.
    pub fn from_env(default_endpoint: SocketAddr) -> Result<Self, std::net::AddrParseError> {
        let endpoint = std::env::var("BRAIN_EVAL_ENDPOINT")
            .ok()
            .map(|s| s.parse::<SocketAddr>())
            .transpose()?
            .unwrap_or(default_endpoint);

        let max_questions = std::env::var("BRAIN_EVAL_MAX_QUESTIONS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());

        let max_results = std::env::var("BRAIN_EVAL_TOP_K")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .map(clamp_top_k)
            .unwrap_or(100);

        let output_dir = std::env::var("BRAIN_EVAL_OUTPUT_DIR")
            .unwrap_or_else(|_| "target/eval-reports".to_owned());

        let formats_str =
            std::env::var("BRAIN_EVAL_FORMATS").unwrap_or_else(|_| "json,text,html".to_owned());
        let reporters: Vec<ReporterKind> = formats_str
            .split(',')
            .filter_map(|s| match s.trim().to_ascii_lowercase().as_str() {
                "json" => Some(ReporterKind::Json),
                "text" | "txt" => Some(ReporterKind::Text),
                "html" => Some(ReporterKind::Html),
                _ => None,
            })
            .collect();
        let reporters = if reporters.is_empty() {
            vec![ReporterKind::Json, ReporterKind::Text, ReporterKind::Html]
        } else {
            reporters
        };

        let question_types = std::env::var("BRAIN_EVAL_QUESTION_TYPES")
            .ok()
            .map(|s| {
                s.split(',')
                    .map(|t| t.trim().to_ascii_lowercase())
                    .filter(|t| !t.is_empty())
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty());

        let persist_spaces = std::env::var("BRAIN_EVAL_PERSIST_SPACES")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let read_only_spaces = std::env::var("BRAIN_EVAL_READ_ONLY_SPACES")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);

        let namespace =
            std::env::var(ENV_NAMESPACE).unwrap_or_else(|_| DEFAULT_NAMESPACE.to_string());
        let admin_secret = std::env::var(ENV_ADMIN_SECRET)
            .ok()
            .filter(|s| !s.is_empty())
            .map(Secret::new);
        let admin_port = std::env::var(ENV_ADMIN_PORT)
            .ok()
            .and_then(|p| p.parse::<u16>().ok())
            .unwrap_or(DEFAULT_ADMIN_PORT);

        let only_conversation = std::env::var("BRAIN_EVAL_ONLY_CONVERSATION")
            .ok()
            .filter(|s| !s.is_empty());
        let verify_memory_list = matches!(
            std::env::var("BRAIN_EVAL_VERIFY_MEMORY_LIST")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "1" | "true" | "yes" | "on"
        );
        // An unparseable value falls back to the default rather than
        // failing the run: a typo in a throughput knob must not stop an
        // eval, and the effective value is reported in the run meta.
        let concurrency = normalize_concurrency(
            std::env::var("BRAIN_EVAL_CONCURRENCY")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(DEFAULT_CONCURRENCY),
        );
        let ingest_wait =
            parse_ingest_wait(std::env::var("BRAIN_EVAL_INGEST_WAIT").ok().as_deref());
        let repetitions = std::env::var("BRAIN_EVAL_REPETITIONS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_REPETITIONS);
        let stability_tolerance = std::env::var("BRAIN_EVAL_STABILITY_TOLERANCE")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(DEFAULT_STABILITY_TOLERANCE);
        let repeat_scope =
            parse_repeat_scope(std::env::var("BRAIN_EVAL_REPEAT_SCOPE").ok().as_deref());

        Ok(Self {
            arms: parse_arms(std::env::var("BRAIN_EVAL_ARMS").ok().as_deref()),
            endpoint,
            drain_metrics_port: drain_metrics_port_from_env(),
            full_trace: false,
            datasets_dir: None,
            question_ids: None,
            question_offset: 0,
            max_questions,
            max_results,
            retrieval_only: std::env::var(ENV_RETRIEVAL_ONLY)
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
            output_dir: PathBuf::from(output_dir),
            reporters,
            question_types,
            persist_spaces,
            read_only_spaces,
            read_target: None,
            namespace,
            admin_secret,
            admin_port,
            only_conversation,
            verify_memory_list,
            concurrency,
            ingest_wait,
            question_error_limit: None,
            repetitions,
            stability_tolerance,
            repeat_scope,
        })
    }

    /// Configure the single ingest pass that records a repeated run's corpus.
    #[must_use]
    pub fn for_ingest_subrun(&self, manifest: &std::path::Path) -> Self {
        let mut subrun = self.clone();
        subrun.repetitions = 1;
        subrun.persist_spaces = Some(manifest.to_path_buf());
        subrun.read_only_spaces = None;
        subrun
    }

    /// Configure one read repetition, carrying the effective wait of a corpus
    /// written by this run.
    #[must_use]
    pub fn for_read_subrun(
        &self,
        manifest: &std::path::Path,
        corpus_wait: Option<IngestWaitMode>,
    ) -> Self {
        let mut subrun = self.clone();
        subrun.repetitions = 1;
        subrun.persist_spaces = None;
        subrun.read_only_spaces = Some(manifest.to_path_buf());
        subrun.ingest_wait = corpus_wait.unwrap_or(self.ingest_wait);
        subrun
    }

    /// Configure one independent ingest-and-read repetition.
    #[must_use]
    pub fn for_full_subrun(&self) -> Self {
        let mut subrun = self.clone();
        subrun.repetitions = 1;
        subrun.persist_spaces = None;
        subrun.read_only_spaces = None;
        subrun
    }

    /// Construct repetition test inputs, including invalid combinations for guards.
    #[cfg(test)]
    #[must_use]
    pub fn repetition_fixture(
        endpoint: SocketAddr,
        repetitions: usize,
        repeat_scope: RepeatScope,
        read_only_spaces: Option<PathBuf>,
        persist_spaces: Option<PathBuf>,
    ) -> Self {
        let mut config = Self::default_for(endpoint);
        config.repetitions = repetitions;
        config.repeat_scope = repeat_scope;
        config.read_only_spaces = read_only_spaces;
        config.persist_spaces = persist_spaces;
        config
    }

    /// Override the endpoint.
    #[must_use]
    pub fn with_endpoint(mut self, ep: SocketAddr) -> Self {
        self.endpoint = ep;
        self
    }

    /// Override how many conversations run at once. `0` means "use the
    /// default"; `1` is strict sequence.
    #[must_use]
    pub fn with_concurrency(mut self, n: usize) -> Self {
        self.concurrency = normalize_concurrency(n);
        self
    }

    /// Cap question count.
    #[must_use]
    pub fn with_max_questions(mut self, n: usize) -> Self {
        self.max_questions = Some(n);
        self
    }

    /// Override the output directory.
    #[must_use]
    pub fn with_output_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.output_dir = dir.into();
        self
    }

    /// Override the reporter set.
    #[must_use]
    pub fn with_reporters(mut self, reporters: Vec<ReporterKind>) -> Self {
        self.reporters = reporters;
        self
    }
}

fn drain_metrics_port_from_env() -> Option<u16> {
    std::env::var("BRAIN_EVAL_DRAIN_ADMIN_PORT")
        .ok()
        .and_then(|value| value.parse::<u16>().ok())
}

#[cfg(test)]
mod tests {
    use super::{
        DelegatedRunConfig, DelegatedRunSettings, DelegatedRunSettingsError, Path, RepeatScope,
        RunConfig, MAX_DELEGATED_REPETITIONS,
    };

    #[test]
    fn delegated_run_settings_reject_invalid_combinations() {
        let manifest = Some(Path::new("corpus.json"));
        let settings =
            |persist: Option<&Path>, replay: Option<&Path>, repetitions, scope, tolerance| {
                DelegatedRunSettings::new(
                    persist.map(Path::to_path_buf),
                    replay.map(Path::to_path_buf),
                    repetitions,
                    scope,
                    tolerance,
                )
            };

        use DelegatedRunSettingsError as Error;
        assert_eq!(
            settings(manifest, manifest, 1, RepeatScope::Read, 0.0).err(),
            Some(Error::ManifestConflict)
        );
        for (persist, replay, field) in [
            (manifest, None, "persist_spaces"),
            (None, manifest, "read_only_spaces"),
        ] {
            assert_eq!(
                settings(persist, replay, 2, RepeatScope::Full, 0.0).err(),
                Some(Error::FullScopeManifest { field })
            );
            assert!(settings(persist, replay, 1, RepeatScope::Full, 0.0).is_ok());
        }
        assert_eq!(
            settings(None, None, 0, RepeatScope::Read, 0.0).err(),
            Some(Error::ZeroRepetitions)
        );
        for count in [1, MAX_DELEGATED_REPETITIONS] {
            assert!(settings(None, None, count, RepeatScope::Read, 0.0).is_ok());
        }
        for count in [MAX_DELEGATED_REPETITIONS + 1, usize::MAX] {
            assert_eq!(
                settings(None, None, count, RepeatScope::Read, 0.0).err(),
                Some(Error::TooManyRepetitions)
            );
        }
        for tolerance in [-0.1, f64::INFINITY, f64::NAN] {
            assert_eq!(
                settings(None, None, 1, RepeatScope::Read, tolerance).err(),
                Some(Error::InvalidTolerance)
            );
        }
    }

    #[test]
    fn delegated_run_settings_expose_runner_values() {
        let endpoint = "127.0.0.1:8080".parse().unwrap();
        let manifest = Some(Path::new("corpus.json"));
        for (persist, replay, repetitions, scope, full_trace) in [
            (manifest, None, 3, RepeatScope::Read, true),
            (None, manifest, 1, RepeatScope::Full, false),
        ] {
            let settings = DelegatedRunSettings::new(
                persist.map(Path::to_path_buf),
                replay.map(Path::to_path_buf),
                repetitions,
                scope,
                0.25,
            )
            .unwrap();
            let config = DelegatedRunConfig::new(endpoint, "eval".to_owned(), settings)
                .with_execution(10, 1, false, full_trace)
                .unwrap()
                .into_run_config();
            assert_eq!(config.persist_spaces.as_deref(), persist);
            assert_eq!(config.read_only_spaces.as_deref(), replay);
            assert_eq!(config.repetitions, repetitions);
            assert_eq!(config.repeat_scope, scope);
            assert_eq!(config.stability_tolerance, 0.25);
            assert_eq!(config.full_trace(), full_trace);
        }
    }

    #[test]
    fn default_top_k_is_the_formal_leaderboard_cap() {
        let endpoint = "127.0.0.1:8080".parse().expect("endpoint");
        assert_eq!(RunConfig::default_for(endpoint).max_results, 100);
    }

    #[test]
    fn drain_metrics_follow_the_selected_endpoint_host() {
        let config = RunConfig::default_for("127.0.0.1:8080".parse().unwrap())
            .with_drain_metrics_port(19091)
            .with_endpoint("[::1]:28080".parse().unwrap());
        assert_eq!(config.drain_metrics(), "[::1]:19091".parse().unwrap());
    }

    #[test]
    fn external_server_binding_preserves_an_explicit_drain_port() {
        let endpoint = "127.0.0.1:8080".parse().unwrap();
        let server = super::ServerHandle::external(endpoint);
        let mut config = RunConfig::default_for(endpoint);
        config.drain_metrics_port = None;
        assert_eq!(
            config.clone().with_server(&server).drain_metrics(),
            server.metrics_endpoint()
        );

        let override_port = server.metrics_endpoint().port() ^ 1;
        config.drain_metrics_port = Some(override_port);
        assert_eq!(
            config.with_server(&server).drain_metrics().port(),
            override_port
        );
    }

    /// The default run repeats, so an operator who changes nothing still gets
    /// a spread rather than one draw presented as a measurement.
    #[test]
    fn the_default_run_is_repeated() {
        let endpoint = "127.0.0.1:8080".parse().expect("endpoint");
        let config = RunConfig::default_for(endpoint);
        assert!(
            config.repetitions > 1,
            "a single-draw default is the bug this gate exists for"
        );
    }

    #[test]
    fn subrun_constructors_own_transitions_without_changing_parent() {
        let config = RunConfig::repetition_fixture(
            "127.0.0.1:8080".parse().unwrap(),
            3,
            super::RepeatScope::Full,
            Some("old-read.json".into()),
            Some("old-persist.json".into()),
        )
        .with_concurrency(7)
        .with_max_questions(9)
        .with_datasets_dir("chosen-datasets".into())
        .with_drain_metrics_port(19091);
        let manifest = std::path::Path::new("chosen-corpus.json");
        let ingest = config.for_ingest_subrun(manifest);
        let read = config.for_read_subrun(manifest, Some(super::IngestWaitMode::Ack));
        let replay = config.for_read_subrun(manifest, None);
        let full = config.for_full_subrun();
        for subrun in [&ingest, &read, &replay, &full] {
            assert_eq!(subrun.repetitions, 1);
            assert_eq!(subrun.repeat_scope, config.repeat_scope);
            assert_eq!(subrun.concurrency, 7);
            assert_eq!(subrun.max_questions, Some(9));
            assert_eq!(
                subrun.datasets_dir_override(),
                Some(std::path::Path::new("chosen-datasets"))
            );
            assert_eq!(subrun.drain_metrics().port(), 19091);
            assert_eq!(subrun.output_dir, config.output_dir);
        }
        assert_eq!(ingest.persist_spaces.as_deref(), Some(manifest));
        assert!(ingest.read_only_spaces.is_none());
        assert_eq!(read.read_only_spaces.as_deref(), Some(manifest));
        assert!(read.persist_spaces.is_none());
        assert_eq!(read.ingest_wait, super::IngestWaitMode::Ack);
        assert_eq!(config.ingest_wait, super::IngestWaitMode::Ack);
        assert_eq!(replay.read_only_spaces.as_deref(), Some(manifest));
        assert!(replay.persist_spaces.is_none());
        assert_eq!(replay.ingest_wait, config.ingest_wait);
        assert!(full.persist_spaces.is_none());
        assert!(full.read_only_spaces.is_none());
        assert_eq!(config.repetitions, 3);
        assert_eq!(
            config.persist_spaces.as_deref(),
            Some(std::path::Path::new("old-persist.json"))
        );
        assert_eq!(
            config.read_only_spaces.as_deref(),
            Some(std::path::Path::new("old-read.json"))
        );
    }
}
