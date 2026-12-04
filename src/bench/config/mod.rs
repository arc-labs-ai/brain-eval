//! Run-time configuration — endpoint, smoke-mode caps, output paths,
//! reporter selection. Also the env-var parser so an operator can
//! drive a run from a shell.

mod env;
mod estimate;
mod limits;
mod modes;
mod provenance;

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

use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use crate::client::auth::{
    KeyMinter, Secret, DEFAULT_ADMIN_PORT, DEFAULT_NAMESPACE, ENV_ADMIN_PORT, ENV_ADMIN_SECRET,
    ENV_NAMESPACE,
};
use crate::client::clamp_top_k;
use crate::client::server::ServerHandle;

use env::ENV_RETRIEVAL_ONLY;

/// Runtime configuration for [`crate::bench::EvalRunner::run`].
#[derive(Debug, Clone)]
pub struct RunConfig {
    /// Retrieval arms to execute. The measured arm is always included.
    pub arms: Vec<EvalArm>,
    /// Brain-server endpoint the harness connects to.
    pub endpoint: SocketAddr,
    drain_metrics_port: Option<u16>,
    require_write_drain: bool,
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
    /// ENCODE completion policy. `derived` waits for indexing before reads;
    /// `ack` is the throughput-oriented opt-out.
    pub ingest_wait: IngestWaitMode,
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
            endpoint,
            drain_metrics_port: drain_metrics_port_from_env(),
            require_write_drain: false,
            datasets_dir: None,
            question_ids: None,
            question_offset: 0,
            max_questions: None,
            max_results: 100,
            retrieval_only: std::env::var(ENV_RETRIEVAL_ONLY)
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
            output_dir: PathBuf::from("target/eval-reports"),
            reporters: vec![ReporterKind::Json, ReporterKind::Text, ReporterKind::Html],
            question_types: None,
            persist_spaces: None,
            read_only_spaces: None,
            namespace: DEFAULT_NAMESPACE.to_string(),
            admin_secret,
            admin_port,
            only_conversation: None,
            verify_memory_list: false,
            concurrency: DEFAULT_CONCURRENCY,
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

    /// Drain writes even when the legacy environment opt-out is set.
    #[must_use]
    pub fn requiring_write_drain(mut self) -> Self {
        self.require_write_drain = true;
        self
    }

    /// Whether this caller requires write-drain evidence.
    #[must_use]
    pub fn requires_write_drain(&self) -> bool {
        self.require_write_drain
    }

    /// Use this metrics port for drain checks on the configured endpoint's host.
    #[must_use]
    pub fn with_drain_metrics_port(mut self, port: u16) -> Self {
        self.drain_metrics_port = Some(port);
        self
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
            require_write_drain: false,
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
            namespace,
            admin_secret,
            admin_port,
            only_conversation,
            verify_memory_list,
            concurrency,
            ingest_wait,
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

    /// Configure one read repetition against an existing recorded corpus.
    #[must_use]
    pub fn for_read_subrun(&self, manifest: &std::path::Path) -> Self {
        let mut subrun = self.clone();
        subrun.repetitions = 1;
        subrun.persist_spaces = None;
        subrun.read_only_spaces = Some(manifest.to_path_buf());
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
    use super::RunConfig;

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
        let read = config.for_read_subrun(manifest);
        let full = config.for_full_subrun();
        for subrun in [&ingest, &read, &full] {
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
