//! Run-time configuration — endpoint, smoke-mode caps, output paths,
//! reporter selection. Also the env-var parser so an operator can
//! drive a run from a shell.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::client::auth::{
    KeyMinter, Secret, DEFAULT_ADMIN_PORT, DEFAULT_NAMESPACE, ENV_ADMIN_PORT, ENV_ADMIN_SECRET,
    ENV_NAMESPACE,
};

/// Output format selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReporterKind {
    /// Machine-readable JSON.
    Json,
    /// ASCII-table text summary.
    Text,
    /// Self-contained HTML page (all CSS inlined, no external requests).
    Html,
}

/// Completion policy for benchmark ENCODE requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum IngestWaitMode {
    /// Wait for embedding and index insertion before acknowledging the write.
    #[default]
    Derived,
    /// Return after the durable write acknowledgement, before derivation.
    Ack,
}

impl IngestWaitMode {
    /// Stable identifier recorded in benchmark reports.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Derived => "derived",
            Self::Ack => "ack",
        }
    }
}

/// Parse `BRAIN_EVAL_INGEST_WAIT`; invalid or unset values preserve the
/// correctness-first derived default.
#[must_use]
pub fn parse_ingest_wait(value: Option<&str>) -> IngestWaitMode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("ack") => IngestWaitMode::Ack,
        _ => IngestWaitMode::Derived,
    }
}

/// Opt into retrieval-only runs. See [`RunConfig::retrieval_only`].
const ENV_RETRIEVAL_ONLY: &str = "BRAIN_EVAL_RETRIEVAL_ONLY";

/// Controls ingest-time SUBSCRIBE stage completion observation.
pub const ENV_STAGE_SUBSCRIBE: &str = "BRAIN_EVAL_STAGE_SUBSCRIBE";

/// Escape hatch for reusing an unfingerprinted space manifest. See
/// [`RunConfig::allow_unverified_spaces`].
pub const ENV_ALLOW_UNVERIFIED_SPACES: &str = "BRAIN_EVAL_ALLOW_UNVERIFIED_SPACES";

/// Whether `var` is set to an affirmative value.
///
/// Absent, empty, and anything unrecognised all read as off: a safety
/// default must not be disabled by a typo.
fn env_flag(var: &str) -> bool {
    matches!(
        std::env::var(var)
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Retrieval control arm used to bracket the measured system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalArm {
    /// The normal benchmark retrieval path.
    Measured,
    /// No retrieved memories; establishes the no-memory floor.
    None,
    /// Gold-evidence retrieval; establishes the answer-model ceiling.
    Oracle,
    /// Retrieval of another instance's evidence; proves the metric responds
    /// to irrelevant context rather than rewarding answer-model priors.
    Shuffled,
}

impl EvalArm {
    /// Return the arm's stable string identifier, used in report JSON and accepted in `BRAIN_EVAL_ARMS`.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::None => "none",
            Self::Oracle => "oracle",
            Self::Shuffled => "shuffled",
        }
    }
}

/// Parse `BRAIN_EVAL_ARMS`. An unset or empty value selects the existing
/// measured path; an explicit list selects exactly those arms.
#[must_use]
pub fn parse_arms(value: Option<&str>) -> Vec<EvalArm> {
    let mut arms = Vec::new();
    if let Some(value) = value {
        for token in value.split(',').map(|s| s.trim().to_ascii_lowercase()) {
            let arm = match token.as_str() {
                "none" => Some(EvalArm::None),
                "oracle" => Some(EvalArm::Oracle),
                "shuffled" => Some(EvalArm::Shuffled),
                "measured" | "real" => Some(EvalArm::Measured),
                _ => None,
            };
            if let Some(arm) = arm {
                if !arms.contains(&arm) {
                    arms.push(arm);
                }
            }
        }
    }
    if arms.is_empty() {
        arms.push(EvalArm::Measured);
    }
    arms
}

/// Server-side ceiling on RECALL `max_results`, mirroring brain-db's
/// `MAX_RECALL_RESULTS`.
///
/// The server CLAMPS an over-cap `max_results` to this value rather than
/// refusing the request — the refusal (`TopKOutOfRange`) was deleted. A
/// clamp is invisible to the client, so a harness that asked for more than
/// the ceiling would label its metrics with a `k` the server never served
/// and record that `k` in the run report. [`RunConfig::from_env`] clamps
/// here instead, so the configured cap is always the one actually honoured.
pub const MAX_RECALL_RESULTS: u32 = 1000;

/// Answer-model context window used by formal runs.
pub const ANSWER_WINDOW_TOKENS: u32 = 128_000;
/// Tokens reserved for the answer model's own output, so they cannot be spent
/// on retrieved context.
pub const ANSWER_OUTPUT_RESERVED_TOKENS: u32 = 8_192;
/// Headroom kept back so a tokenizer disagreement cannot overflow the window.
pub const ANSWER_SAFETY_RESERVED_TOKENS: u32 = 2_048;
/// Tokens left for retrieved candidates after output and safety reservations.
pub const ANSWER_INPUT_BUDGET_TOKENS: u32 =
    ANSWER_WINDOW_TOKENS - ANSWER_OUTPUT_RESERVED_TOKENS - ANSWER_SAFETY_RESERVED_TOKENS;

/// Git identity of the code that produced a report.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PipelineCodeProvenance {
    /// Commit checked out when the run started, or an explicit unknown value.
    pub git_commit: String,
    /// Whether tracked or untracked working-tree changes were present.
    pub dirty: bool,
}

/// Read the repository identity without making the run depend on build-time
/// environment variables.
#[must_use]
pub fn pipeline_code_provenance() -> PipelineCodeProvenance {
    let commit = Command::new("git")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "unknown".to_owned());
    let status = Command::new("git")
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .map_or_else(
            || None,
            |output| {
                if output.status.success() {
                    Some(output.stdout)
                } else {
                    None
                }
            },
        );
    pipeline_code_provenance_from_status(commit, status.as_deref())
}

fn pipeline_code_provenance_from_status(
    commit: String,
    status: Option<&[u8]>,
) -> PipelineCodeProvenance {
    PipelineCodeProvenance {
        git_commit: commit,
        dirty: status.is_none_or(|bytes| !bytes.is_empty()),
    }
}

#[cfg(test)]
mod provenance_tests {
    use super::pipeline_code_provenance_from_status;

    #[test]
    fn dirty_working_tree_is_recorded_as_dirty() {
        let provenance =
            pipeline_code_provenance_from_status("abc".to_owned(), Some(b" M src/lib.rs"));
        assert!(provenance.dirty);
    }
}

/// Default number of repetitions used by the stability gate.
///
/// Three is enough to SEE the spread and not enough to bound it. Measured on
/// LoCoMo (`reports/conv26-llmjudge{,2,3}`), three read-only repetitions over
/// one persisted corpus scored 0.6281 / 0.6482 / 0.6734 — a 0.045 spread with
/// nothing an operator chose differing between them. A figure built from three
/// observations therefore reports an observed range, not an interval; see
/// [`crate::bench::score::stats::MIN_BAND_REPETITIONS`] for the count an
/// interval needs and why. Three is the default anyway because it is the
/// cheapest count that cannot report a spread of zero by construction.
pub const DEFAULT_REPETITIONS: usize = 3;

/// Default permitted movement between identical repetitions.
///
/// Zero: the gate's question is "did repeating the identical protocol
/// reproduce the identical number", and any non-zero tolerance answers a
/// different, weaker question that the operator has to choose deliberately.
pub const DEFAULT_STABILITY_TOLERANCE: f64 = 0.0;

/// Whether repeated stability observations reuse one corpus or rebuild it.
///
/// The distinction is the whole value of the figure, not a performance knob.
/// [`Self::Read`] holds the corpus fixed and varies only retrieval and
/// scoring, so it bounds READ variance; [`Self::Full`] re-ingests per
/// repetition, so it also bounds the corpus the extractors happened to build.
/// On LoCoMo the read-only spread alone is 0.045 accuracy, which is already
/// wider than most retrieval changes worth making — so a `Read`-scope band is
/// useful, but it is a floor on the real spread and must never be quoted as
/// reproducibility. Only [`Self::Full`] bounds that.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RepeatScope {
    /// Repeat reads over one ingested corpus.
    #[default]
    Read,
    /// Repeat ingest and reads, including corpus-building variance.
    Full,
}

impl RepeatScope {
    /// Stable identifier recorded in benchmark reports.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Full => "full",
        }
    }

    /// Heading that identifies exactly what the stability gate bounds.
    ///
    /// The per-figure verdict wording lives with the report assembly, in
    /// `crate::bench::report::stability::stability_verdict_label`. There was a
    /// second copy of it here that no renderer called and whose Read/stable
    /// arm read "stable — read repetitions only" where the live one reads "do
    /// not quote as reproducible": two verdicts for one state, one of them
    /// quotable. Keep one.
    #[must_use]
    pub const fn stability_heading(self) -> &'static str {
        match self {
            Self::Read => "Stability gate (read repetitions over a single ingest)",
            Self::Full => "Stability gate (full ingest and read repetitions)",
        }
    }
}

/// Parse `BRAIN_EVAL_REPEAT_SCOPE`; invalid or unset values preserve the
/// read-only repetition default.
#[must_use]
pub fn parse_repeat_scope(value: Option<&str>) -> RepeatScope {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("full") => RepeatScope::Full,
        _ => RepeatScope::Read,
    }
}

/// Clamp a requested RECALL cap to [`MAX_RECALL_RESULTS`], warning when it
/// has to.
///
/// Warn rather than fail: the run is still valid, just at a smaller cap than
/// asked for. Silence would be the bug — the server clamps without saying so,
/// which is precisely what makes an unclamped request a wrong *reported*
/// number rather than an error.
///
/// Crate-visible because the scale recall probe
/// (`crate::blackbox::scale::recall`) applies the same clamp to the `top_k`
/// it labels its metrics with. Two implementations of one ceiling would be
/// free to drift.
pub(crate) fn clamp_top_k(requested: u32) -> u32 {
    if requested > MAX_RECALL_RESULTS {
        tracing::warn!(
            requested,
            ceiling = MAX_RECALL_RESULTS,
            "BRAIN_EVAL_TOP_K exceeds the server's RECALL ceiling; clamping \
             (the server would clamp silently)"
        );
        return MAX_RECALL_RESULTS;
    }
    requested
}

/// Runtime configuration for [`crate::bench::EvalRunner::run`].
#[derive(Debug, Clone)]
pub struct RunConfig {
    /// Retrieval arms to execute. The measured arm is always included.
    pub arms: Vec<EvalArm>,
    /// Brain-server endpoint the harness connects to.
    pub endpoint: SocketAddr,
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
    /// clamps to [`MAX_RECALL_RESULTS`] — the server clamps an over-cap
    /// value silently, so an unclamped one here would be a reported number
    /// the server never honoured.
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
    /// Reuse a space manifest that carries NO corpus fingerprint.
    /// `BRAIN_EVAL_ALLOW_UNVERIFIED_SPACES`, default off.
    ///
    /// Every manifest written before
    /// [`CorpusFingerprint`](crate::bench::space_manifest::CorpusFingerprint)
    /// existed is in this state, and its space ids resolve perfectly: the
    /// questions come from the dataset on disk now, the haystack came from
    /// whatever an earlier process wrote then, and nothing in the file
    /// relates the two. A read-only run over such a manifest publishes a
    /// freshly computed `DatasetBundle.sha256` as though the answers came
    /// off those bytes.
    ///
    /// So the default is refusal, and this knob is an explicit, logged
    /// override for the operator who KNOWS the corpus is right — not a
    /// convenience. It cannot waive a fingerprint that is present and
    /// DIFFERENT; only the absence of one.
    pub allow_unverified_spaces: bool,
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
    /// When true, after each conversation's drain barrier completes,
    /// enumerate that conversation's memories via `MEMORY_LIST` on the same
    /// authenticated space, print a summary, and assert the listed count is
    /// > 0. `BRAIN_EVAL_VERIFY_MEMORY_LIST`.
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

/// Conversations in flight when nothing is configured.
///
/// Chosen to overlap latency without becoming a load test of the server the
/// eval is supposed to be measuring: a benchmark that saturates the box
/// reports its own queueing delay as Brain's latency. Raise it for a
/// dedicated host; set `1` to go back to strict sequence.
pub const DEFAULT_CONCURRENCY: usize = 8;

/// Observed aggregate derivation ceiling, in memories per minute, on the
/// engine used for the benchmark estimate. This came from the measured
/// full-run ceiling of approximately 33 memories/minute, so it is an
/// estimate rather than a server guarantee.
pub const MEASURED_INGEST_THROUGHPUT_MEMORIES_PER_MINUTE: f64 = 33.0;

/// Observed per-conversation derivation rate, in memories per minute, when a
/// conversation is running alone. This came from the approximately 3.3
/// memories/minute sequential tail observed in the four-hour LoCoMo run.
pub const MEASURED_SEQUENTIAL_INGEST_RATE_MEMORIES_PER_MINUTE: f64 = 3.3;

/// Estimate ingest time while accounting for the final conversations that
/// remain after the concurrency slots have filled. The selected conversations
/// are treated as equal-sized because only their aggregate turn count is
/// available to the preflight; a missing or empty workload has no estimate.
#[must_use]
pub fn estimate_ingest_minutes(
    memories: usize,
    conversations: usize,
    concurrency: usize,
) -> Option<f64> {
    if memories == 0 || conversations == 0 || concurrency == 0 {
        return None;
    }

    let average_memories = memories as f64 / conversations as f64;
    let mut remaining = conversations;
    let mut minutes = 0.0;
    while remaining > 0 {
        let active = remaining.min(concurrency);
        let throughput = (active as f64 * MEASURED_SEQUENTIAL_INGEST_RATE_MEMORIES_PER_MINUTE)
            .min(MEASURED_INGEST_THROUGHPUT_MEMORIES_PER_MINUTE);
        minutes += average_memories * active as f64 / throughput;
        remaining -= active;
    }
    Some(minutes)
}

/// Clamp a configured concurrency into the usable range.
///
/// `0` is meaningless (no work would ever run) and is treated as "unset" →
/// the default, rather than hanging or silently doing nothing.
#[must_use]
pub fn normalize_concurrency(requested: usize) -> usize {
    if requested == 0 {
        DEFAULT_CONCURRENCY
    } else {
        requested
    }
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
            allow_unverified_spaces: env_flag(ENV_ALLOW_UNVERIFIED_SPACES),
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

    /// A [`KeyMinter`] for this run's endpoint, namespace, and admin plane.
    /// Used to mint per-space data-plane keys before connecting.
    #[must_use]
    pub fn key_minter(&self) -> KeyMinter {
        KeyMinter::new(
            format!("http://{}:{}", self.endpoint.ip(), self.admin_port),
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
        let allow_unverified_spaces = env_flag(ENV_ALLOW_UNVERIFIED_SPACES);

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
            allow_unverified_spaces,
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

#[cfg(test)]
mod tests {
    use super::RunConfig;
    use super::{
        clamp_top_k, parse_arms, parse_ingest_wait, parse_repeat_scope, EvalArm, IngestWaitMode,
        RepeatScope, MAX_RECALL_RESULTS,
    };

    #[test]
    fn ingest_estimate_models_the_concurrency_tail() {
        let with_tail = super::estimate_ingest_minutes(1_000, 10, 8)
            .expect("non-empty workload has an estimate");
        let without_tail = super::estimate_ingest_minutes(1_000, 10, 10)
            .expect("non-empty workload has an estimate");
        assert!(with_tail > without_tail);
    }

    #[test]
    fn ingest_estimate_is_unavailable_without_turns_or_conversations() {
        assert_eq!(super::estimate_ingest_minutes(0, 10, 8), None);
        assert_eq!(super::estimate_ingest_minutes(100, 0, 8), None);
    }

    #[test]
    fn arm_selection_always_keeps_measured_first_and_deduplicates() {
        assert_eq!(
            parse_arms(Some("oracle,none,oracle,shuffled")),
            vec![EvalArm::Oracle, EvalArm::None, EvalArm::Shuffled]
        );
        assert_eq!(parse_arms(None), vec![EvalArm::Measured]);
    }

    #[test]
    fn an_over_cap_top_k_is_clamped_to_the_ceiling() {
        // The server clamps instead of refusing (`TopKOutOfRange` was
        // deleted), so an unclamped value would reach the run report as a
        // `k` that was never served.
        assert_eq!(clamp_top_k(MAX_RECALL_RESULTS + 1), MAX_RECALL_RESULTS);
        assert_eq!(clamp_top_k(50_000), MAX_RECALL_RESULTS);
    }

    #[test]
    fn a_within_cap_top_k_is_passed_through_unchanged() {
        assert_eq!(clamp_top_k(0), 0);
        assert_eq!(clamp_top_k(50), 50);
        assert_eq!(clamp_top_k(MAX_RECALL_RESULTS), MAX_RECALL_RESULTS);
    }

    #[test]
    fn default_top_k_is_the_formal_leaderboard_cap() {
        let endpoint = "127.0.0.1:8080".parse().expect("endpoint");
        assert_eq!(RunConfig::default_for(endpoint).max_results, 100);
    }

    #[test]
    fn ingest_wait_defaults_to_derived_and_accepts_ack() {
        assert_eq!(parse_ingest_wait(None), IngestWaitMode::Derived);
        assert_eq!(parse_ingest_wait(Some("derived")), IngestWaitMode::Derived);
        assert_eq!(parse_ingest_wait(Some(" ack ")), IngestWaitMode::Ack);
        assert_eq!(parse_ingest_wait(Some("unknown")), IngestWaitMode::Derived);
    }

    #[test]
    fn repeat_scope_defaults_to_read_and_accepts_full() {
        assert_eq!(parse_repeat_scope(None), RepeatScope::Read);
        assert_eq!(parse_repeat_scope(Some(" read ")), RepeatScope::Read);
        assert_eq!(parse_repeat_scope(Some("FULL")), RepeatScope::Full);
        assert_eq!(parse_repeat_scope(Some("unknown")), RepeatScope::Read);
    }

    #[test]
    fn repeat_scope_heading_states_what_is_covered() {
        assert!(RepeatScope::Read
            .stability_heading()
            .contains("single ingest"));
        assert!(RepeatScope::Full
            .stability_heading()
            .contains("full ingest"));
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
}
