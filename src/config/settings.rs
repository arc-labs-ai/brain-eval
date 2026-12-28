//! Every run setting, declared once: its key, its command-line, environment
//! and TOML spellings, the domain value it becomes, its default and the
//! syntax every layer must respect.

use std::fmt;

/// The syntax a setting's raw value must have in every layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Nonempty text without control characters.
    Text,
    /// A nonnegative whole number.
    Integer,
    /// A finite decimal number.
    Float,
    /// `true` or `false`.
    Bool,
    /// A nonempty list: comma-separated text, or a TOML array of strings.
    List,
}

impl Kind {
    /// Check one raw scalar against the kind; lists are checked per item.
    ///
    /// # Errors
    /// Returns the reason the value is refused.
    pub fn check(self, value: &str) -> Result<(), &'static str> {
        let text = || !value.trim().is_empty() && !value.chars().any(char::is_control);
        match self {
            Self::Text | Self::List if text() => Ok(()),
            Self::Text | Self::List => Err("requires nonempty text without control characters"),
            Self::Integer if value.parse::<u64>().is_ok() => Ok(()),
            Self::Integer => Err("requires a whole number"),
            Self::Float if value.parse::<f64>().is_ok_and(f64::is_finite) => Ok(()),
            Self::Float => Err("requires a finite number"),
            Self::Bool if matches!(value, "true" | "false") => Ok(()),
            Self::Bool => Err("requires true or false"),
        }
    }
}

/// What a setting's value is beyond its syntax.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flag {
    /// An ordinary value.
    Plain,
    /// A value a methodology profile may pin.
    Profile,
    /// The name of an environment variable holding a secret; the value is
    /// bound once by the secret binder and never printed.
    Secret,
}

/// One declared setting.
#[derive(Debug)]
pub struct Setting {
    key: &'static str,
    cli: Option<&'static str>,
    toml: Option<&'static str>,
    kind: Kind,
    flag: Flag,
    domain: &'static str,
    default: Option<&'static str>,
    help: &'static str,
}

impl Setting {
    /// The table key, such as `select.limit`.
    #[must_use]
    pub const fn key(&self) -> &'static str {
        self.key
    }

    /// The command-line flag id, without the leading `--`.
    #[must_use]
    pub const fn cli(&self) -> Option<&'static str> {
        self.cli
    }

    /// The dotted TOML path, such as `select.limit`.
    #[must_use]
    pub const fn toml(&self) -> Option<&'static str> {
        self.toml
    }

    /// The environment variable: `BRAIN_EVAL_` and the key in upper case
    /// with dots as underscores.
    #[must_use]
    pub fn env(&self) -> String {
        format!(
            "BRAIN_EVAL_{}",
            self.key.to_ascii_uppercase().replace('.', "_")
        )
    }

    /// The raw syntax.
    #[must_use]
    pub const fn kind(&self) -> Kind {
        self.kind
    }

    /// Whether a methodology profile may supply the value.
    #[must_use]
    pub const fn profile(&self) -> bool {
        matches!(self.flag, Flag::Profile)
    }

    /// Whether the value names a secret's environment variable.
    #[must_use]
    pub const fn secret(&self) -> bool {
        matches!(self.flag, Flag::Secret)
    }

    /// The domain value the setting becomes.
    #[must_use]
    pub const fn domain(&self) -> &'static str {
        self.domain
    }

    /// The default raw value; `None` when the setting is optional, required
    /// or derived when the run is built.
    #[must_use]
    pub const fn default(&self) -> Option<&'static str> {
        self.default
    }

    /// One-line help.
    #[must_use]
    pub const fn help(&self) -> &'static str {
        self.help
    }
}

/// The setting declared under `key`.
#[must_use]
pub fn find(key: &str) -> Option<&'static Setting> {
    SETTINGS.iter().find(|setting| setting.key == key)
}

/// A setting refused while resolving a run, named by its table key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError {
    setting: String,
    reason: String,
}

impl ConfigError {
    /// `setting` refused for `reason`.
    #[must_use]
    pub fn new(setting: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            setting: setting.into(),
            reason: reason.into(),
        }
    }

    /// The table key of the refused setting.
    #[must_use]
    pub fn setting(&self) -> &str {
        &self.setting
    }
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.setting, self.reason)
    }
}

impl std::error::Error for ConfigError {}

macro_rules! table {
    ($($key:literal, $cli:expr, $toml:expr, $kind:ident, $flag:ident, $domain:literal, $default:expr, $help:literal;)+) => {
        /// Every run setting, in plan order.
        pub static SETTINGS: &[Setting] = &[$(Setting {
            key: $key,
            cli: $cli,
            toml: $toml,
            kind: Kind::$kind,
            flag: Flag::$flag,
            domain: $domain,
            default: $default,
            help: $help,
        }),+];
    };
}

// key, cli flag, TOML path, kind, flag, domain value, default, help.
// `bench` is the positional BENCH argument and the provider settings are
// given together as `--provider NAME=URL,key_env=VAR`, so neither has a flag
// of its own.
table! {
    "config", Some("config"), None, Text, Plain, "PathBuf", None, "TOML file of settings (default ./brain-eval.toml when present)";
    "profile", Some("profile"), Some("profile"), Text, Plain, "ProfilePin", None, "methodology profile pinning models, top_k and dataset digests (round11)";
    "bench", None, Some("bench"), Text, Plain, "Benchmark", Some("smoke"), "benchmark to run (the BENCH argument)";
    "data.dir", Some("datasets-dir"), Some("data.dir"), Text, Plain, "PathBuf", None, "dataset directory (default $HOME/brain-eval-datasets when the benchmark needs one)";
    "output.dir", Some("output-dir"), Some("output.dir"), Text, Plain, "PathBuf", Some("eval-reports"), "report directory";
    "output.runs_dir", Some("runs-dir"), Some("output.runs_dir"), Text, Plain, "PathBuf", Some("runs"), "durable run folders";
    "output.formats", Some("formats"), Some("output.formats"), List, Plain, "ReportFormats", Some("json,text,html"), "report formats: json, text, html";
    "brain.endpoint", Some("endpoint"), Some("brain.endpoint"), Text, Plain, "SocketAddr", None, "Brain data-plane IP:port (required)";
    "brain.namespace", Some("namespace"), Some("brain.namespace"), Text, Plain, "Namespace", None, "namespace the service delegation acts in (required)";
    "brain.service_space", Some("service-space"), Some("brain.service_space"), Text, Plain, "Uuid", None, "service space selector, a non-nil UUID (required)";
    "brain.data_token_env", Some("data-token-env"), Some("brain.data_token_env"), Text, Secret, "KeyEnv", None, "variable holding the data-plane token (required)";
    "brain.gateway_url", Some("gateway-url"), Some("brain.gateway_url"), Text, Plain, "Url", Some("http://127.0.0.1:8080"), "dashboard gateway; HTTPS or loopback HTTP";
    "brain.metrics_url", Some("metrics-url"), Some("brain.metrics_url"), Text, Plain, "Url", None, "Prometheus metrics URL";
    "brain.require_schema", Some("require-schema"), Some("brain.require_schema"), Bool, Plain, "bool", Some("false"), "require the namespace schema in preflight";
    "target", Some("target"), Some("target.kind"), Text, Plain, "RunTarget", Some("fresh"), "fresh[:service|dashboard] | existing:<ns>/<space> | recorded:<ns> | replay:<manifest>";
    "target.space_key_env", Some("space-key-env"), Some("target.space_key_env"), Text, Secret, "KeyEnv", None, "variable holding an existing space's key";
    "target.namespace_key_env", Some("namespace-key-env"), Some("target.namespace_key_env"), Text, Secret, "KeyEnv", None, "variable holding the dashboard namespace key";
    "target.record", Some("record"), Some("target.record"), Text, Plain, "ManifestPath", None, "record a fresh corpus's spaces to this manifest";
    "target.keep_space", Some("keep-space"), Some("target.keep_space"), Bool, Plain, "bool", Some("false"), "keep the spaces a fresh run creates instead of deleting them when it ends";
    "ingest", Some("ingest"), Some("ingest.turns"), Text, Plain, "IngestScope", Some("all"), "all | none | turns:<N>";
    "ingest.window", Some("ingest-window"), Some("ingest.window"), Integer, Plain, "NonZeroUsize", None, "writes in flight per space (default: Brain's resident bound shared by the run's spaces, else the space's lag budget)";
    "ingest.stall_timeout_secs", Some("ingest-stall-secs"), Some("ingest.stall_timeout_secs"), Integer, Plain, "NonZeroU32", None, "seconds the run may go without Brain acknowledging or settling any of its writes before a settlement wait fails (default 1200)";
    "ingest.bounds_url", Some("ingest-bounds-url"), Some("ingest.bounds_url"), Text, Plain, "Url", None, "Brain bounds URL (default derived from the endpoint when a token is set)";
    "ingest.bounds_token_env", Some("ingest-bounds-token-env"), Some("ingest.bounds_token_env"), Text, Secret, "KeyEnv", None, "variable holding the bounds token";
    "select.conversation", Some("conversation"), Some("select.conversation"), Text, Plain, "ConversationId", None, "score one conversation";
    "select.ids", Some("ids"), Some("select.ids"), List, Plain, "IdSet", None, "score these question ids";
    "select.types", Some("types"), Some("select.types"), List, Plain, "TypeSet", None, "score these question types";
    "select.offset", Some("offset"), Some("select.offset"), Integer, Plain, "usize", Some("0"), "matching questions skipped first";
    "select.limit", Some("limit"), Some("select.limit"), Text, Plain, "Limit", Some("3"), "N | all";
    "select.answerable", Some("answerable"), Some("select.answerable"), Bool, Plain, "Answerability", Some("false"), "score only questions the ingested turns answer";
    "scoring.mode", Some("scoring"), Some("scoring.mode"), Text, Plain, "ScoringMode", Some("full"), "full | retrieval | list";
    "scoring.judge", Some("judge"), Some("scoring.judge"), Text, Profile, "ModelId", None, "judge model (default the evaluator default, called only with an endpoint)";
    "scoring.synth", Some("synth"), Some("scoring.synth"), Text, Profile, "ModelId", None, "synthesis model (default as for the judge)";
    "providers.proxy.base_url", None, Some("providers.proxy.base_url"), Text, Plain, "ProviderBaseUrl", None, "proxy serving both dialects";
    "providers.proxy.key_env", None, Some("providers.proxy.key_env"), Text, Secret, "KeyEnv", None, "variable holding the proxy key";
    "providers.openai.base_url", None, Some("providers.openai.base_url"), Text, Plain, "ProviderBaseUrl", None, "OpenAI base (default the OpenAI API)";
    "providers.openai.key_env", None, Some("providers.openai.key_env"), Text, Secret, "KeyEnv", None, "variable holding the OpenAI key";
    "providers.anthropic.base_url", None, Some("providers.anthropic.base_url"), Text, Plain, "ProviderBaseUrl", None, "Anthropic base (default the Anthropic API)";
    "providers.anthropic.key_env", None, Some("providers.anthropic.key_env"), Text, Secret, "KeyEnv", None, "variable holding the Anthropic key";
    "read.checked", None, Some("read.checked"), Bool, Plain, "bool", Some("false"), "request checked relationship answers on the measured recall";
    "read.top_k", Some("top-k"), Some("read.top_k"), Integer, Profile, "NonZeroUsize", Some("10"), "maximum evidence passages per question (1–10)";
    "read.question_time", Some("question-time"), Some("read.question_time"), Bool, Plain, "bool", Some("true"), "send each recall the instant its question is asked, where the dataset defines one";
    "repeat.count", Some("repetitions"), Some("repeat.count"), Integer, Plain, "Repetition", Some("1"), "observations of the result";
    "repeat.scope", Some("repeat-scope"), Some("repeat.scope"), Text, Plain, "RepeatScope", Some("read"), "read | full";
    "repeat.tolerance", Some("tolerance"), Some("repeat.tolerance"), Float, Plain, "Tolerance", Some("0"), "accuracy spread the stability gate accepts";
    "run.arms", Some("arms"), Some("run.arms"), List, Plain, "ControlArms", None, "control arms run beside the measured one: none, oracle, shuffled";
    "run.question_error_limit", Some("question-error-limit"), Some("run.question_error_limit"), Integer, Plain, "NonZeroUsize", None, "stop after this many question errors";
    "scheduler.fallback", Some("concurrency"), Some("scheduler.fallback"), Integer, Plain, "NonZeroUsize", None, "permits for unset pools (default machine parallelism)";
    "scheduler.spaces_writing", None, Some("scheduler.spaces_writing"), Integer, Plain, "NonZeroUsize", None, "spaces ingesting at once";
    "scheduler.settle", None, Some("scheduler.settle"), Integer, Plain, "NonZeroUsize", None, "spaces settling at once";
    "scheduler.brain_reads", None, Some("scheduler.brain_reads"), Integer, Plain, "NonZeroUsize", None, "recalls in flight";
    "scheduler.llm", None, Some("scheduler.llm"), Integer, Plain, "NonZeroUsize", None, "model calls in flight";
    "scheduler.provider_rpm", None, Some("scheduler.provider_rpm"), Integer, Plain, "NonZeroUsize", None, "provider requests per minute";
    "scheduler.provider_tpm", None, Some("scheduler.provider_tpm"), Integer, Plain, "NonZeroUsize", None, "provider tokens per minute";
    "scheduler.latency_samples", Some("latency-samples"), Some("scheduler.latency_samples"), Integer, Plain, "usize", None, "serial recalls sampled for latency";
    "trace", Some("trace"), Some("trace"), List, Plain, "TraceSet", Some("write,stages"), "captures: write, stages, full, or none";
}
