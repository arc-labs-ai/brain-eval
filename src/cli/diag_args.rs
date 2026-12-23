//! Flags of the diagnostics: `diag probe`, `diag lanes` and `diag judge`.

use std::net::SocketAddr;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};

use clap::{Subcommand, ValueEnum};
use uuid::Uuid;

use super::system_args::DEFAULT_ENDPOINT;

/// One diagnostic.
#[derive(Debug, Subcommand)]
pub enum DiagCommand {
    /// One controlled write and read, or a staged per-stage run over BENCH,
    /// with a wanted-versus-got table per stage.
    Probe(ProbeArgs),
    /// Retrieval-only per-lane measurement over an already-ingested space.
    Lanes(LanesArgs),
    /// Measure the judge against a human-labelled gold set; no server.
    Judge(JudgeArgs),
}

/// `diag probe`.
#[derive(Debug, Clone, clap::Args)]
pub struct ProbeArgs {
    /// Benchmark for a staged run: smoke, locomo, beam, longmemeval-s, dmr; absent probes one write and read.
    #[arg(value_name = "BENCH")]
    bench: Option<String>,
    /// Brain data-plane address of a running server.
    #[arg(long, value_name = "ADDR", default_value = DEFAULT_ENDPOINT, conflicts_with = "self_boot")]
    endpoint: SocketAddr,
    /// Boot a throwaway brain:latest container instead of using a running server.
    #[arg(long)]
    self_boot: bool,
    /// Keep a self-booted server running afterwards for a reads-only rerun.
    #[arg(long, requires = "self_boot")]
    keep_server: bool,
    /// Read this already-ingested space instead of writing (staged run).
    #[arg(long, value_name = "UUID")]
    reuse_space: Option<Uuid>,
    /// Metrics port on the server host, used to drain writes before reading.
    #[arg(long, value_name = "PORT", default_value_t = 9091)]
    metrics_port: u16,
    /// Stop a staged run after this many questions.
    #[arg(long, value_name = "N")]
    max_questions: Option<NonZeroUsize>,
}

impl ProbeArgs {
    /// The staged benchmark, if any.
    #[must_use]
    pub fn bench(&self) -> Option<&str> {
        self.bench.as_deref()
    }

    /// The running server's address; `None` boots one.
    #[must_use]
    pub const fn endpoint(&self) -> Option<SocketAddr> {
        if self.self_boot {
            None
        } else {
            Some(self.endpoint)
        }
    }

    /// Whether a self-booted server is kept.
    #[must_use]
    pub const fn keep_server(&self) -> bool {
        self.keep_server
    }

    /// The space a reads-only staged run reads.
    #[must_use]
    pub fn reuse_space(&self) -> Option<[u8; 16]> {
        self.reuse_space.map(Uuid::into_bytes)
    }

    /// The metrics port on the server host.
    #[must_use]
    pub const fn metrics_port(&self) -> u16 {
        self.metrics_port
    }

    /// The staged question cap.
    #[must_use]
    pub fn max_questions(&self) -> Option<usize> {
        self.max_questions.map(NonZeroUsize::get)
    }
}

/// `diag lanes`.
#[derive(Debug, Clone, clap::Args)]
pub struct LanesArgs {
    /// The ingested space measured.
    #[arg(long, value_name = "UUID")]
    space: Uuid,
    /// Namespace the space lives in.
    #[arg(long, value_name = "NAMESPACE")]
    namespace: String,
    /// Brain data-plane address.
    #[arg(long, value_name = "ADDR", default_value = DEFAULT_ENDPOINT)]
    endpoint: SocketAddr,
    /// LoCoMo file (default locomo/locomo10.json under the datasets directory).
    #[arg(long, value_name = "FILE")]
    dataset: Option<PathBuf>,
    /// Memories recalled per question.
    #[arg(long, value_name = "N", default_value = "10")]
    top_k: NonZeroU32,
    /// Measurements per question.
    #[arg(long, value_name = "N", default_value = "3")]
    repeat: NonZeroUsize,
    /// Send each recall the instant its question is asked, as a run's
    /// measured arm does under `read.question_time`.
    #[arg(
        long,
        value_name = "BOOL",
        default_value = "true",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true"
    )]
    question_time: bool,
    /// Stop after this many questions.
    #[arg(long, value_name = "N")]
    max_questions: Option<usize>,
    /// Label written into the report file names.
    #[arg(long, value_name = "LABEL", default_value = "unlabelled")]
    label: String,
    /// Directory the report files are written to.
    #[arg(long, value_name = "DIR", default_value = ".")]
    out: PathBuf,
}

impl LanesArgs {
    /// The space measured.
    #[must_use]
    pub const fn space(&self) -> Uuid {
        self.space
    }

    /// Its namespace.
    #[must_use]
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    /// The server.
    #[must_use]
    pub const fn endpoint(&self) -> SocketAddr {
        self.endpoint
    }

    /// The dataset file named, if any.
    #[must_use]
    pub fn dataset(&self) -> Option<&Path> {
        self.dataset.as_deref()
    }

    /// Memories recalled per question.
    #[must_use]
    pub const fn top_k(&self) -> u32 {
        self.top_k.get()
    }

    /// Measurements per question.
    #[must_use]
    pub const fn repeat(&self) -> usize {
        self.repeat.get()
    }

    /// Whether each recall carries the instant its question is asked.
    #[must_use]
    pub const fn question_time(&self) -> bool {
        self.question_time
    }

    /// The question cap.
    #[must_use]
    pub const fn max_questions(&self) -> Option<usize> {
        self.max_questions
    }

    /// The report label.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The report directory.
    #[must_use]
    pub fn out(&self) -> &Path {
        &self.out
    }
}

/// Which judge `diag judge` measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum JudgeTarget {
    /// The LLM judge (needs the live-llm build and a model key).
    Llm,
    /// The heuristic judge.
    Heuristic,
}

/// The agreement a judge must reach; all three bounds or none.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JudgeGate {
    /// Smallest accepted raw agreement.
    pub min_agreement: f64,
    /// Smallest accepted Cohen's kappa.
    pub min_kappa: f64,
    /// Largest accepted leniency bias.
    pub max_bias: f64,
}

/// `diag judge`.
#[derive(Debug, Clone, clap::Args)]
pub struct JudgeArgs {
    /// Human-labelled gold set, one JSON object per line.
    #[arg(value_name = "GOLD_JSONL")]
    gold: PathBuf,
    /// The judge measured.
    #[arg(long, value_enum, default_value = "llm")]
    judge: JudgeTarget,
    /// Print the report as JSON.
    #[arg(long)]
    json: bool,
    /// Gate: smallest raw agreement (needs --min-kappa and --max-bias).
    #[arg(long, value_name = "F", requires_all = ["min_kappa", "max_bias"])]
    min_agreement: Option<f64>,
    /// Gate: smallest Cohen's kappa (needs --min-agreement and --max-bias).
    #[arg(long, value_name = "F", requires_all = ["min_agreement", "max_bias"])]
    min_kappa: Option<f64>,
    /// Gate: largest leniency bias (needs --min-agreement and --min-kappa).
    #[arg(long, value_name = "F", requires_all = ["min_agreement", "min_kappa"])]
    max_bias: Option<f64>,
}

impl JudgeArgs {
    /// The gold set.
    #[must_use]
    pub fn gold(&self) -> &Path {
        &self.gold
    }

    /// The judge measured.
    #[must_use]
    pub const fn target(&self) -> JudgeTarget {
        self.judge
    }

    /// Whether the report prints as JSON.
    #[must_use]
    pub const fn json(&self) -> bool {
        self.json
    }

    /// The gate, when all three bounds are given.
    #[must_use]
    pub fn gate(&self) -> Option<JudgeGate> {
        Some(JudgeGate {
            min_agreement: self.min_agreement?,
            min_kappa: self.min_kappa?,
            max_bias: self.max_bias?,
        })
    }
}
