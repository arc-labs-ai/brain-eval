//! Read access to a built configuration.

use std::net::SocketAddr;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::Path;
use std::sync::Arc;

use reqwest::Url;
use uuid::Uuid;

use super::{Connection, Execution, Files, IngestTuning, RunConfig};
use crate::bench::config::{EvalArm, ReporterKind};
use crate::bench::core::benchmark::Benchmark;
use crate::client::Secret;
use crate::config::resolver::Provenance;
use crate::config::Redactor;
use crate::domain::{
    HttpUrl, KeyEnv, Methodology, Namespace, ProviderSet, Repetition, RunTarget, ScoringMode,
    Selection, TraceSet,
};
use crate::engine::PoolConfig;
use crate::report::CompetitorBaselines;

impl RunConfig {
    /// Where the run connects.
    #[must_use]
    pub const fn connection(&self) -> &Connection {
        &self.connection
    }

    /// The benchmark run.
    #[must_use]
    pub const fn benchmark(&self) -> &Arc<dyn Benchmark> {
        &self.benchmark
    }

    /// The benchmark's comparator baselines.
    #[must_use]
    pub const fn competitors(&self) -> CompetitorBaselines {
        self.competitors
    }

    /// The methodology profile, if one was named.
    #[must_use]
    pub fn profile(&self) -> Option<&str> {
        self.profile.as_ref().map(|profile| profile.name())
    }

    /// The dataset SHA-256 the profile pins for the benchmark run.
    #[must_use]
    pub fn dataset_pin(&self) -> Option<&str> {
        self.profile
            .as_ref()
            .and_then(|profile| profile.dataset_pin(self.benchmark.id()))
    }

    /// What the run reads and writes.
    #[must_use]
    pub const fn target(&self) -> &RunTarget {
        &self.target
    }

    /// The questions scored.
    #[must_use]
    pub const fn selection(&self) -> &Selection {
        &self.selection
    }

    /// How often the result is observed.
    #[must_use]
    pub const fn repetition(&self) -> &Repetition {
        &self.repetition
    }

    /// The configured provider endpoints.
    #[must_use]
    pub const fn providers(&self) -> &ProviderSet {
        &self.providers
    }

    /// How reads are scored.
    #[must_use]
    pub const fn scoring(&self) -> &ScoringMode {
        &self.scoring
    }

    /// The captures beside the scores.
    #[must_use]
    pub const fn trace(&self) -> TraceSet {
        self.trace
    }

    /// Memories recalled per question.
    #[must_use]
    pub const fn top_k(&self) -> NonZeroUsize {
        self.top_k
    }

    /// Whether each recall carries the instant its question is asked, for a
    /// question whose dataset defines one.
    #[must_use]
    pub const fn sends_question_time(&self) -> bool {
        self.question_time
    }

    /// Whether the checked relationship opt-in was enabled.
    #[must_use]
    pub const fn checked_recall(&self) -> bool {
        self.checked_recall
    }

    /// The hashed methodology.
    #[must_use]
    pub const fn methodology(&self) -> &Methodology {
        &self.methodology
    }

    /// The methodology hash two runs must share to be compared.
    #[must_use]
    pub fn profile_sha256(&self) -> String {
        self.methodology.profile_sha256()
    }

    /// Write admission and waiting.
    #[must_use]
    pub const fn ingest(&self) -> &IngestTuning {
        &self.ingest
    }

    /// Pool limits and question error budget.
    #[must_use]
    pub const fn execution(&self) -> &Execution {
        &self.execution
    }

    /// Dataset, report and run-folder locations.
    #[must_use]
    pub const fn files(&self) -> &Files {
        &self.files
    }

    /// The secret bound for `name`; only variables of active roles are bound.
    #[must_use]
    pub fn secret(&self, name: &KeyEnv) -> Option<&Secret> {
        self.secrets.get(name)
    }

    /// Removes every bound secret value from output.
    #[must_use]
    pub const fn redactor(&self) -> &Redactor {
        &self.redactor
    }

    /// The value and origin of every setting resolved.
    #[must_use]
    pub const fn provenance(&self) -> &Provenance {
        &self.provenance
    }
}

impl Connection {
    /// The Brain data-plane address.
    #[must_use]
    pub const fn endpoint(&self) -> SocketAddr {
        self.endpoint
    }

    /// The namespace the service delegation acts in.
    #[must_use]
    pub const fn namespace(&self) -> &Namespace {
        &self.namespace
    }

    /// The service space selector.
    #[must_use]
    pub const fn service_space(&self) -> Uuid {
        self.service_space
    }

    /// Variable holding the data-plane token.
    #[must_use]
    pub const fn data_token_env(&self) -> &KeyEnv {
        &self.data_token_env
    }

    /// The dashboard gateway.
    #[must_use]
    pub const fn gateway_url(&self) -> &HttpUrl {
        &self.gateway_url
    }

    /// The metrics scrape URL.
    #[must_use]
    pub fn metrics_url(&self) -> Option<&Url> {
        self.metrics_url.as_ref().map(HttpUrl::as_url)
    }

    /// Whether preflight requires the namespace schema.
    #[must_use]
    pub const fn require_schema(&self) -> bool {
        self.require_schema
    }
}

impl Files {
    /// The dataset directory, when the benchmark reads one.
    #[must_use]
    pub fn datasets_dir(&self) -> Option<&Path> {
        self.datasets_dir.as_deref()
    }

    /// The report directory.
    #[must_use]
    pub fn output_dir(&self) -> &Path {
        &self.output_dir
    }

    /// The durable run folders.
    #[must_use]
    pub fn runs_dir(&self) -> &Path {
        &self.runs_dir
    }

    /// The report formats written.
    #[must_use]
    pub fn formats(&self) -> &[ReporterKind] {
        &self.formats
    }
}

impl IngestTuning {
    /// Writes in flight per space; `None` takes Brain's bounds, else the
    /// machine's.
    #[must_use]
    pub const fn window(&self) -> Option<NonZeroUsize> {
        self.window
    }

    /// Seconds the run may go without Brain acknowledging or settling any
    /// of its writes before a settlement wait fails.
    #[must_use]
    pub const fn stall_timeout_secs(&self) -> NonZeroU32 {
        self.stall_timeout_secs
    }

    /// Where Brain advertises its bounds.
    #[must_use]
    pub fn bounds_url(&self) -> Option<&Url> {
        self.bounds_url.as_ref().map(HttpUrl::as_url)
    }

    /// Variable holding the bounds token.
    #[must_use]
    pub const fn bounds_token_env(&self) -> Option<&KeyEnv> {
        self.bounds_token_env.as_ref()
    }
}

impl Execution {
    /// The configured pool limits.
    #[must_use]
    pub const fn pools(&self) -> PoolConfig {
        self.pools
    }

    /// Permits for each pool left unset.
    #[must_use]
    pub const fn fallback(&self) -> NonZeroUsize {
        self.fallback
    }

    /// The retrieval arms run: the measured arm first, then the controls.
    #[must_use]
    pub fn arms(&self) -> &[EvalArm] {
        &self.arms
    }

    /// Question errors tolerated before the run stops.
    #[must_use]
    pub const fn question_error_limit(&self) -> Option<NonZeroUsize> {
        self.question_error_limit
    }
}
