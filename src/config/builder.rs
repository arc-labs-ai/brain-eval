//! Builds a run's configuration from resolved settings. Each setting becomes
//! its domain value once, the domain constructors hold the cross-field
//! invariants, and secrets are bound last, only for the roles the run uses.
//! A [`RunConfig`] is built only here, so its values were validated together.

mod access;
mod outputs;
mod steps;

use std::fmt::Display;
use std::net::SocketAddr;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;

use ::toml::Value;
use uuid::Uuid;

use super::layers::{current_prompts, CliLayer, EnvLayer, Origin, ProfileLayer, Raw, TomlLayer};
use super::resolver::{Provenance, Resolved, Resolver};
use super::secrets::{SecretBinder, Secrets};
use super::settings::{find, ConfigError};
use super::{resolve_benchmark, Redactor};
use crate::bench::config::{EvalArm, ReporterKind};
use crate::bench::core::benchmark::Benchmark;
use crate::domain::{
    HttpUrl, KeyEnv, Methodology, Namespace, Provider, ProviderSet, Provisioning, RepeatScope,
    Repetition, RepetitionError, RunTarget, ScoringError, ScoringMode, Selection, SelectionError,
    TargetError, Tolerance, Trace, TraceError, TraceSet,
};
use crate::engine::PoolConfig;
use crate::report::CompetitorBaselines;

/// The settings file read when no `config` setting names one.
pub const PROJECT_FILE: &str = "brain-eval.toml";

const MAX_BENCHMARK_PASSAGES: usize = 10;

macro_rules! refusal {
    ($($error:ty),+) => {$(
        impl From<$error> for ConfigError {
            fn from(error: $error) -> Self {
                Self::new(error.setting(), error.to_string())
            }
        }
    )+};
}

refusal!(
    TargetError,
    SelectionError,
    RepetitionError,
    ScoringError,
    TraceError
);

/// Where the run connects.
#[derive(Debug, Clone)]
pub struct Connection {
    endpoint: SocketAddr,
    namespace: Namespace,
    service_space: Uuid,
    data_token_env: KeyEnv,
    gateway_url: HttpUrl,
    metrics_url: Option<HttpUrl>,
    require_schema: bool,
}

/// Where the run reads datasets and writes reports and run folders.
#[derive(Debug, Clone)]
pub struct Files {
    datasets_dir: Option<PathBuf>,
    output_dir: PathBuf,
    runs_dir: PathBuf,
    formats: Vec<ReporterKind>,
}

/// How writes are admitted and awaited.
#[derive(Debug, Clone)]
pub struct IngestTuning {
    window: Option<NonZeroUsize>,
    stall_timeout_secs: NonZeroU32,
    bounds_url: Option<HttpUrl>,
    bounds_token_env: Option<KeyEnv>,
}

/// How much work runs at once, and which retrieval arms run.
#[derive(Clone)]
pub struct Execution {
    pools: PoolConfig,
    fallback: NonZeroUsize,
    arms: Vec<EvalArm>,
    question_error_limit: Option<NonZeroUsize>,
}

/// A run's configuration: immutable, built once, with secrets bound for its
/// active roles and the origin of every setting recorded.
pub struct RunConfig {
    connection: Connection,
    benchmark: Arc<dyn Benchmark>,
    competitors: CompetitorBaselines,
    profile: Option<ProfileLayer>,
    target: RunTarget,
    selection: Selection,
    repetition: Repetition,
    providers: ProviderSet,
    scoring: ScoringMode,
    trace: TraceSet,
    top_k: NonZeroUsize,
    question_time: bool,
    checked_recall: bool,
    methodology: Methodology,
    ingest: IngestTuning,
    execution: Execution,
    files: Files,
    secrets: Secrets,
    redactor: Redactor,
    provenance: Provenance,
}

/// Resolve and build the run configuration from the command-line and
/// environment layers, the TOML file they name (else `project` when it
/// exists) and the profile the layers name.
///
/// # Errors
/// Refuses the first setting that is invalid alone or with the others, and
/// a secret variable that is unset or invalid.
pub fn resolve_run(
    cli: &CliLayer,
    env: &EnvLayer,
    project: Option<&Path>,
) -> Result<RunConfig, ConfigError> {
    let file = settings_file(cli, env, project)?;
    let toml = file
        .as_ref()
        .map(|(path, _)| TomlLayer::load(path))
        .transpose()?;
    let config = file.map(|(path, origin)| (Value::String(path.display().to_string()), origin));
    resolve_layers(cli, env, toml.as_ref(), config)
}

/// Resolve a run from a recorded settings file alone: no command-line value
/// and no setting variable applies; secrets are read through `env`.
///
/// # Errors
/// As [`resolve_run`].
pub fn resolve_recorded(toml: &TomlLayer, env: &EnvLayer) -> Result<RunConfig, ConfigError> {
    resolve_layers(&CliLayer::default(), env, Some(toml), None)
}

/// The root of the durable run folders: `output.runs_dir` from the command
/// line, the environment or the settings file, else its default.
///
/// # Errors
/// Refuses an unreadable settings file and an invalid value.
pub fn runs_dir(
    cli: &CliLayer,
    env: &EnvLayer,
    project: Option<&Path>,
) -> Result<PathBuf, ConfigError> {
    let toml = settings_file(cli, env, project)?
        .map(|(path, _)| TomlLayer::load(&path))
        .transpose()?;
    let resolved = Resolver::new(cli, env, toml.as_ref(), None)
        .lookup("output.runs_dir")?
        .ok_or_else(|| ConfigError::new("output.runs_dir", "is required"))?;
    Ok(PathBuf::from(single(&resolved, "output.runs_dir")?))
}

/// The settings file the `config` setting names, else `project` when it
/// exists, with the origin of the choice.
fn settings_file(
    cli: &CliLayer,
    env: &EnvLayer,
    project: Option<&Path>,
) -> Result<Option<(PathBuf, Origin)>, ConfigError> {
    if let Some(path) = Resolver::new(cli, env, None, None).lookup("config")? {
        return Ok(Some((
            PathBuf::from(single(&path, "config")?),
            path.origin().clone(),
        )));
    }
    match project {
        Some(project) if TomlLayer::exists(project)? => {
            Ok(Some((project.to_path_buf(), Origin::Default)))
        }
        _ => Ok(None),
    }
}

fn resolve_layers(
    cli: &CliLayer,
    env: &EnvLayer,
    toml: Option<&TomlLayer>,
    config: Option<(Value, Origin)>,
) -> Result<RunConfig, ConfigError> {
    let profile = Resolver::new(cli, env, toml, None)
        .lookup("profile")?
        .map(|name| ProfileLayer::named(single(&name, "profile")?))
        .transpose()?;
    let mut builder = Builder {
        resolver: Resolver::new(cli, env, toml, profile.as_ref()),
        env,
        provenance: Provenance::default(),
    };
    if let Some((path, origin)) = config {
        builder.provenance.record("config", path, origin);
    }
    builder.build(profile.as_ref())
}

fn single<'r>(resolved: &'r Resolved<Raw>, key: &str) -> Result<&'r str, ConfigError> {
    resolved
        .value()
        .text()
        .ok_or_else(|| ConfigError::new(key, "requires a single value"))
}

struct Builder<'a> {
    resolver: Resolver<'a>,
    env: &'a EnvLayer,
    provenance: Provenance,
}

impl Builder<'_> {
    fn raw(&mut self, key: &str) -> Result<Option<Resolved<Raw>>, ConfigError> {
        let resolved = self.resolver.lookup(key)?;
        if let Some(resolved) = &resolved {
            let kind = find(key).map(|setting| setting.kind());
            if let Some(value) = kind.and_then(|kind| resolved.value().to_toml(kind)) {
                self.provenance
                    .record(key, value, resolved.origin().clone());
            }
        }
        Ok(resolved)
    }

    fn derived(&mut self, key: &str, value: Value) {
        self.provenance.record(key, value, Origin::Default);
    }

    fn parse<T, E: Display>(
        &mut self,
        key: &str,
        parse: impl FnOnce(&str) -> Result<T, E>,
    ) -> Result<Option<T>, ConfigError> {
        let Some(resolved) = self.raw(key)? else {
            return Ok(None);
        };
        parse(single(&resolved, key)?)
            .map(Some)
            .map_err(|error| ConfigError::new(key, error.to_string()))
    }

    fn required<T, E: Display>(
        &mut self,
        key: &str,
        parse: impl FnOnce(&str) -> Result<T, E>,
    ) -> Result<T, ConfigError> {
        self.parse(key, parse)?
            .ok_or_else(|| ConfigError::new(key, "is required"))
    }

    fn number<T: FromStr>(&mut self, key: &str) -> Result<Option<T>, ConfigError> {
        self.parse(key, |text| {
            text.parse().map_err(|_| "requires a positive number")
        })
    }

    fn list(&mut self, key: &str) -> Result<Option<Vec<String>>, ConfigError> {
        Ok(self.raw(key)?.map(|resolved| resolved.value().items()))
    }

    fn build(mut self, profile: Option<&ProfileLayer>) -> Result<RunConfig, ConfigError> {
        self.raw("profile")?;
        let connection = self.connection()?;
        let (benchmark, competitors) = self.required("bench", |name| {
            resolve_benchmark(name).ok_or("requires a supported benchmark name")
        })?;
        let files = self.files(benchmark.requires_datasets_dir())?;
        let selection = self.selection()?;
        let target = self.target(&connection, &selection)?;
        let count = self.required("repeat.count", |text| {
            text.parse::<u16>().map_err(|_| RepetitionError::Count)
        })?;
        let scope = self.required("repeat.scope", RepeatScope::from_str)?;
        let tolerance = self.required("repeat.tolerance", |text| {
            text.parse::<f64>()
                .map_err(|_| RepetitionError::Tolerance)
                .and_then(Tolerance::new)
        })?;
        let repetition = Repetition::new(count, scope, tolerance, &target)?;
        let top_k = self.required("read.top_k", |text| {
            let count = text
                .parse::<NonZeroUsize>()
                .map_err(|_| "requires a positive number".to_owned())?;
            if count.get() > MAX_BENCHMARK_PASSAGES {
                return Err(format!(
                    "requires at most {MAX_BENCHMARK_PASSAGES} evidence passages"
                ));
            }
            Ok(count)
        })?;
        let question_time = self.required("read.question_time", bool::from_str)?;
        let checked_recall = self.required("read.checked", bool::from_str)?;
        self.live_llm_gate()?;
        let providers = self.providers()?;
        let scoring = self.scoring(&providers, &target, &repetition)?;
        let traces = self
            .list("trace")?
            .unwrap_or_default()
            .iter()
            .filter(|name| name.as_str() != "none")
            .map(|name| name.parse::<Trace>())
            .collect::<Result<Vec<_>, _>>()?;
        let trace = TraceSet::new(traces, &target, &scoring)?;
        let ingest = self.ingest(connection.endpoint)?;
        let execution = self.execution()?;
        let methodology = Methodology::new(
            profile.map(ProfileLayer::pin),
            top_k,
            question_time,
            &scoring,
            current_prompts(),
        )
        .with_checked_recall(checked_recall);
        let secrets = bind_secrets(
            SecretBinder::new(self.env),
            &connection,
            &target,
            &providers,
            &scoring,
            &ingest,
        )?;
        Ok(RunConfig {
            connection,
            benchmark: Arc::from(benchmark),
            competitors,
            profile: profile.cloned(),
            target,
            selection,
            repetition,
            providers,
            scoring,
            trace,
            top_k,
            question_time,
            checked_recall,
            methodology,
            ingest,
            execution,
            files,
            redactor: secrets.redactor(),
            secrets,
            provenance: self.provenance,
        })
    }
}

/// Binds the data token always, the namespace key and proxy key of a
/// dashboard-provisioned run, an existing space's key, the bounds token
/// when set, and the key of every endpoint a fully scored run calls.
fn bind_secrets(
    mut binder: SecretBinder<'_>,
    connection: &Connection,
    target: &RunTarget,
    providers: &ProviderSet,
    scoring: &ScoringMode,
    ingest: &IngestTuning,
) -> Result<Secrets, ConfigError> {
    binder.bind("brain.data_token_env", &connection.data_token_env)?;
    match target {
        RunTarget::Fresh(fresh) => {
            if let Provisioning::Dashboard { namespace_key } = fresh.provisioning() {
                binder.bind("target.namespace_key_env", namespace_key)?;
                if let Some(proxy) = providers.get(Provider::Proxy) {
                    binder.bind(Provider::Proxy.key_setting(), proxy.key())?;
                }
            }
        }
        RunTarget::Existing(existing) => {
            binder.bind("target.space_key_env", existing.key())?;
        }
        RunTarget::Recorded(_) | RunTarget::Replay(_) => {}
    }
    if let Some(name) = &ingest.bounds_token_env {
        binder.bind("ingest.bounds_token_env", name)?;
    }
    if let ScoringMode::Full(scorers) = scoring {
        for endpoint in [scorers.judge(), scorers.synth()].into_iter().flatten() {
            let slot = [Provider::Proxy, Provider::OpenAi, Provider::Anthropic]
                .into_iter()
                .find(|provider| providers.get(*provider) == Some(endpoint))
                .unwrap_or(Provider::Proxy);
            binder.bind(slot.key_setting(), endpoint.key())?;
        }
    }
    Ok(binder.finish())
}
