//! The one translation of a [`RunConfig`] into what the current runner
//! takes. It refuses, naming the setting, what that runner cannot do yet:
//! an existing-space target, a turn cap and answerable-only scoring.

use crate::bench::config::{DelegatedRunConfig, DelegatedRunSettings, IngestWaitMode, ReadTarget};
use crate::bench::runner::ProductNamespace;
use crate::client::harness::HarnessOptions;
use crate::client::Secret;
use crate::config::{ConfigError, RunConfig};
use crate::domain::{
    Answerability, Endpoint, KeyEnv, Limit, ModelId, Provider, Provisioning, RepeatScope,
    RunTarget, ScoringMode, Trace, TurnCap,
};
use crate::llm::{ProviderBaseUrl, ProviderBinding, ValidatedModel};

/// What the runner needs beyond the configuration itself.
pub struct RunnerInputs {
    config: DelegatedRunConfig,
    judge: Option<ProviderBinding>,
    synth: Option<ProviderBinding>,
    product: Option<ProductNamespace>,
}

impl RunnerInputs {
    /// The runner's settings.
    pub const fn config(&self) -> &DelegatedRunConfig {
        &self.config
    }

    /// The judge's provider; `None` judges heuristically.
    pub const fn judge(&self) -> Option<&ProviderBinding> {
        self.judge.as_ref()
    }

    /// The synthesiser's provider; `None` synthesises heuristically.
    pub const fn synth(&self) -> Option<&ProviderBinding> {
        self.synth.as_ref()
    }

    /// The dashboard provisioner of a dashboard-provisioned fresh run.
    pub const fn product(&self) -> Option<&ProductNamespace> {
        self.product.as_ref()
    }
}

/// The write-capture options the harness applies.
pub fn harness_options(config: &RunConfig) -> HarnessOptions {
    let trace = config.trace();
    HarnessOptions::new(trace.contains(Trace::Write), trace.contains(Trace::Stages))
}

/// Translate `config` for the runner.
///
/// # Errors
/// Refuses a target, ingest scope or selection the runner cannot execute
/// yet, and a provider binding the model client refuses.
pub fn runner_inputs(config: &RunConfig) -> Result<RunnerInputs, ConfigError> {
    let target = config.target();
    let (persist, replay, read) = match target {
        RunTarget::Fresh(fresh) => (
            fresh.record().map(|path| path.as_path().to_owned()),
            None,
            None,
        ),
        RunTarget::Replay(replay) => (None, Some(replay.manifest().as_path().to_owned()), None),
        RunTarget::Recorded(recorded) => {
            let read = ReadTarget::parse(&format!("namespace={}", recorded.namespace()))
                .map_err(|error| ConfigError::new("target", error.to_string()))?;
            (None, None, Some(read))
        }
        RunTarget::Existing(_) => {
            return Err(ConfigError::new(
                "target",
                "existing:<namespace>/<space> is not yet available to the runner",
            ))
        }
    };
    if target
        .ingest()
        .is_some_and(|scope| matches!(scope.turns(), TurnCap::First(_)))
    {
        return Err(ConfigError::new(
            "ingest",
            "turns:<N> is not yet available to the runner",
        ));
    }
    let selection = config.selection();
    if selection.answerable() == Answerability::FromIngested {
        return Err(ConfigError::new(
            "select.answerable",
            "is not yet available to the runner",
        ));
    }
    let repetition = config.repetition();
    let scope = match repetition.scope() {
        RepeatScope::Read => crate::bench::config::RepeatScope::Read,
        RepeatScope::Full => crate::bench::config::RepeatScope::Full,
    };
    let settings = DelegatedRunSettings::new(
        persist,
        replay,
        usize::from(repetition.count().get()),
        scope,
        repetition.tolerance().get(),
    )
    .and_then(|settings| settings.with_read_target(read))
    .map_err(|error| ConfigError::new("repeat.count", error.to_string()))?;
    let window = selection.window();
    let limit = match window.limit() {
        Limit::N(count) => Some(count.get()),
        Limit::All => None,
    };
    let scoring = config.scoring();
    let top_k = u32::try_from(config.top_k().get())
        .map_err(|_| ConfigError::new("read.top_k", "exceeds the recall limit"))?;
    let execution = config.execution();
    let files = config.files();
    let connection = config.connection();
    let runner = DelegatedRunConfig::new(
        connection.endpoint(),
        connection.namespace().as_str().to_owned(),
        settings,
    )
    .with_ingest_wait(IngestWaitMode::Ack)
    .with_memory_list_verification(matches!(scoring, ScoringMode::ListOnly(_)))
    .with_question_error_limit(execution.question_error_limit())
    .with_selection(
        selection.conversation().map(|id| id.as_str().to_owned()),
        selection.ids().map(|ids| ids.ids().to_vec()),
        selection.types().map(|types| {
            types
                .types()
                .iter()
                .map(|kind| kind.tag().to_owned())
                .collect()
        }),
        window.offset(),
        limit,
    )
    .with_execution(
        top_k,
        execution.fallback().get(),
        matches!(scoring, ScoringMode::RetrievalOnly(_)),
        config.trace().contains(Trace::Full),
    )
    .map_err(|error| ConfigError::new("read.top_k", error.to_string()))?
    .with_paths(
        files.datasets_dir().map(ToOwned::to_owned),
        files.output_dir().to_owned(),
    )
    .with_outputs(files.formats().to_vec(), execution.arms().to_vec());
    let (judge, synth) = match scoring {
        ScoringMode::Full(scorers) => (
            binding(
                config,
                "scoring.judge",
                scorers.models().judge(),
                scorers.judge(),
            )?,
            binding(
                config,
                "scoring.synth",
                scorers.models().synth(),
                scorers.synth(),
            )?,
        ),
        ScoringMode::RetrievalOnly(_) | ScoringMode::ListOnly(_) => (None, None),
    };
    Ok(RunnerInputs {
        config: runner,
        judge,
        synth,
        product: product(config)?,
    })
}

/// The bound secret of `name`; the builder bound every secret a role uses.
fn secret<'c>(
    config: &'c RunConfig,
    setting: &str,
    name: &KeyEnv,
) -> Result<&'c Secret, ConfigError> {
    config
        .secret(name)
        .ok_or_else(|| ConfigError::new(setting, "references an unbound credential variable"))
}

fn base_url(setting: &str, base: &str) -> Result<ProviderBaseUrl, ConfigError> {
    ProviderBaseUrl::parse(base).map_err(|error| ConfigError::new(setting, error.to_string()))
}

/// The provider binding of one scoring role; `None` when it has no
/// endpoint.
fn binding(
    config: &RunConfig,
    setting: &str,
    model: &ModelId,
    endpoint: Option<&Endpoint>,
) -> Result<Option<ProviderBinding>, ConfigError> {
    let Some(endpoint) = endpoint else {
        return Ok(None);
    };
    let refuse = |error: &dyn std::fmt::Display| ConfigError::new(setting, error.to_string());
    let model = ValidatedModel::parse(model.as_str()).map_err(|error| refuse(&error))?;
    let base = base_url(setting, endpoint.base().as_str())?;
    let key = secret(config, setting, endpoint.key())?;
    ProviderBinding::from_base(model, &base, key.expose_secret())
        .map(Some)
        .map_err(|error| refuse(&error))
}

/// The dashboard provisioner, with the proxy it registers for the
/// namespace, of a dashboard-provisioned fresh run.
fn product(config: &RunConfig) -> Result<Option<ProductNamespace>, ConfigError> {
    let RunTarget::Fresh(fresh) = config.target() else {
        return Ok(None);
    };
    let Provisioning::Dashboard { namespace_key } = fresh.provisioning() else {
        return Ok(None);
    };
    let key = secret(config, "target.namespace_key_env", namespace_key)?.clone();
    let proxy = config
        .providers()
        .get(Provider::Proxy)
        .map(|proxy| {
            let setting = Provider::Proxy.key_setting();
            let base = base_url(Provider::Proxy.base_setting(), proxy.base().as_str())?;
            Ok::<_, ConfigError>((base, secret(config, setting, proxy.key())?.clone()))
        })
        .transpose()?;
    let gateway = config.connection().gateway_url().as_url().clone();
    ProductNamespace::new(gateway, key, proxy)
        .map(Some)
        .map_err(|error| ConfigError::new("brain.gateway_url", error))
}
