//! Resolve evaluator-owned configuration before starting a run.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashSet};
use std::ffi::OsString;
use std::fs::File;
use std::io::Read;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;

use brain_eval::bench::config::{
    DelegatedRunConfig, DelegatedRunSettings, DelegatedRunSettingsError, RepeatScope,
};
use brain_eval::bench::core::{benchmark::Benchmark, instance::QuestionType};
use brain_eval::bench::report::CompetitorBaselines;
use brain_eval::bench::space_manifest::validate_delegated_namespace;
use brain_eval::client::{ProviderDialect, Secret};
use brain_eval::llm::{ProviderBaseUrl, ProviderBinding, ValidatedModel, DEFAULT_OPENAI_MODEL};
use reqwest::Url;
use serde::{de::DeserializeOwned, Deserialize};
use uuid::Uuid;

use super::{resolve_benchmark, run_args::RunArgs};

type ConfigResult<T> = Result<T, String>;

macro_rules! toml_fields {
    ($($field:ident),+ $(,)?) => {
        #[derive(Default, Deserialize)]
        #[serde(deny_unknown_fields)]
        struct TomlInput {
            $( $field: Option<toml::Value>, )+
        }

        impl TomlInput {
            fn get(&self, field: &str) -> Option<&toml::Value> {
                match field {
                    $( stringify!($field) => self.$field.as_ref(), )+
                    _ => None,
                }
            }
        }
    };
}

toml_fields!(
    endpoint,
    namespace,
    service_space_id,
    data_token_env,
    metrics_url,
    require_namespace_schema,
    write_trace,
    ingest_wait,
    stage_subscribe,
    dataset,
    datasets_dir,
    output_dir,
    persist_spaces,
    read_only_spaces,
    full_trace,
    only_conversation,
    question_ids,
    question_type,
    offset,
    max_questions,
    all_questions,
    top_k,
    concurrency,
    repetitions,
    repeat_scope,
    stability_tolerance,
    retrieval_only,
    judge_model,
    synth_model,
    proxy_base_url,
    proxy_key_env,
    openai_base_url,
    openai_key_env,
    anthropic_base_url,
    anthropic_key_env,
);

struct Environment<F> {
    read: F,
    values: RefCell<BTreeMap<String, Option<OsString>>>,
}

impl<F: Fn(&str) -> Option<OsString>> Environment<F> {
    fn get(&self, name: &str) -> Option<OsString> {
        self.values
            .borrow_mut()
            .entry(name.to_owned())
            .or_insert_with(|| (self.read)(name))
            .clone()
    }
}

struct Inputs<'a, F> {
    args: RunArgs<'a>,
    env: Environment<F>,
    file: TomlInput,
}

impl<F: Fn(&str) -> Option<OsString>> Inputs<'_, F> {
    fn env_field(&self, field: &str) -> ConfigResult<Option<String>> {
        self.env
            .get(&format!("BRAIN_EVAL_{}", field.to_ascii_uppercase()))
            .map(|value| {
                value
                    .into_string()
                    .map_err(|_| invalid(field, "requires UTF-8"))
            })
            .transpose()
    }

    fn cli_field(&self, field: &str) -> Option<&str> {
        self.args.get(&field.replace('_', "-"))
    }

    fn text_override(&self, field: &str) -> ConfigResult<Option<String>> {
        match self.cli_field(field) {
            Some(value) => Ok(Some(value.to_owned())),
            None => self.env_field(field),
        }
    }

    fn field<T: FromStr + DeserializeOwned>(&self, field: &str) -> ConfigResult<Option<T>> {
        if let Some(value) = self.text_override(field)? {
            return value
                .parse()
                .map(Some)
                .map_err(|_| invalid(field, "has an invalid value"));
        }
        self.file_field(field)
    }

    fn file_field<T: DeserializeOwned>(&self, field: &str) -> ConfigResult<Option<T>> {
        self.file
            .get(field)
            .cloned()
            .map(|value| {
                value
                    .try_into()
                    .map_err(|_| invalid(field, "has an invalid TOML value"))
            })
            .transpose()
    }

    fn text(&self, field: &str) -> ConfigResult<Option<String>> {
        self.field::<String>(field)?
            .map(|value| checked_text(field, value))
            .transpose()
    }

    fn required(&self, field: &str) -> ConfigResult<String> {
        self.text(field)?
            .ok_or_else(|| invalid(field, "is required"))
    }

    fn list(&self, field: &str) -> ConfigResult<Option<Vec<String>>> {
        let items = match self.text_override(field)? {
            Some(value) => Some(
                value
                    .split(',')
                    .map(|item| item.trim_matches(' ').to_owned())
                    .collect(),
            ),
            None => self.file_field::<Vec<String>>(field)?,
        };
        let Some(items) = items else { return Ok(None) };
        let mut seen = HashSet::new();
        if items.is_empty()
            || items
                .iter()
                .any(|item| !valid_text(item) || item.trim() != item || !seen.insert(item.as_str()))
        {
            return Err(invalid(
                field,
                "requires a nonempty list of distinct values",
            ));
        }
        Ok(Some(items))
    }

    fn max_questions(&self) -> ConfigResult<Option<usize>> {
        let cli_max = self.cli_field("max_questions");
        let cli_all = self.cli_field("all_questions");
        let max = match (cli_max, cli_all) {
            (None, None) => {
                // A bound selected at a higher layer replaces the lower bound.
                let env_max = self.env_field("max_questions")?;
                let env_all = self.env_field("all_questions")?;
                if env_max.is_some() || env_all.is_some() {
                    question_bound(
                        parse_optional("max_questions", env_max.as_deref())?,
                        parse_optional("all_questions", env_all.as_deref())?,
                    )
                } else {
                    question_bound(
                        self.file_field("max_questions")?,
                        self.file_field("all_questions")?,
                    )
                }
            }
            _ => question_bound(
                parse_optional("max_questions", cli_max)?,
                cli_all.map(|_| true),
            ),
        }?;
        Ok(max)
    }

    fn credential(&self, name: &KeyReference) -> ConfigResult<String> {
        self.env
            .get(&name.name)
            .ok_or_else(|| invalid(name.field, "references an unset credential variable"))?
            .into_string()
            .ok()
            .filter(|value| !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_graphic()))
            .ok_or_else(|| invalid(name.field, "references an invalid credential"))
    }
}

fn parse_optional<T: FromStr>(field: &str, value: Option<&str>) -> ConfigResult<Option<T>> {
    value
        .map(|value| {
            value
                .parse()
                .map_err(|_| invalid(field, "has an invalid value"))
        })
        .transpose()
}

fn question_bound(max: Option<usize>, all: Option<bool>) -> ConfigResult<Option<usize>> {
    if max.is_some() && all == Some(true) {
        return Err("all_questions conflicts with max_questions in the same source".into());
    }
    if all == Some(true) {
        return Ok(None);
    }
    positive("max_questions", max.unwrap_or(3)).map(Some)
}

fn invalid(field: &str, message: &str) -> String {
    format!("{field} {message}")
}

fn positive(field: &str, value: usize) -> ConfigResult<usize> {
    if value == 0 {
        return Err(invalid(field, "must be positive"));
    }
    Ok(value)
}

fn valid_text(value: &str) -> bool {
    !value.trim().is_empty() && !value.chars().any(char::is_control)
}

fn checked_text(field: &str, value: String) -> ConfigResult<String> {
    if !valid_text(&value) {
        return Err(invalid(
            field,
            "requires nonempty text without control characters",
        ));
    }
    Ok(value)
}

struct KeyReference {
    field: &'static str,
    name: String,
}

impl KeyReference {
    fn parse(field: &'static str, name: String) -> ConfigResult<Self> {
        let mut bytes = name.bytes();
        if !bytes
            .next()
            .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
            || !bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        {
            return Err(invalid(field, "requires an environment variable name"));
        }
        Ok(Self { field, name })
    }
}

struct ProviderInput {
    base: Option<ProviderBaseUrl>,
    key: Option<KeyReference>,
}

impl ProviderInput {
    fn read(
        inputs: &Inputs<'_, impl Fn(&str) -> Option<OsString>>,
        url_field: &str,
        key_field: &'static str,
    ) -> ConfigResult<Self> {
        let base = inputs
            .text(url_field)?
            .map(|base| {
                ProviderBaseUrl::parse(&base).map_err(|_| {
                    invalid(
                        url_field,
                        "requires an HTTP(S) base URL without port zero, userinfo, query, fragment, or operation path",
                    )
                })
            })
            .transpose()?;
        let key = inputs
            .text(key_field)?
            .map(|name| KeyReference::parse(key_field, name))
            .transpose()?;
        Ok(Self { base, key })
    }
}

fn parse_metrics_url(value: &str) -> ConfigResult<Url> {
    let error = || {
        invalid(
            "metrics_url",
            "requires an HTTP(S) URL without userinfo, query, or fragment",
        )
    };
    let (_, rest) = value.split_once("://").ok_or_else(error)?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.is_empty()
        || authority.contains('@')
        || value.contains('\\')
        || value.chars().any(char::is_whitespace)
    {
        return Err(error());
    }
    let url = Url::parse(value).map_err(|_| error())?;
    if !matches!(url.scheme(), "http" | "https")
        || !url.has_host()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.port() == Some(0)
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(error());
    }
    Ok(url)
}

struct ScoringSlot {
    model: ValidatedModel,
    base: String,
    key_env: Option<String>,
    binding: Option<ProviderBinding>,
}

struct ScoringSelection<'a> {
    model: ValidatedModel,
    base: ProviderBaseUrl,
    key: Option<&'a KeyReference>,
    active: bool,
}

impl<'a> ScoringSelection<'a> {
    fn resolve(
        inputs: &Inputs<'_, impl Fn(&str) -> Option<OsString>>,
        model_field: &str,
        shared: &'a ProviderInput,
        openai: &'a ProviderInput,
        anthropic: &'a ProviderInput,
        retrieval_only: bool,
    ) -> ConfigResult<Self> {
        let explicit_model = inputs.text(model_field)?;
        let model =
            ValidatedModel::parse(explicit_model.as_deref().unwrap_or(DEFAULT_OPENAI_MODEL))
                .map_err(|error| invalid(model_field, &error.to_string()))?;
        let (provider, provider_key_field) = match model.provider() {
            ProviderDialect::OpenAi => (openai, "openai_key_env"),
            ProviderDialect::Anthropic => (anthropic, "anthropic_key_env"),
        };
        let base = match provider.base.as_ref().or(shared.base.as_ref()) {
            Some(base) => base.clone(),
            None => ProviderBaseUrl::parse(model.provider().base_url())
                .map_err(|error| invalid(model_field, &error.to_string()))?,
        };
        let key = provider.key.as_ref().or(shared.key.as_ref());
        let configured = explicit_model.is_some()
            || provider.base.is_some()
            || shared.base.is_some()
            || key.is_some();
        let active = configured && !retrieval_only;
        if active && !cfg!(feature = "live-llm") {
            return Err(invalid(model_field, "requires the live-llm build feature"));
        }
        if active && key.is_none() {
            return Err(invalid(
                provider_key_field,
                "or proxy_key_env is required for configured scoring",
            ));
        }
        Ok(Self {
            model,
            base,
            key,
            active,
        })
    }

    fn bind(
        self,
        inputs: &Inputs<'_, impl Fn(&str) -> Option<OsString>>,
    ) -> ConfigResult<ScoringSlot> {
        let binding = self
            .key
            .filter(|_| self.active)
            .map(|key| {
                let credential = inputs.credential(key)?;
                ProviderBinding::from_base(self.model.clone(), &self.base, &credential)
                    .map_err(|error| invalid(key.field, &error.to_string()))
            })
            .transpose()?;
        Ok(ScoringSlot {
            model: self.model,
            base: self.base.as_str().to_owned(),
            key_env: self.key.map(|key| key.name.clone()),
            binding,
        })
    }
}

impl ScoringSlot {
    fn safe(&self) -> serde_json::Value {
        serde_json::json!({
            "model": self.model.model(),
            "provider": self.model.provider().kind(),
            "base_url": self.base,
            "key_env": self.key_env,
            "enabled": self.binding.is_some(),
        })
    }
}

fn manifest_path(field: &str, value: String) -> ConfigResult<PathBuf> {
    if matches!(value.rsplit('/').next(), Some("" | "." | ".."))
        || Path::new(&value).file_name().is_none()
    {
        return Err(invalid(field, "requires a manifest file path"));
    }
    Ok(PathBuf::from(value))
}

fn settings_error(error: DelegatedRunSettingsError) -> String {
    use DelegatedRunSettingsError as Error;

    match error {
        Error::ManifestConflict => invalid("persist_spaces", "conflicts with read_only_spaces"),
        Error::FullScopeManifest { field } => invalid(
            field,
            "cannot be used with more than one full-scope repetition",
        ),
        Error::ZeroRepetitions | Error::TooManyRepetitions | Error::InvalidTolerance => {
            error.to_string()
        }
    }
}

/// Complete run settings with secret material held outside the printable projection.
pub struct ResolvedRunPlan {
    offline: bool,
    service_space_id: Uuid,
    data_token_env: String,
    data_token: Secret,
    metrics_url: Option<Url>,
    require_namespace_schema: bool,
    write_trace: bool,
    stage_subscribe: bool,
    dataset: String,
    benchmark: Arc<dyn Benchmark>,
    competitors: CompetitorBaselines,
    runner_config: DelegatedRunConfig,
    judge: ScoringSlot,
    synth: ScoringSlot,
}

impl ResolvedRunPlan {
    pub fn offline(&self) -> bool {
        self.offline
    }
    pub fn endpoint(&self) -> SocketAddr {
        self.runner_config.as_run_config().endpoint
    }
    pub fn namespace(&self) -> &str {
        &self.runner_config.as_run_config().namespace
    }
    pub fn service_space_id(&self) -> Uuid {
        self.service_space_id
    }
    pub fn data_token(&self) -> &Secret {
        &self.data_token
    }
    pub fn metrics_url(&self) -> Option<&Url> {
        self.metrics_url.as_ref()
    }
    pub fn require_namespace_schema(&self) -> bool {
        self.require_namespace_schema
    }
    pub fn write_trace(&self) -> bool {
        self.write_trace
    }
    pub fn stage_subscribe(&self) -> bool {
        self.stage_subscribe
    }
    pub fn benchmark(&self) -> &Arc<dyn Benchmark> {
        &self.benchmark
    }
    pub fn competitors(&self) -> CompetitorBaselines {
        self.competitors
    }
    pub fn runner_config(&self) -> &DelegatedRunConfig {
        &self.runner_config
    }
    pub fn output_dir(&self) -> &Path {
        &self.runner_config.as_run_config().output_dir
    }
    pub fn read_only_spaces(&self) -> Option<&Path> {
        self.runner_config
            .as_run_config()
            .read_only_spaces
            .as_deref()
    }
    pub fn retrieval_only(&self) -> bool {
        self.runner_config.as_run_config().retrieval_only
    }
    pub fn judge_binding(&self) -> Option<&ProviderBinding> {
        self.judge.binding.as_ref()
    }
    pub fn synth_binding(&self) -> Option<&ProviderBinding> {
        self.synth.binding.as_ref()
    }

    pub fn safe_projection(&self) -> serde_json::Value {
        let config = self.runner_config.as_run_config();
        serde_json::json!({
            "endpoint": self.endpoint().to_string(),
            "namespace": self.namespace(),
            "service_space_id": self.service_space_id,
            "data_token_env": self.data_token_env,
            "metrics_url": self.metrics_url.as_ref().map(Url::as_str),
            "require_namespace_schema": self.require_namespace_schema,
            "write_trace": self.write_trace(),
            "stage_subscribe": self.stage_subscribe(),
            "dataset": self.dataset,
            "datasets_dir": config.datasets_dir_override(),
            "output_dir": self.output_dir(),
            "persist_spaces": config.persist_spaces.as_deref(),
            "read_only_spaces": self.read_only_spaces(),
            "full_trace": config.full_trace(),
            "only_conversation": config.only_conversation,
            "question_ids": config.question_ids(),
            "question_type": config.question_types,
            "offset": config.question_offset(),
            "max_questions": config.max_questions,
            "all_questions": config.max_questions.is_none(),
            "top_k": config.max_results,
            "concurrency": config.concurrency,
            "repetitions": config.repetitions,
            "repeat_scope": config.repeat_scope.id(),
            "stability_tolerance": config.stability_tolerance,
            "retrieval_only": self.retrieval_only(),
            "judge": self.judge.safe(),
            "synth": self.synth.safe(),
        })
    }
}

pub fn resolve(args: &[String]) -> ConfigResult<ResolvedRunPlan> {
    resolve_with(args, |name| std::env::var_os(name), read_config)
}

fn read_config(path: &Path) -> ConfigResult<String> {
    const MAX_CONFIG_BYTES: usize = 1024 * 1024;

    let error = || invalid("config", "could not be read as an Eval TOML file");
    let allowed = |path: &Path| {
        path.file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| {
                name != ".env"
                    && !name.starts_with(".env.")
                    && !name.ends_with(".pem")
                    && !name.ends_with(".key")
            })
    };
    if !allowed(path) {
        return Err(error());
    }
    let resolved = path.canonicalize().map_err(|_| error())?;
    if !allowed(&resolved) || !resolved.is_file() {
        return Err(error());
    }
    let file = File::open(resolved).map_err(|_| error())?;
    if !file.metadata().map_err(|_| error())?.is_file() {
        return Err(error());
    }
    let mut bytes = Vec::new();
    file.take((MAX_CONFIG_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|_| error())?;
    if bytes.len() > MAX_CONFIG_BYTES {
        return Err(invalid("config", "exceeds the 1 MiB size limit"));
    }
    String::from_utf8(bytes).map_err(|_| error())
}

fn resolve_with(
    args: &[String],
    read_env: impl Fn(&str) -> Option<OsString>,
    read_file: impl FnOnce(&Path) -> ConfigResult<String>,
) -> ConfigResult<ResolvedRunPlan> {
    let args = RunArgs::parse(args)?;
    let mut inputs = Inputs {
        args,
        env: Environment {
            read: read_env,
            values: RefCell::new(BTreeMap::new()),
        },
        file: TomlInput::default(),
    };
    if let Some(path) = inputs.text("config")? {
        inputs.file = toml::from_str(&read_file(Path::new(&path))?)
            .map_err(|_| invalid("config", "contains malformed TOML or an unknown Eval field"))?;
    }

    let endpoint = inputs
        .required("endpoint")?
        .parse::<SocketAddr>()
        .ok()
        .filter(|address| address.port() != 0)
        .ok_or_else(|| invalid("endpoint", "requires an IP address and nonzero port"))?;
    let namespace = inputs
        .field::<String>("namespace")?
        .ok_or_else(|| invalid("namespace", "is required"))?;
    validate_delegated_namespace(&namespace).map_err(|_| {
        invalid(
            "namespace",
            "requires a lowercase namespace of up to 64 bytes",
        )
    })?;
    let service_space_id = inputs
        .required("service_space_id")?
        .parse::<Uuid>()
        .ok()
        .filter(|id| !id.is_nil())
        .ok_or_else(|| invalid("service_space_id", "requires a non-nil UUID"))?;
    let data_token_env = KeyReference::parse("data_token_env", inputs.required("data_token_env")?)?;
    let metrics_url = inputs
        .text("metrics_url")?
        .as_deref()
        .map(parse_metrics_url)
        .transpose()?;
    let require_namespace_schema = inputs.field("require_namespace_schema")?.unwrap_or(false);
    // Exact-space ENCODE accepts only Ack (brain-db/crates/brain-server/src/shard/space_operations/encode.rs:290).
    const DERIVED_ENCODE_REFUSAL: &str = "Derived ENCODE is unavailable on exact space storage";
    let write_trace = inputs.field("write_trace")?.unwrap_or(false);
    if write_trace {
        return Err(invalid("write_trace", DERIVED_ENCODE_REFUSAL));
    }
    if let Some(wait) = inputs.text("ingest_wait")? {
        if wait.trim().eq_ignore_ascii_case("derived") {
            return Err(invalid(
                "ingest_wait (BRAIN_EVAL_INGEST_WAIT)",
                DERIVED_ENCODE_REFUSAL,
            ));
        }
        if !wait.trim().eq_ignore_ascii_case("ack") {
            return Err(invalid("ingest_wait", "requires ack"));
        }
    }
    let stage_subscribe = inputs.field("stage_subscribe")?.unwrap_or(true);

    let dataset = inputs
        .text("dataset")?
        .unwrap_or_else(|| "smoke".to_owned());
    let (benchmark, competitors) = resolve_benchmark(&dataset)
        .ok_or_else(|| invalid("dataset", "requires a supported benchmark name"))?;
    let datasets_dir = match inputs.text("datasets_dir")? {
        Some(path) => Some(PathBuf::from(path)),
        None if benchmark.requires_datasets_dir() => {
            let home = inputs
                .env
                .get("HOME")
                .map(PathBuf::from)
                .filter(|path| path.is_absolute())
                .ok_or_else(|| invalid("datasets_dir", "is required when HOME is unavailable"))?;
            Some(home.join("brain-eval-datasets"))
        }
        None => None,
    };
    let output_dir = inputs
        .text("output_dir")?
        .map_or_else(|| PathBuf::from("eval-reports"), PathBuf::from);
    let manifest = |field: &str| {
        inputs
            .text(field)?
            .map(|value| manifest_path(field, value))
            .transpose()
    };
    let full_trace = inputs.field("full_trace")?.unwrap_or(false);
    let only_conversation = inputs.text("only_conversation")?;
    let question_ids = inputs.list("question_ids")?;
    let question_types = inputs.list("question_type")?;
    if question_types.iter().flatten().any(|tag| {
        QuestionType::deserialize(
            serde::de::value::StrDeserializer::<serde::de::value::Error>::new(tag),
        )
        .is_err()
    }) {
        return Err(invalid(
            "question_type",
            "requires normalized question types such as single_hop",
        ));
    }
    let offset = inputs.field("offset")?.unwrap_or(0);
    let max_questions = inputs.max_questions()?;
    let top_k = inputs.field("top_k")?.unwrap_or(10);
    let concurrency = inputs.field("concurrency")?.unwrap_or(1);
    let repetitions = inputs.field("repetitions")?.unwrap_or(1);
    let repeat_scope = inputs
        .text("repeat_scope")?
        .map(|scope| {
            RepeatScope::deserialize(
                serde::de::value::StrDeserializer::<serde::de::value::Error>::new(&scope),
            )
            .map_err(|_| invalid("repeat_scope", "requires read or full"))
        })
        .transpose()?
        .unwrap_or_default();
    let settings = DelegatedRunSettings::new(
        manifest("persist_spaces")?,
        manifest("read_only_spaces")?,
        repetitions,
        repeat_scope,
        inputs.field("stability_tolerance")?.unwrap_or(0.0),
    )
    .map_err(settings_error)?;
    let retrieval_only = inputs.field("retrieval_only")?.unwrap_or(false);
    let runner_config = DelegatedRunConfig::new(endpoint, namespace, settings)
        .with_selection(
            only_conversation,
            question_ids,
            question_types,
            offset,
            max_questions,
        )
        .with_execution(top_k, concurrency, retrieval_only, full_trace)
        .map_err(|error| error.to_string())?
        .with_paths(datasets_dir, output_dir);

    let shared = ProviderInput::read(&inputs, "proxy_base_url", "proxy_key_env")?;
    let openai = ProviderInput::read(&inputs, "openai_base_url", "openai_key_env")?;
    let anthropic = ProviderInput::read(&inputs, "anthropic_base_url", "anthropic_key_env")?;
    let judge = ScoringSelection::resolve(
        &inputs,
        "judge_model",
        &shared,
        &openai,
        &anthropic,
        retrieval_only,
    )?;
    let synth = ScoringSelection::resolve(
        &inputs,
        "synth_model",
        &shared,
        &openai,
        &anthropic,
        retrieval_only,
    )?;
    let data_token = Secret::new(inputs.credential(&data_token_env)?);
    let judge = judge.bind(&inputs)?;
    let synth = synth.bind(&inputs)?;

    Ok(ResolvedRunPlan {
        offline: inputs.args.offline(),
        service_space_id,
        data_token_env: data_token_env.name,
        data_token,
        metrics_url,
        require_namespace_schema,
        write_trace,
        stage_subscribe,
        dataset,
        benchmark: Arc::from(benchmark),
        competitors,
        runner_config,
        judge,
        synth,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "live-llm")]
    use std::cell::Cell;

    const SERVICE: &str = r#"
endpoint = "127.0.0.1:9090"
namespace = "eval"
service_space_id = "15a99947-619a-4e8d-b116-0a02e1283ab1"
data_token_env = "TEST_BRAIN_TOKEN"
"#;
    const TOKEN: &str = "private-brain-token";
    const KEY: &str = "private-proxy-key";

    fn resolve_case(
        cli: &[&str],
        fields: &str,
        env: &[(&str, &str)],
    ) -> ConfigResult<ResolvedRunPlan> {
        let args = ["--config=eval.toml"]
            .into_iter()
            .chain(cli.iter().copied())
            .map(str::to_owned)
            .collect::<Vec<_>>();
        resolve_with(
            &args,
            |name| {
                env.iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| OsString::from(*value))
                    .or_else(|| (name == "TEST_BRAIN_TOKEN").then(|| OsString::from(TOKEN)))
            },
            |path| {
                assert_eq!(path, Path::new("eval.toml"));
                Ok(format!("{SERVICE}\n{fields}"))
            },
        )
    }

    #[test]
    fn resolves_valid_namespaces_and_redacts_invalid_values() {
        let at_limit = format!("0a_-{}", "z".repeat(60));
        for namespace in ["a", at_limit.as_str()] {
            let option = format!("--namespace={namespace}");
            let plan = resolve_case(&[&option], "", &[]).unwrap();
            assert_eq!(plan.namespace(), namespace);
        }

        let too_long = "a".repeat(65);
        for namespace in ["", "-eval", "_eval", "Eval", "e.val", "eé", &too_long] {
            let option = format!("--namespace={namespace}");
            assert_eq!(
                resolve_case(&[&option], "", &[]).err().as_deref(),
                Some("namespace requires a lowercase namespace of up to 64 bytes"),
            );
        }
    }

    #[test]
    fn resolves_and_projects_persistence_options_by_precedence() {
        let toml = r#"
persist_spaces = "/offline/file.toml"
full_trace = true
repeat_scope = "full"
stability_tolerance = 0.25
"#;
        let env = [
            ("BRAIN_EVAL_PERSIST_SPACES", "/offline/env.toml"),
            ("BRAIN_EVAL_FULL_TRACE", "false"),
            ("BRAIN_EVAL_REPEAT_SCOPE", "read"),
            ("BRAIN_EVAL_STABILITY_TOLERANCE", "0.5"),
        ];
        let cli = [
            "--persist-spaces",
            "/offline/cli.toml",
            "--full-trace",
            "--repeat-scope=full",
            "--stability-tolerance=0.75",
        ];
        for (cli, fields, env, path, trace, scope, tolerance) in [
            (&[][..], "", &[][..], None, false, RepeatScope::Read, 0.0),
            (
                &[][..],
                toml,
                &[][..],
                Some("/offline/file.toml"),
                true,
                RepeatScope::Full,
                0.25,
            ),
            (
                &[][..],
                toml,
                &env[..],
                Some("/offline/env.toml"),
                false,
                RepeatScope::Read,
                0.5,
            ),
            (
                &cli[..],
                toml,
                &env[..],
                Some("/offline/cli.toml"),
                true,
                RepeatScope::Full,
                0.75,
            ),
        ] {
            let args = ["--dry-run"]
                .into_iter()
                .chain(cli.iter().copied())
                .collect::<Vec<_>>();
            let plan = resolve_case(&args, fields, env).unwrap();
            assert!(plan.offline());
            let config = plan.runner_config().as_run_config();
            assert_eq!(config.persist_spaces.as_deref(), path.map(Path::new));
            assert_eq!(plan.read_only_spaces(), None);
            assert_eq!(config.full_trace(), trace);
            assert_eq!(config.repeat_scope, scope);
            assert_eq!(config.stability_tolerance, tolerance);
            let safe = plan.safe_projection();
            assert_eq!(safe["persist_spaces"], serde_json::json!(path));
            assert!(safe["read_only_spaces"].is_null());
            assert_eq!(safe["full_trace"], trace);
            assert_eq!(safe["repeat_scope"], scope.id());
            assert_eq!(safe["stability_tolerance"].as_f64(), Some(tolerance));
            assert!(!safe.to_string().contains(TOKEN));
        }
    }

    #[test]
    fn resolves_and_projects_manifest_replay_by_precedence() {
        let toml = "read_only_spaces = '/offline/file.json'\nfull_trace = true";
        let env = [("BRAIN_EVAL_READ_ONLY_SPACES", "/offline/env.json")];
        for (cli, env, path) in [
            (&[][..], &[][..], "/offline/file.json"),
            (&[][..], &env[..], "/offline/env.json"),
            (
                &["--read-only-spaces=/offline/cli.json"][..],
                &env[..],
                "/offline/cli.json",
            ),
        ] {
            let args = ["--validate-config", "--full-trace=false"]
                .into_iter()
                .chain(cli.iter().copied())
                .collect::<Vec<_>>();
            let plan = resolve_case(&args, toml, env).unwrap();
            assert_eq!(plan.read_only_spaces(), Some(Path::new(path)));
            let config = plan.runner_config().as_run_config();
            assert_eq!(config.persist_spaces.as_deref(), None);
            assert!(!config.full_trace());
            assert_eq!(plan.safe_projection()["read_only_spaces"], path);
        }
    }

    #[test]
    fn refuses_invalid_persistence_options_without_showing_input() {
        for (result, field) in [
            (
                resolve_case(&["--dry-run", "--persist-spaces="], "", &[]),
                "persist_spaces",
            ),
            (
                resolve_case(&["--read-only-spaces=manifest/."], "", &[]),
                "read_only_spaces",
            ),
            (
                resolve_case(&[], "read_only_spaces = false", &[]),
                "read_only_spaces",
            ),
            (
                resolve_case(&[], "", &[("BRAIN_EVAL_FULL_TRACE", KEY)]),
                "full_trace",
            ),
            (
                resolve_case(&["--repeat-scope=private-proxy-key"], "", &[]),
                "repeat_scope",
            ),
            (
                resolve_case(&[], "repeat_scope = 'private-proxy-key'", &[]),
                "repeat_scope",
            ),
            (
                resolve_case(&["--stability-tolerance", "-0.1"], "", &[]),
                "stability_tolerance",
            ),
            (
                resolve_case(&[], "", &[("BRAIN_EVAL_STABILITY_TOLERANCE", "NaN")]),
                "stability_tolerance",
            ),
            (
                resolve_case(&[], "stability_tolerance = inf", &[]),
                "stability_tolerance",
            ),
        ] {
            let error = result.err().unwrap();
            assert!(error.starts_with(field), "{field}: {error}");
            assert!(!error.contains(KEY));
        }
    }

    #[test]
    fn repetition_limits_apply_to_normal_and_offline_resolution() {
        use brain_eval::bench::config::MAX_DELEGATED_REPETITIONS;

        for mode in [None, Some("--validate-config"), Some("--dry-run")] {
            for count in [
                0,
                1,
                MAX_DELEGATED_REPETITIONS,
                MAX_DELEGATED_REPETITIONS + 1,
                usize::MAX,
            ] {
                let count_arg = format!("--repetitions={count}");
                let args: Vec<_> = mode.into_iter().chain([count_arg.as_str()]).collect();
                let result = resolve_case(&args, "", &[]);
                if (1..=MAX_DELEGATED_REPETITIONS).contains(&count) {
                    let plan = result.unwrap();
                    assert_eq!(plan.offline(), mode.is_some());
                    let config = plan.runner_config().as_run_config();
                    assert_eq!(config.repetitions, count);
                    assert_eq!(plan.safe_projection()["repetitions"], config.repetitions);
                } else {
                    let error = result.err().unwrap();
                    assert!(error.starts_with("repetitions "), "{error}");
                    assert!(!error.contains(TOKEN));
                    assert!(!error.contains(KEY));
                }
            }
        }
    }

    #[test]
    fn repetition_limits_apply_after_source_precedence() {
        let toml = "repetitions = 1001";
        let env = [("BRAIN_EVAL_REPETITIONS", "1000")];
        assert!(resolve_case(&[], toml, &[])
            .err()
            .unwrap()
            .starts_with("repetitions "));
        assert_eq!(
            resolve_case(&[], toml, &env).unwrap().safe_projection()["repetitions"],
            1000
        );
        assert_eq!(
            resolve_case(&["--repetitions=1"], toml, &env)
                .unwrap()
                .safe_projection()["repetitions"],
            1
        );
        let env = [("BRAIN_EVAL_REPETITIONS", "1001")];
        assert!(resolve_case(&[], "repetitions = 1", &env)
            .err()
            .unwrap()
            .starts_with("repetitions "));
    }

    #[test]
    fn resolution_rejects_manifests_for_repeated_full_scope() {
        for mode in [None, Some("--validate-config"), Some("--dry-run")] {
            let args = |overrides: &[&'static str]| -> Vec<&'static str> {
                mode.into_iter().chain(overrides.iter().copied()).collect()
            };
            for field in ["persist_spaces", "read_only_spaces"] {
                let fields = format!("{field} = '/offline/spaces.json'\nrepeat_scope = 'full'");
                let error = resolve_case(&args(&["--repetitions=2"]), &fields, &[])
                    .err()
                    .unwrap();
                assert_eq!(
                    error,
                    format!("{field} cannot be used with more than one full-scope repetition")
                );
                assert!(resolve_case(&args(&["--repetitions=1"]), &fields, &[]).is_ok());
                assert!(resolve_case(
                    &args(&["--repetitions=2", "--repeat-scope=read"]),
                    &fields,
                    &[]
                )
                .is_ok());
            }
            assert!(
                resolve_case(&args(&["--repetitions=2", "--repeat-scope=full"]), "", &[]).is_ok()
            );
        }
    }

    #[test]
    fn refuses_manifest_paths_resolved_from_different_layers() {
        let error = resolve_case(
            &["--validate-config", "--read-only-spaces=private-proxy-key"],
            "persist_spaces = '/offline/file.json'",
            &[],
        )
        .err()
        .unwrap();
        assert_eq!(error, "persist_spaces conflicts with read_only_spaces");
    }

    #[test]
    fn resolves_harness_options_by_precedence_and_projects_booleans() {
        let toml = "write_trace = false\nstage_subscribe = false";
        let env = [
            ("BRAIN_EVAL_WRITE_TRACE", "false"),
            ("BRAIN_EVAL_STAGE_SUBSCRIBE", "true"),
            ("BRAIN_EVAL_INGEST_WAIT", "ack"),
        ];
        for (cli, fields, env, stage_subscribe) in [
            (&[][..], "", &[][..], true),
            (&[][..], toml, &[][..], false),
            (&[][..], toml, &env[..], true),
            (&["--stage-subscribe=false"][..], toml, &env[..], false),
        ] {
            let plan = resolve_case(cli, fields, env).unwrap();
            assert!(!plan.write_trace());
            assert_eq!(plan.stage_subscribe(), stage_subscribe);
            let safe = plan.safe_projection();
            assert_eq!(safe["write_trace"].as_bool(), Some(false));
            assert_eq!(safe["stage_subscribe"].as_bool(), Some(stage_subscribe));
        }
    }

    #[test]
    fn derived_write_config_is_refused() {
        for (fields, env, setting) in [
            ("write_trace = true", &[][..], "write_trace"),
            ("", &[("BRAIN_EVAL_WRITE_TRACE", "true")][..], "write_trace"),
            ("ingest_wait = 'derived'", &[][..], "ingest_wait"),
            (
                "",
                &[("BRAIN_EVAL_INGEST_WAIT", "derived")][..],
                "BRAIN_EVAL_INGEST_WAIT",
            ),
        ] {
            let error = resolve_case(&["--validate-config"], fields, env)
                .err()
                .unwrap();
            assert!(error.contains(setting), "{error}");
            assert!(error.contains("Derived ENCODE is unavailable on exact space storage"));
        }

        let error = resolve_case(&["--validate-config", "--write-trace"], "", &[])
            .err()
            .unwrap();
        assert!(error.contains("write_trace"));
        assert!(error.contains("Derived ENCODE is unavailable on exact space storage"));
    }

    #[test]
    fn rejects_unknown_ingest_wait() {
        let error = resolve_case(&["--validate-config"], "ingest_wait = 'unknown'", &[])
            .err()
            .unwrap();
        assert_eq!(error, "ingest_wait requires ack");
    }

    #[test]
    fn rejects_invalid_harness_booleans_without_showing_input() {
        for (field, flag, env) in [
            ("write_trace", "write-trace", "BRAIN_EVAL_WRITE_TRACE"),
            (
                "stage_subscribe",
                "stage-subscribe",
                "BRAIN_EVAL_STAGE_SUBSCRIBE",
            ),
        ] {
            let cli = format!("--{flag}={KEY}");
            let toml = format!("{field} = '{KEY}'");
            for result in [
                resolve_case(&[&cli], "", &[]),
                resolve_case(&[], "", &[(env, KEY)]),
                resolve_case(&[], &toml, &[]),
            ] {
                let error = result.err().unwrap();
                assert!(error.contains(field), "{field}: {error}");
                assert!(!error.contains(KEY));
            }
        }
    }

    #[test]
    fn resolves_each_layer_and_prints_the_winning_values() {
        let plan = resolve_case(
            &[
                "dmr",
                "--dry-run",
                "--top-k=12",
                "--retrieval-only=false",
                "--all-questions",
            ],
            r#"
dataset = "locomo"
datasets_dir = "/dataset-must-not-be-opened"
output_dir = "/report-must-not-be-created"
top_k = 7
max_questions = 9
retrieval_only = true
question_ids = ["one", "two"]
question_type = ["single_hop"]
"#,
            &[
                ("BRAIN_EVAL_CONFIG", "ignored.toml"),
                ("BRAIN_EVAL_TOP_K", "invalid-overridden-input"),
                ("BRAIN_EVAL_OFFSET", "2"),
                ("BRAIN_EVAL_DATASET", "smoke"),
                ("BRAIN_EVAL_MAX_QUESTIONS", "8"),
                ("BRAIN_EVAL_NAMESPACE", "env-namespace"),
            ],
        )
        .unwrap();
        let safe = plan.safe_projection();
        assert!(plan.offline());
        assert!(!plan.retrieval_only());
        assert_eq!(plan.namespace(), "env-namespace");
        let config = plan.runner_config().as_run_config();
        assert_eq!(config.max_results, 12);
        assert_eq!(config.question_offset(), 2);
        assert_eq!(config.max_questions, None);
        assert_eq!(config.concurrency, 1);
        assert_eq!(config.repetitions, 1);
        assert_eq!(config.question_ids().unwrap(), ["one", "two"]);
        assert_eq!(config.question_types.as_deref().unwrap(), ["single_hop"]);
        assert_eq!(config.arms, [brain_eval::bench::config::EvalArm::Measured]);
        assert_eq!(safe["top_k"], config.max_results);
        assert_eq!(safe["offset"], config.question_offset());
        assert_eq!(safe["concurrency"], config.concurrency);
        assert_eq!(safe["dataset"], "dmr");
        assert_eq!(safe["datasets_dir"], "/dataset-must-not-be-opened");
        assert_eq!(safe["output_dir"], "/report-must-not-be-created");
    }

    #[test]
    fn config_path_can_come_from_env_or_be_absent() {
        let plan = resolve_with(
            &["--validate-config".into()],
            |name| match name {
                "BRAIN_EVAL_CONFIG" => Some("env.toml".into()),
                "TEST_BRAIN_TOKEN" => Some(TOKEN.into()),
                _ => None,
            },
            |path| {
                assert_eq!(path, Path::new("env.toml"));
                Ok(SERVICE.to_owned())
            },
        )
        .unwrap();
        assert!(plan.offline());

        let args = [
            "--endpoint=[::1]:9090",
            "--namespace=eval",
            "--service-space-id=15a99947-619a-4e8d-b116-0a02e1283ab1",
            "--data-token-env=TEST_BRAIN_TOKEN",
        ]
        .map(str::to_owned);
        let plan = resolve_with(
            &args,
            |name| (name == "TEST_BRAIN_TOKEN").then(|| TOKEN.into()),
            |_| panic!("no config file selected"),
        )
        .unwrap();
        assert_eq!(plan.endpoint(), "[::1]:9090".parse::<SocketAddr>().unwrap());
        assert_eq!(plan.safe_projection()["dataset"], "smoke");
        assert_eq!(plan.output_dir(), Path::new("eval-reports"));
        assert_eq!(plan.runner_config().as_run_config().max_questions, Some(3));
    }

    #[test]
    fn conflicting_selection_bounds_fail_within_a_layer() {
        for result in [
            resolve_case(&["--all-questions", "--max-questions=4"], "", &[]),
            resolve_case(&[], "all_questions = true\nmax_questions = 4", &[]),
            resolve_case(
                &[],
                "",
                &[
                    ("BRAIN_EVAL_ALL_QUESTIONS", "true"),
                    ("BRAIN_EVAL_MAX_QUESTIONS", "4"),
                ],
            ),
        ] {
            let error = result.err().unwrap();
            assert!(error.contains("all_questions") && error.contains("max_questions"));
        }

        let plan = resolve_case(&["--max-questions=2"], "all_questions = true", &[]).unwrap();
        assert_eq!(plan.runner_config().as_run_config().max_questions, Some(2));
        let plan = resolve_case(
            &[],
            "all_questions = true",
            &[("BRAIN_EVAL_MAX_QUESTIONS", "5")],
        )
        .unwrap();
        assert_eq!(plan.runner_config().as_run_config().max_questions, Some(5));
    }

    #[test]
    fn rejects_bad_cli_syntax_before_reading_config_or_environment() {
        for values in [
            &["--admin-key-env=private-proxy-key"][..],
            &["smoke", "--dataset=private-proxy-key"],
            &["--top-k=10", "--top-k=private-proxy-key"],
            &["--dry-run=private-proxy-key"],
            &["--output-dir", "--dry-run"],
        ] {
            let args = values
                .iter()
                .map(|value| (*value).to_owned())
                .collect::<Vec<_>>();
            let error = resolve_with(
                &args,
                |_| panic!("invalid CLI must not read environment"),
                |_| panic!("invalid CLI must not read config"),
            )
            .err()
            .unwrap();
            assert!(!error.contains(KEY));
        }
    }

    #[test]
    fn rejects_unknown_fields_and_malformed_toml_without_showing_input() {
        for fields in [
            "private_brain_token = 'private-proxy-key'",
            "judge_model = 'private-proxy-key",
        ] {
            let error = resolve_case(&[], fields, &[]).err().unwrap();
            assert!(error.contains("config"));
            assert!(!error.contains("private"));
        }

        let error = resolve_with(&["--config=.".into()], |_| None, read_config)
            .err()
            .unwrap();
        assert!(error.contains("config"));
        let error = resolve_with(&["--config=.env".into()], |_| None, read_config)
            .err()
            .unwrap();
        assert!(error.contains("config"));
        assert!(!error.contains(".env"));
    }

    #[test]
    fn refuses_invalid_fields_without_showing_input() {
        for (cli, expected) in [
            ("--endpoint=private-proxy-key", "endpoint"),
            ("--endpoint=127.0.0.1:0", "endpoint"),
            ("--namespace=*", "namespace"),
            (
                "--service-space-id=00000000-0000-0000-0000-000000000000",
                "service_space_id",
            ),
            ("--dataset=invalid-private-proxy-key", "dataset"),
            ("--output-dir=", "output_dir"),
            ("--question-ids=one, one", "question_ids"),
            ("--question-type=SingleHop", "question_type"),
            ("--offset=-1", "offset"),
            ("--max-questions=0", "max_questions"),
            ("--top-k=4294967295", "top_k"),
            ("--concurrency=0", "concurrency"),
            ("--repetitions=0", "repetitions"),
            ("--retrieval-only=maybe", "retrieval_only"),
            ("--metrics-url=http:///metrics", "metrics_url"),
            (
                "--proxy-base-url=https://private-proxy-key@proxy.test/v1",
                "proxy_base_url",
            ),
            (
                "--anthropic-base-url=https://proxy.test/v1/chat/completions",
                "anthropic_base_url",
            ),
            ("--data-token-env=private-proxy-key", "data_token_env"),
            ("--data-token-env=MISSING_TOKEN", "data_token_env"),
            ("--judge-model=gpt-5", "judge_model"),
            ("--synth-model=gpt-4o-mini", "synth_model"),
        ] {
            let error = resolve_case(&[cli], "", &[]).err().unwrap();
            assert!(error.contains(expected), "{expected}: {error}");
            assert!(!error.contains(KEY));
        }

        let error = resolve_case(&[], "top_k = 'private-proxy-key'", &[])
            .err()
            .unwrap();
        assert!(error.contains("top_k"));
        assert!(!error.contains(KEY));
        let error = resolve_case(&[], "", &[("TEST_BRAIN_TOKEN", "padded-token ")])
            .err()
            .unwrap();
        assert!(error.contains("data_token_env"));
        assert!(!error.contains("padded-token"));

        let error = resolve_with(&[], |_| None, |_| panic!("no config file selected"))
            .err()
            .unwrap();
        assert!(error.contains("endpoint"));
    }

    #[test]
    fn provider_urls_are_validated_before_scoring_or_credentials() {
        for (flag, field) in [
            ("proxy-base-url", "proxy_base_url"),
            ("openai-base-url", "openai_base_url"),
            ("anthropic-base-url", "anthropic_base_url"),
        ] {
            for base in [
                "https://proxy.test:0/v1",
                "https://proxy.test/v1?private-proxy-key",
                "https://private-proxy-key@proxy.test/v1",
                "https://proxy.test/v1/messages/",
                "https://proxy.test/v1/chat/completions",
            ] {
                let option = format!("--{flag}={base}");
                for (offline, retrieval) in [
                    ("--validate-config", "--retrieval-only"),
                    ("--dry-run", "--retrieval-only=false"),
                ] {
                    let args =
                        ["--config=eval.toml", offline, retrieval, &option].map(str::to_owned);
                    let error = resolve_with(
                        &args,
                        |name| match name {
                            "TEST_BRAIN_TOKEN" | "UNSET_PROVIDER_KEY" => {
                                panic!("credential lookup before provider URL validation")
                            }
                            _ => None,
                        },
                        |_| {
                            Ok(format!(
                                "{SERVICE}\nsynth_model = 'claude-sonnet-4-6'\nproxy_key_env = 'UNSET_PROVIDER_KEY'"
                            ))
                        },
                    )
                    .err()
                    .unwrap();
                    assert!(error.starts_with(field), "{error}");
                    assert!(!error.contains(KEY));
                    assert!(!error.contains(base));
                }
            }
        }
    }

    #[test]
    fn metrics_url_accepts_a_complete_scrape_path() {
        let url = "https://metrics.test/exporter/messages";
        let plan = resolve_case(
            &["--validate-config", &format!("--metrics-url={url}")],
            "",
            &[],
        )
        .unwrap();
        assert_eq!(plan.metrics_url().unwrap().as_str(), url);
    }

    #[cfg(feature = "live-llm")]
    #[test]
    fn both_scoring_slots_accept_the_shared_v1_base_with_cli_precedence() {
        let plan = resolve_case(
            &["--dry-run", "--proxy-base-url=https://shared.test/v1"],
            r#"
proxy_base_url = "https://toml.test/v1"
proxy_key_env = "TEST_PROXY_KEY"
synth_model = "claude-sonnet-4-6"
"#,
            &[
                ("BRAIN_EVAL_PROXY_BASE_URL", "https://env.test/v1"),
                ("TEST_PROXY_KEY", KEY),
            ],
        )
        .unwrap();
        assert!(plan.judge_binding().is_some());
        assert!(plan.synth_binding().is_some());
        let safe = plan.safe_projection();
        for slot in ["judge", "synth"] {
            assert_eq!(safe[slot]["base_url"], "https://shared.test/v1");
        }
    }

    #[cfg(feature = "live-llm")]
    #[test]
    fn active_dialects_share_secret_lookup_and_keep_values_out_of_output() {
        let key_reads = Cell::new(0);
        let token_reads = Cell::new(0);
        let args = ["--config=eval.toml", "--validate-config"].map(str::to_owned);
        let plan = resolve_with(
            &args,
            |name| match name {
                "TEST_BRAIN_TOKEN" => {
                    token_reads.set(token_reads.get() + 1);
                    Some(TOKEN.into())
                }
                "TEST_PROXY_KEY" => {
                    key_reads.set(key_reads.get() + 1);
                    Some(KEY.into())
                }
                _ => None,
            },
            |_| {
                Ok(format!(
                    r#"{SERVICE}
proxy_base_url = "https://shared.test/v1"
proxy_key_env = "TEST_PROXY_KEY"
synth_model = "claude-sonnet-4-6"
anthropic_base_url = "https://anthropic.test/v1"
"#
                ))
            },
        )
        .unwrap();
        assert_eq!(key_reads.get(), 1);
        assert_eq!(token_reads.get(), 1);
        assert_eq!(plan.data_token().expose_secret(), TOKEN);
        assert!(plan.judge_binding().is_some());
        assert!(plan.synth_binding().is_some());
        let safe = plan.safe_projection();
        assert_eq!(safe["judge"]["model"], DEFAULT_OPENAI_MODEL);
        assert_eq!(safe["judge"]["base_url"], "https://shared.test/v1");
        assert_eq!(safe["synth"]["base_url"], "https://anthropic.test/v1");
        assert_eq!(safe["synth"]["provider"], "anthropic");
        assert_eq!(safe["synth"]["key_env"], "TEST_PROXY_KEY");
        let printable = safe.to_string();
        assert!(!printable.contains(KEY));
        assert!(!printable.contains(TOKEN));
    }

    #[test]
    fn each_scoring_slot_checks_build_capability_before_credentials() {
        for (field, flag, slot) in [
            ("judge_model", "--judge-model=claude-sonnet-4-6", "judge"),
            ("synth_model", "--synth-model=claude-sonnet-4-6", "synth"),
        ] {
            let args = ["--config=eval.toml", flag].map(str::to_owned);
            let result = resolve_with(
                &args,
                |name| match name {
                    "TEST_BRAIN_TOKEN" | "TEST_PROVIDER_KEY" if !cfg!(feature = "live-llm") => {
                        panic!("credential lookup before scoring capability check")
                    }
                    "TEST_BRAIN_TOKEN" => Some(TOKEN.into()),
                    "TEST_PROVIDER_KEY" => Some(KEY.into()),
                    _ => None,
                },
                |_| {
                    Ok(format!(
                        "{SERVICE}\nanthropic_key_env = 'TEST_PROVIDER_KEY'"
                    ))
                },
            );
            if cfg!(feature = "live-llm") {
                let plan = result.unwrap().safe_projection();
                assert_eq!(plan[slot]["enabled"], true);
                assert_eq!(plan[slot]["provider"], "anthropic");
                let other = if slot == "judge" { "synth" } else { "judge" };
                assert_eq!(plan[other]["enabled"], false);
            } else {
                assert_eq!(
                    result.err().unwrap(),
                    format!("{field} requires the live-llm build feature")
                );
            }
        }
    }

    #[test]
    fn retrieval_only_validates_provider_configuration_without_reading_provider_secrets() {
        let fields = r#"
judge_model = "claude-sonnet-4-6"
proxy_base_url = "https://shared.test/v1"
proxy_key_env = "UNSET_PROVIDER_KEY"
"#;
        let plan = resolve_case(&["--retrieval-only"], fields, &[]).unwrap();
        assert!(plan.retrieval_only());
        assert!(plan.judge_binding().is_none());
        assert!(plan.synth_binding().is_none());
        let error = resolve_case(&[], fields, &[]).err().unwrap();
        let expected = if cfg!(feature = "live-llm") {
            "proxy_key_env"
        } else {
            "judge_model requires the live-llm build feature"
        };
        assert!(error.contains(expected));
        assert!(!error.contains("UNSET_PROVIDER_KEY"));
        let error = resolve_case(
            &["--retrieval-only", "--proxy-base-url=file:///v1"],
            fields,
            &[],
        )
        .err()
        .unwrap();
        assert!(error.contains("proxy_base_url"));
        let error = resolve_case(&["--retrieval-only", "--judge-model=gpt-5"], fields, &[])
            .err()
            .unwrap();
        assert!(error.contains("judge_model"));

        let plan = resolve_case(&[], "", &[]).unwrap();
        assert!(plan.judge_binding().is_none());
        assert!(plan.synth_binding().is_none());
        assert_eq!(
            plan.safe_projection()["judge"]["model"],
            DEFAULT_OPENAI_MODEL
        );
        let error = resolve_case(&["--judge-model=claude-sonnet-4-6"], "", &[])
            .err()
            .unwrap();
        let expected = if cfg!(feature = "live-llm") {
            "anthropic_key_env"
        } else {
            "judge_model requires the live-llm build feature"
        };
        assert!(error.contains(expected));
    }

    #[cfg(feature = "live-llm")]
    #[test]
    fn provider_specific_bindings_override_the_shared_binding() {
        let plan = resolve_case(
            &[],
            r#"
judge_model = "claude-sonnet-4-6"
anthropic_key_env = "ANTHROPIC_TEST_KEY"
proxy_key_env = "SHARED_TEST_KEY"
"#,
            &[
                ("ANTHROPIC_TEST_KEY", "private-anthropic-key"),
                ("SHARED_TEST_KEY", KEY),
            ],
        )
        .unwrap();
        let safe = plan.safe_projection();
        assert_eq!(safe["judge"]["key_env"], "ANTHROPIC_TEST_KEY");
        assert_eq!(safe["synth"]["key_env"], "SHARED_TEST_KEY");
        assert_eq!(
            safe["judge"]["base_url"],
            ProviderDialect::Anthropic.base_url()
        );
        assert_eq!(
            safe["synth"]["base_url"],
            ProviderDialect::OpenAi.base_url()
        );
    }
}
