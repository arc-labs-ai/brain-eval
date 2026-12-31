//! One step per group of settings, each turning its settings into domain
//! values.

use std::net::SocketAddr;
use std::num::{NonZeroU32, NonZeroUsize};
use std::str::FromStr;

use ::toml::{Table, Value};
use uuid::Uuid;

use super::{Builder, Connection, Execution, IngestTuning};
use crate::client::auth::DEFAULT_ADMIN_PORT;
use crate::client::harness::IngestPolicy;
use crate::config::layers::Origin;
use crate::config::settings::ConfigError;
use crate::domain::{
    Answerability, ConversationId, Dialect, Endpoint, HttpUrl, IdSet, IngestScope, KeyEnv, Limit,
    ManifestPath, ModelChoice, ModelId, Models, Namespace, Provider, ProviderBaseUrl, ProviderSet,
    Provisioning, Repetition, Role, RunTarget, Scorers, ScoringMode, Selection, SpaceRef, TurnCap,
    TypeSet, Window,
};
use crate::engine::{machine_parallelism, PoolConfig};
use crate::llm::DEFAULT_OPENAI_MODEL;

const POOLS: [&str; 6] = [
    "spaces_writing",
    "settle",
    "brain_reads",
    "llm",
    "provider_rpm",
    "provider_tpm",
];

impl Builder<'_> {
    pub fn connection(&mut self) -> Result<Connection, ConfigError> {
        Ok(Connection {
            endpoint: self.required("brain.endpoint", |text| {
                text.parse::<SocketAddr>()
                    .ok()
                    .filter(|address| address.port() != 0)
                    .ok_or("requires an IP address and nonzero port")
            })?,
            namespace: self.required("brain.namespace", Namespace::from_str)?,
            service_space: self.required("brain.service_space", |text| {
                Uuid::parse_str(text)
                    .ok()
                    .filter(|id| !id.is_nil())
                    .ok_or("requires a non-nil UUID")
            })?,
            data_token_env: self.required("brain.data_token_env", KeyEnv::from_str)?,
            gateway_url: self.required("brain.gateway_url", HttpUrl::from_str)?,
            metrics_url: self.parse("brain.metrics_url", HttpUrl::from_str)?,
            require_schema: self.required("brain.require_schema", bool::from_str)?,
        })
    }

    pub fn selection(&mut self) -> Result<Selection, ConfigError> {
        let conversation = self.parse("select.conversation", ConversationId::from_str)?;
        let ids = self.list("select.ids")?.map(IdSet::new).transpose()?;
        let types = self
            .list("select.types")?
            .map(|tags| tags.join(",").parse::<TypeSet>())
            .transpose()?;
        let offset = self.required("select.offset", |text| {
            text.parse::<usize>().map_err(|_| "requires a whole number")
        })?;
        let limit = self.required("select.limit", Limit::from_str)?;
        let answerable = if self.required("select.answerable", bool::from_str)? {
            Answerability::FromIngested
        } else {
            Answerability::Any
        };
        Ok(Selection::new(
            conversation,
            ids,
            types,
            Window::new(offset, limit),
            answerable,
        ))
    }

    pub fn target(
        &mut self,
        connection: &Connection,
        selection: &Selection,
    ) -> Result<RunTarget, ConfigError> {
        let keep_space = self.required("target.keep_space", bool::from_str)?;
        Ok(self
            .target_spaces(connection, selection)?
            .keeping_spaces(keep_space)?)
    }

    fn target_spaces(
        &mut self,
        connection: &Connection,
        selection: &Selection,
    ) -> Result<RunTarget, ConfigError> {
        let spec = self.required("target", |text| Ok::<_, &str>(text.to_owned()))?;
        let ingest = self
            .raw("ingest")?
            .ok_or_else(|| ConfigError::new("ingest", "is required"))?;
        let ingest_set = *ingest.origin() != Origin::Default;
        let scope = match ingest.value().text() {
            Some("none") => None,
            Some(text) => Some(IngestScope::new(text.parse::<TurnCap>()?)),
            None => return Err(ConfigError::new("ingest", "requires a single value")),
        };
        let record = self.parse("target.record", ManifestPath::from_str)?;
        let space_key = self.parse("target.space_key_env", KeyEnv::from_str)?;
        let namespace_key = self.parse("target.namespace_key_env", KeyEnv::from_str)?;
        let (kind, rest) = spec
            .split_once(':')
            .map_or((spec.as_str(), None), |(kind, rest)| (kind, Some(rest)));
        let refuse = |misplaced: bool, setting: &str, reason: &str| {
            if misplaced {
                Err(ConfigError::new(setting, reason))
            } else {
                Ok(())
            }
        };
        refuse(
            record.is_some() && kind != "fresh",
            "target.record",
            "requires a fresh target",
        )?;
        refuse(
            space_key.is_some() && kind != "existing",
            "target.space_key_env",
            "requires an existing target",
        )?;
        refuse(
            namespace_key.is_some() && spec != "fresh:dashboard",
            "target.namespace_key_env",
            "requires a fresh:dashboard target",
        )?;
        let name = |text: &str| ConfigError::new("target", text);
        match (kind, rest) {
            ("fresh", None | Some("service" | "dashboard")) => {
                let provisioning = match namespace_key {
                    Some(namespace_key) => Provisioning::Dashboard { namespace_key },
                    None if rest == Some("dashboard") => {
                        return Err(ConfigError::new(
                            "target.namespace_key_env",
                            "is required for a fresh:dashboard target",
                        ))
                    }
                    None => Provisioning::Service,
                };
                let scope = scope.ok_or_else(|| {
                    ConfigError::new("ingest", "none requires an existing target")
                })?;
                if !connection.gateway_url.https_or_loopback()
                    && matches!(provisioning, Provisioning::Dashboard { .. })
                {
                    return Err(ConfigError::new(
                        "brain.gateway_url",
                        "requires HTTPS or a loopback HTTP endpoint",
                    ));
                }
                Ok(RunTarget::fresh(provisioning, record, scope, selection)?)
            }
            ("existing", Some(space)) => {
                let space = space.parse::<SpaceRef>()?;
                let key = space_key.ok_or_else(|| {
                    ConfigError::new(
                        "target.space_key_env",
                        "is required for an existing target",
                    )
                })?;
                let namespace = &connection.namespace;
                Ok(RunTarget::existing(space, key, scope, namespace, selection)?)
            }
            ("recorded" | "replay", Some(value)) => {
                refuse(ingest_set, "ingest", "requires a fresh or existing target")?;
                if kind == "recorded" {
                    let namespace = value
                        .parse::<Namespace>()
                        .map_err(|error| name(&error.to_string()))?;
                    Ok(RunTarget::recorded(
                        namespace,
                        &connection.namespace,
                        selection,
                    )?)
                } else {
                    let manifest = value
                        .parse::<ManifestPath>()
                        .map_err(|error| name(&error.to_string()))?;
                    Ok(RunTarget::replay(manifest, selection)?)
                }
            }
            _ => Err(name(
                "requires fresh[:service|dashboard], existing:<namespace>/<space>, recorded:<namespace> or replay:<manifest>",
            )),
        }
    }

    /// In a build without `live-llm`, a fully scored run that names a model
    /// or a provider is refused before either is checked: no model could be
    /// called.
    pub fn live_llm_gate(&self) -> Result<(), ConfigError> {
        if cfg!(feature = "live-llm") {
            return Ok(());
        }
        let full = self
            .resolver
            .lookup("scoring.mode")?
            .is_some_and(|mode| mode.value().text() == Some("full"));
        let mut named = ["scoring.judge", "scoring.synth"].into_iter().chain(
            [Provider::Proxy, Provider::OpenAi, Provider::Anthropic]
                .into_iter()
                .flat_map(|provider| [provider.base_setting(), provider.key_setting()]),
        );
        if full && named.any(|key| matches!(self.resolver.lookup(key), Ok(Some(_)))) {
            return Err(ConfigError::new(
                "scoring.judge",
                "requires the live-llm build feature",
            ));
        }
        Ok(())
    }

    pub fn providers(&mut self) -> Result<ProviderSet, ConfigError> {
        let mut set = ProviderSet::default();
        for provider in [Provider::Proxy, Provider::OpenAi, Provider::Anthropic] {
            let base = self.parse(provider.base_setting(), |text| {
                ProviderBaseUrl::parse(text, provider)
            })?;
            let Some(key) = self.parse(provider.key_setting(), KeyEnv::from_str)? else {
                if base.is_some() {
                    return Err(ConfigError::new(
                        provider.key_setting(),
                        "is required with a base URL",
                    ));
                }
                continue;
            };
            let dialect = match provider {
                Provider::Proxy => None,
                Provider::OpenAi => Some(Dialect::OpenAi),
                Provider::Anthropic => Some(Dialect::Anthropic),
            };
            let base = match (base, dialect) {
                (Some(base), _) => base,
                (None, Some(dialect)) => {
                    let base = ProviderBaseUrl::parse(dialect.base_url(), provider)?;
                    let shown = Value::String(base.as_str().to_owned());
                    self.derived(provider.base_setting(), shown);
                    base
                }
                (None, None) => {
                    return Err(ConfigError::new(
                        provider.base_setting(),
                        "is required with a key",
                    ))
                }
            };
            set = set.with(provider, Endpoint::new(base, key))?;
        }
        Ok(set)
    }

    pub fn scoring(
        &mut self,
        providers: &ProviderSet,
        target: &RunTarget,
        repetition: &Repetition,
    ) -> Result<ScoringMode, ConfigError> {
        let mode = self.required("scoring.mode", |text| match text {
            "full" | "retrieval" | "list" => Ok(text.to_owned()),
            _ => Err("requires full, retrieval or list"),
        })?;
        let judge = self.model("scoring.judge", Role::Judge)?;
        let synth = self.model("scoring.synth", Role::Synth)?;
        if mode == "full" {
            return Ok(ScoringMode::full(Scorers::resolve(
                judge, synth, providers,
            )?));
        }
        let (ModelChoice::Explicit(judge) | ModelChoice::Default(judge)) = judge;
        let (ModelChoice::Explicit(synth) | ModelChoice::Default(synth)) = synth;
        let models = Models::new(judge, synth);
        if mode == "retrieval" {
            return Ok(ScoringMode::RetrievalOnly(models));
        }
        Ok(ScoringMode::list_only(models, target, repetition)?)
    }

    /// A model set in any layer is the operator's choice; otherwise the
    /// evaluator default.
    fn model(&mut self, key: &str, role: Role) -> Result<ModelChoice, ConfigError> {
        if let Some(model) = self.parse(key, |text| ModelId::parse(text, role))? {
            return Ok(ModelChoice::Explicit(model));
        }
        self.derived(key, Value::String(DEFAULT_OPENAI_MODEL.to_owned()));
        Ok(ModelChoice::Default(ModelId::parse(
            DEFAULT_OPENAI_MODEL,
            role,
        )?))
    }

    pub fn ingest(&mut self, endpoint: SocketAddr) -> Result<IngestTuning, ConfigError> {
        let window = self.number::<NonZeroUsize>("ingest.window")?;
        let key = "ingest.stall_timeout_secs";
        let stall_timeout_secs = match self.number::<NonZeroU32>(key)? {
            Some(seconds) => seconds,
            None => {
                let seconds = IngestPolicy::DEFAULT_STALL_SECS;
                self.derived(key, Value::Integer(seconds.get().into()));
                seconds
            }
        };
        let bounds_token_env = self.parse("ingest.bounds_token_env", KeyEnv::from_str)?;
        let mut bounds_url = self.parse("ingest.bounds_url", HttpUrl::from_str)?;
        if bounds_url.is_some() && bounds_token_env.is_none() {
            return Err(ConfigError::new(
                "ingest.bounds_token_env",
                "is required because the bounds route needs its token",
            ));
        }
        if bounds_url.is_none() && bounds_token_env.is_some() {
            let admin = SocketAddr::new(endpoint.ip(), DEFAULT_ADMIN_PORT);
            let url = format!("http://{admin}/v1/bounds")
                .parse::<HttpUrl>()
                .map_err(|_| ConfigError::new("ingest.bounds_url", "cannot be derived"))?;
            self.derived("ingest.bounds_url", Value::String(url.to_string()));
            bounds_url = Some(url);
        }
        Ok(IngestTuning {
            window,
            stall_timeout_secs,
            bounds_url,
            bounds_token_env,
        })
    }

    pub fn execution(&mut self) -> Result<Execution, ConfigError> {
        let fallback = match self.number::<NonZeroUsize>("scheduler.fallback")? {
            Some(fallback) => fallback,
            None => {
                let machine = machine_parallelism();
                let shown = i64::try_from(machine.get()).unwrap_or(i64::MAX);
                self.derived("scheduler.fallback", Value::Integer(shown));
                machine
            }
        };
        let mut table = Table::new();
        for pool in POOLS {
            if let Some(limit) = self.number::<NonZeroUsize>(&format!("scheduler.{pool}"))? {
                let limit = i64::try_from(limit.get()).unwrap_or(i64::MAX);
                table.insert(pool.to_owned(), Value::Integer(limit));
            }
        }
        if let Some(samples) = self.number::<usize>("scheduler.latency_samples")? {
            let samples = i64::try_from(samples).unwrap_or(i64::MAX);
            table.insert("latency_samples".to_owned(), Value::Integer(samples));
        }
        let pools: PoolConfig = Value::Table(table)
            .try_into()
            .map_err(|_| ConfigError::new("scheduler", "holds an invalid pool limit"))?;
        if !pools.valid_capacity(fallback.get()) {
            return Err(ConfigError::new(
                "scheduler",
                "pool capacity exceeds the executor limit",
            ));
        }
        Ok(Execution {
            pools,
            fallback,
            arms: self.arms()?,
            question_error_limit: self.number("run.question_error_limit")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{CliLayer, EnvLayer, Provenance, Resolver};

    #[test]
    fn a_configured_bounds_url_without_its_token_is_refused() {
        let cli = CliLayer::new([(
            "ingest.bounds_url",
            "http://127.0.0.1:9092/v1/bounds".to_owned(),
        )])
        .unwrap();
        let env = EnvLayer::new(|_| None).unwrap();
        let mut builder = Builder {
            resolver: Resolver::new(&cli, &env, None, None),
            env: &env,
            provenance: Provenance::default(),
        };

        let error = builder
            .ingest("127.0.0.1:9090".parse().unwrap())
            .unwrap_err();
        assert_eq!(error.setting(), "ingest.bounds_token_env");
        assert!(error
            .to_string()
            .contains("the bounds route needs its token"));
    }
}
