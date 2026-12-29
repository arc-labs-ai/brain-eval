//! A run against a server the caller reaches through a service principal
//! it holds, built through the same resolver as a command-line run: the
//! binding supplies the connection and token, the caller's settings take
//! the place of command-line values, and every other setting takes its
//! default. The process environment is not read.

use std::ffi::OsString;

use super::builder::{resolve_run, RunConfig};
use super::layers::{CliLayer, EnvLayer};
use super::settings::ConfigError;
use crate::client::ServiceBinding;

/// The variable the binding's token is bound under.
const TOKEN_VARIABLE: &str = "BRAIN_EVAL_SERVICE_TOKEN";

/// The settings of a run against one service binding, before they are
/// built.
pub struct ServerRun {
    values: Vec<(&'static str, String)>,
    token: OsString,
}

impl RunConfig {
    /// A run through `binding`, the benchmark and every other setting given
    /// by [`ServerRun::set`].
    #[must_use]
    pub fn for_server(binding: &ServiceBinding) -> ServerRun {
        let mut values = vec![
            ("brain.endpoint", binding.endpoint().to_string()),
            ("brain.namespace", binding.namespace().to_owned()),
            ("brain.service_space", binding.space().to_string()),
            ("brain.data_token_env", TOKEN_VARIABLE.to_owned()),
        ];
        if let Some(metrics) = binding.metrics() {
            values.push(("brain.metrics_url", format!("http://{metrics}/metrics")));
        }
        ServerRun {
            values,
            token: binding.token().expose_secret().into(),
        }
    }
}

impl ServerRun {
    /// Set the setting `key` to `value`, replacing a value set before.
    #[must_use]
    pub fn set(mut self, key: &'static str, value: impl Into<String>) -> Self {
        self.values.retain(|(held, _)| *held != key);
        self.values.push((key, value.into()));
        self
    }

    /// Resolve and build the run.
    ///
    /// # Errors
    /// Refuses a key no setting declares and every setting the builder
    /// refuses.
    pub fn build(self) -> Result<RunConfig, ConfigError> {
        let Self { values, token } = self;
        let cli = CliLayer::new(values)?;
        let env = EnvLayer::new(move |name| (name == TOKEN_VARIABLE).then(|| token.clone()))?;
        resolve_run(&cli, &env, None)
    }
}
