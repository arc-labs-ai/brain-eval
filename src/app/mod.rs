//! One use case per verb. Each turns its parsed arguments into the
//! configuration it needs and decides its own exit status.

pub mod inspect;
mod plan;
mod run;

use std::path::Path;

pub use plan::plan;
pub use run::{cleanup, resume, run};

use crate::cli::{RunArgs, RunIdArgs};
use crate::config::{
    resolve_recorded, resolve_run, ConfigError, EnvLayer, Redactor, RunConfig, TomlLayer,
    PROJECT_FILE,
};
use crate::run::RunFolder;

/// Resolve the run `args` describe: command line, then `BRAIN_EVAL_*`
/// variables, then the settings file, then the profile, then defaults.
///
/// # Errors
/// Refuses the first invalid setting, naming it.
pub fn resolve(args: &RunArgs) -> Result<RunConfig, ConfigError> {
    let cli = args.cli_layer()?;
    let env = EnvLayer::process()?;
    resolve_run(&cli, &env, Some(Path::new(PROJECT_FILE)))
}

/// Resolve the recorded run `args` names from its `config.resolved.toml` alone,
/// reading only secrets from the environment.
///
/// # Errors
/// Refuses a run that cannot be found, a recorded file that no longer
/// resolves, and one whose scoring method or benchmark now resolves
/// differently from the record.
pub fn resolve_resume(args: &RunIdArgs) -> Result<(RunConfig, RunFolder), String> {
    let (config, folder) = resolve_recorded_run(args)?;
    let identity = folder.identity();
    if config.profile_sha256() != identity.profile_hash()
        || config.benchmark().id() != identity.suite()
    {
        return Err("the recorded scoring method or benchmark changed".into());
    }
    Ok((config, folder))
}

/// Resolve the recorded run `args` names from its `config.resolved.toml`
/// alone, reading only secrets from the environment, for a verb that acts on
/// the run's spaces rather than its scores.
///
/// # Errors
/// Refuses a run that cannot be found and a recorded file that no longer
/// resolves.
pub fn resolve_recorded_run(args: &RunIdArgs) -> Result<(RunConfig, RunFolder), String> {
    let folder =
        inspect::folder(args.root(), Some(args.id())).map_err(|error| error.to_string())?;
    let text = folder
        .resolved_config()
        .map_err(|error| error.to_string())?;
    let file = folder.path().join("config.resolved.toml");
    let toml =
        TomlLayer::parse(&file.display().to_string(), &text).map_err(|error| error.to_string())?;
    let config =
        resolve_recorded(&toml, &EnvLayer::process_secrets()).map_err(|error| error.to_string())?;
    Ok((config, folder))
}

/// Install the stderr diagnostics subscriber, filtered by `RUST_LOG`
/// (default `info`), removing every value `redactor` knows from each line.
pub fn init_tracing(redactor: Redactor) {
    struct DiagnosticWriter<'a>(&'a Redactor);

    impl std::io::Write for DiagnosticWriter<'_> {
        fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
            let message = self.0.diagnostic(&String::from_utf8_lossy(buffer));
            std::io::Write::write_all(&mut std::io::stderr().lock(), message.as_bytes())?;
            Ok(buffer.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            std::io::Write::flush(&mut std::io::stderr().lock())
        }
    }

    struct DiagnosticOutput(Redactor);

    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for DiagnosticOutput {
        type Writer = DiagnosticWriter<'a>;

        fn make_writer(&'a self) -> Self::Writer {
            DiagnosticWriter(&self.0)
        }
    }

    use tracing_subscriber::{fmt, EnvFilter};

    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    fmt()
        .with_env_filter(filter)
        .with_writer(DiagnosticOutput(redactor))
        .init();
}
