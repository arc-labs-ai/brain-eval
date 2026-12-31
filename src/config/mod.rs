//! Run configuration: every setting declared once, resolved through one
//! precedence order, built into an immutable [`RunConfig`] and rendered as a
//! redacted plan.

mod benchmarks;
mod builder;
mod datasets;
mod layers;
mod redact;
mod resolver;
mod secrets;
mod server;
mod settings;
#[cfg(test)]
mod tests;
mod view;

pub use benchmarks::resolve_benchmark;
pub use builder::{
    resolve_recorded, resolve_run, runs_dir, Connection, Execution, Files, IngestTuning, RunConfig,
    PROJECT_FILE,
};
pub use datasets::{datasets_dir, DatasetsDir};
pub use layers::{
    current_prompts, process_environment, CliLayer, Defaults, EnvLayer, Layer, Origin,
    ProfileLayer, Raw, TomlLayer,
};
pub use redact::{OutputEncoding, RedactedWriter, Redactor};
pub use resolver::{Entry, Provenance, Resolved, Resolver};
pub use secrets::{SecretBinder, Secrets};
pub use server::ServerRun;
pub use settings::{find as find_setting, ConfigError, Flag, Kind, Setting, SETTINGS};
pub use view::PlanView;
