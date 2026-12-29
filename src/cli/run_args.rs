//! The run-family flags, generated from the settings table: each setting
//! with a flag becomes `--<flag>`, grouped by its section, with its
//! environment variable and default in the help. Provider endpoints are
//! given together as `--provider NAME=URL,key_env=VAR`.

use clap::{Arg, ArgAction, ArgMatches, Args, Command, FromArgMatches, Subcommand};

use crate::config::{CliLayer, ConfigError, Kind, Setting, SETTINGS};
use crate::domain::Provider;

/// The flag spelling every provider endpoint shares.
const PROVIDER: &str = "provider";

/// A benchmark and the run settings given on the command line.
#[derive(Debug, Clone, clap::Args)]
pub struct RunArgs {
    /// Benchmark: smoke, locomo, longmemeval-s, dmr, beam, rule-execution (default smoke) [env: BRAIN_EVAL_BENCH]
    #[arg(value_name = "BENCH")]
    bench: Option<String>,
    #[command(flatten)]
    flags: RunFlags,
}

impl RunArgs {
    /// The command-line layer: the benchmark and every setting flag.
    ///
    /// # Errors
    /// Refuses a malformed `--provider` and a setting given twice.
    pub fn cli_layer(&self) -> Result<CliLayer, ConfigError> {
        let bench = self.bench.iter().map(|bench| ("bench", bench.clone()));
        let providers = self
            .flags
            .providers
            .iter()
            .map(|spec| provider_settings(spec))
            .collect::<Result<Vec<_>, _>>()?;
        CliLayer::new(
            bench
                .chain(
                    self.flags
                        .values
                        .iter()
                        .map(|(key, value)| (*key, value.clone())),
                )
                .chain(providers.into_iter().flatten()),
        )
    }
}

/// The plannable verbs.
#[derive(Debug, Subcommand)]
pub enum PlanCommand {
    /// The plan `brain-eval run` would execute.
    Run(PlanRunArgs),
}

/// `plan run`: the run's arguments and the output format.
#[derive(Debug, clap::Args)]
pub struct PlanRunArgs {
    /// Print the plan as JSON instead of `key = value  # origin` lines.
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    run: RunArgs,
}

impl PlanRunArgs {
    /// Whether the plan prints as JSON.
    #[must_use]
    pub const fn json(&self) -> bool {
        self.json
    }

    /// The run planned.
    #[must_use]
    pub const fn run(&self) -> &RunArgs {
        &self.run
    }
}

/// The setting flags given, in table order, and the raw `--provider` specs.
#[derive(Debug, Clone, Default)]
pub struct RunFlags {
    values: Vec<(&'static str, String)>,
    providers: Vec<String>,
}

impl FromArgMatches for RunFlags {
    fn from_arg_matches(matches: &ArgMatches) -> Result<Self, clap::Error> {
        let mut flags = Self::default();
        for setting in SETTINGS.iter().filter(|setting| setting.cli().is_some()) {
            if let Some(values) = matches.get_many::<String>(setting.key()) {
                flags
                    .values
                    .extend(values.map(|value| (setting.key(), value.clone())));
            }
        }
        if let Some(specs) = matches.get_many::<String>(PROVIDER) {
            flags.providers.extend(specs.cloned());
        }
        Ok(flags)
    }

    fn update_from_arg_matches(&mut self, matches: &ArgMatches) -> Result<(), clap::Error> {
        *self = Self::from_arg_matches(matches)?;
        Ok(())
    }
}

impl Args for RunFlags {
    fn augment_args(command: Command) -> Command {
        let command = command.args(SETTINGS.iter().filter_map(flag));
        command.arg(
            Arg::new(PROVIDER)
                .long(PROVIDER)
                .value_name("NAME=URL,key_env=VAR")
                .action(ArgAction::Append)
                .help_heading("Scoring")
                .help(
                    "model provider endpoint, repeatable; NAME is proxy, openai or anthropic. \
                     A dialect slot without URL takes its public API (openai=,key_env=VAR) \
                     [env: BRAIN_EVAL_PROVIDERS_<NAME>_BASE_URL, _KEY_ENV]",
                ),
        )
    }

    fn augment_args_for_update(command: Command) -> Command {
        Self::augment_args(command)
    }
}

/// The flag of `setting`, or `None` when it has none. Every occurrence is
/// kept, so a repeated setting is refused naming it.
fn flag(setting: &'static Setting) -> Option<Arg> {
    let long = setting.cli()?;
    let value_name = setting
        .key()
        .rsplit('.')
        .next()
        .unwrap_or(long)
        .to_ascii_uppercase();
    let mut help = format!("{} [env: {}]", setting.help(), setting.env());
    if let Some(default) = setting.default() {
        help.push_str(&format!(" [default: {default}]"));
    }
    let arg = Arg::new(setting.key())
        .long(long)
        .value_name(value_name)
        .action(ArgAction::Append)
        .help_heading(heading(setting.key()))
        .help(help);
    Some(match setting.kind() {
        Kind::Bool => arg
            .num_args(0..=1)
            .require_equals(true)
            .default_missing_value("true"),
        Kind::Text | Kind::Integer | Kind::Float | Kind::List => arg,
    })
}

/// The help section a setting is listed under.
fn heading(key: &str) -> &'static str {
    let section = key.split('.').next().unwrap_or(key);
    match section {
        "brain" => "Connection",
        "target" => "Target",
        "ingest" => "Ingest",
        "select" => "Selection",
        "scoring" | "providers" => "Scoring",
        "read" | "repeat" | "run" | "scheduler" | "trace" => "Execution",
        _ => "Files",
    }
}

/// The settings one `--provider NAME=[URL][,key_env=VAR]` spec supplies.
fn provider_settings(spec: &str) -> Result<Vec<(&'static str, String)>, ConfigError> {
    let (name, rest) = spec
        .split_once('=')
        .ok_or_else(|| ConfigError::new("providers", "requires NAME=URL,key_env=VAR"))?;
    let provider: Provider = name
        .parse()
        .map_err(|_| ConfigError::new("providers", "requires proxy, openai or anthropic"))?;
    let (base, key) = match rest.rsplit_once(",key_env=") {
        Some((base, key)) => (base, Some(key)),
        None => match rest.strip_prefix("key_env=") {
            Some(key) => ("", Some(key)),
            None => (rest, None),
        },
    };
    let mut settings = Vec::with_capacity(2);
    if !base.is_empty() {
        settings.push((provider.base_setting(), base.to_owned()));
    }
    if let Some(key) = key {
        settings.push((provider.key_setting(), key.to_owned()));
    }
    if settings.is_empty() {
        return Err(ConfigError::new(
            provider.base_setting(),
            "requires a base URL or key_env",
        ));
    }
    Ok(settings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::Cli;
    use clap::{CommandFactory, Parser};

    #[test]
    fn every_setting_with_a_flag_reaches_the_command_line_layer() {
        let command = Cli::command();
        let run = command.find_subcommand("run").expect("run verb");
        for setting in SETTINGS.iter().filter(|setting| setting.cli().is_some()) {
            assert!(
                run.get_arguments().any(|arg| arg.get_id() == setting.key()),
                "{} has no flag",
                setting.key()
            );
        }
    }

    #[test]
    fn provider_specs_supply_base_and_key_settings() {
        assert_eq!(
            provider_settings("proxy=http://127.0.0.1:4000/v1,key_env=PROXY_KEY").unwrap(),
            vec![
                (
                    "providers.proxy.base_url",
                    "http://127.0.0.1:4000/v1".to_owned()
                ),
                ("providers.proxy.key_env", "PROXY_KEY".to_owned()),
            ]
        );
        assert_eq!(
            provider_settings("openai=,key_env=KEY").unwrap(),
            vec![("providers.openai.key_env", "KEY".to_owned())]
        );
        assert_eq!(
            provider_settings("anthropic=http://h/v1").unwrap(),
            vec![("providers.anthropic.base_url", "http://h/v1".to_owned())]
        );
        assert_eq!(
            provider_settings("gemini=http://h").unwrap_err().setting(),
            "providers"
        );
    }

    #[test]
    fn a_setting_given_twice_is_refused_naming_it() {
        let Cli { command } = Cli::try_parse_from([
            "brain-eval",
            "run",
            "--target",
            "fresh",
            "--target",
            "replay:a.json",
        ])
        .unwrap();
        let crate::cli::Command::Run(args) = command else {
            panic!("run verb")
        };
        assert_eq!(args.cli_layer().unwrap_err().setting(), "target");
    }
}
