//! The command line: `brain-eval <verb> [BENCH] [flags]`. Every verb answers
//! `-h`/`--help` before anything connects, and run-family flags come from
//! the settings table, so their names, help and environment variables have
//! one source.

mod console;
mod diag_args;
mod inspect_args;
mod run_args;
mod system_args;

use clap::{Parser, Subcommand};

pub use console::{print_metrics, print_summary};
pub use diag_args::{DiagCommand, JudgeArgs, JudgeGate, JudgeTarget, LanesArgs, ProbeArgs};
pub use inspect_args::{
    CompareArgs, DatasetsArgs, ReportArgs, RunIdArgs, RunRefArgs, RunsArgs, RunsDirArgs, WatchArgs,
};
pub use run_args::{PlanCommand, PlanRunArgs, RunArgs, RunFlags};
pub use system_args::{
    AcceptanceArgs, ReclaimLatencyArgs, ReclaimMode, SoakArgs, SystemCommand, DEFAULT_ENDPOINT,
};

/// The benchmarks `run` and `plan run` accept as BENCH.
pub const BENCHMARKS: &[(&str, &str)] = &[
    (
        "smoke",
        "compiled-in Aurora corpus (zero config; Recall@1 canary)",
    ),
    (
        "lexical-stress",
        "compiled-in no-overlap set (semantic, not substring, retrieval)",
    ),
    (
        "paraphrase-stress",
        "compiled-in generated no-overlap triples and distractors",
    ),
    (
        "supersession-stress",
        "compiled-in generated OLD->NEW updates",
    ),
    (
        "rule-execution",
        "compiled-in seeded rules and distractors (context execution)",
    ),
    ("dmr", "DMR / MemGPT (file-backed)"),
    ("longmemeval-s", "LongMemEval-S (file-backed)"),
    ("locomo", "LoCoMo (file-backed)"),
    ("beam", "BEAM-100K (file-backed)"),
];

const AFTER_HELP: &str = "\
Benchmarks: smoke, lexical-stress, paraphrase-stress, supersession-stress, rule-execution
(compiled in); dmr, longmemeval-s, locomo, beam (read from data.dir, default
$HOME/brain-eval-datasets).

Run settings resolve command line > BRAIN_EVAL_<KEY> > --config TOML > --profile > default;
`brain-eval plan run ...` prints every value with its source. Secrets are named by
variable (--data-token-env, --provider NAME=URL,key_env=VAR) and never printed.";

/// `brain-eval`: evaluate a Brain server against a benchmark.
#[derive(Debug, Parser)]
#[command(name = "brain-eval", version, propagate_version = true, after_help = AFTER_HELP)]
pub struct Cli {
    #[command(subcommand)]
    command: Command,
}

impl Cli {
    /// The verb invoked.
    #[must_use]
    pub fn into_command(self) -> Command {
        self.command
    }
}

/// One verb.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Ingest into the target, settle, score and report one benchmark.
    Run(RunArgs),
    /// Print a verb's resolved plan offline: each setting, its source and the profile hash.
    #[command(subcommand)]
    Plan(PlanCommand),
    /// Continue an interrupted run from its recorded settings.
    Resume(RunIdArgs),
    /// Delete the spaces an ended run created and could not delete.
    Cleanup(RunIdArgs),
    /// List the recorded runs.
    Runs(RunsArgs),
    /// Show one run's state (the latest run by default).
    Status(RunRefArgs),
    /// Follow one run's journal until it ends.
    Watch(WatchArgs),
    /// Ask a running run to stop.
    Cancel(RunIdArgs),
    /// Compare a run with a baseline of the same suite and dataset.
    Compare(CompareArgs),
    /// Recompute a report from a streamed partial-results file.
    Report(ReportArgs),
    /// Inspect every dataset offline.
    Datasets(DatasetsArgs),
    /// Diagnostics: the staged probe, per-lane retrieval and the judge itself.
    #[command(subcommand)]
    Diag(DiagCommand),
    /// Server qualification: acceptance, soak and reclaim latency.
    #[command(subcommand)]
    System(SystemCommand),
}

/// Parse the process arguments; help, version and usage errors print and
/// exit here (usage errors with status 2).
#[must_use]
pub fn parse() -> Command {
    Cli::parse().into_command()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::resolve_benchmark;
    use clap::CommandFactory;

    #[test]
    fn the_command_tree_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn every_listed_benchmark_resolves_and_the_help_names_it() {
        for (name, _) in BENCHMARKS {
            assert!(resolve_benchmark(name).is_some(), "{name} does not resolve");
            assert!(AFTER_HELP.contains(name), "help omits {name}");
        }
    }
}
