//! `brain-eval` — evaluate a Brain server against a benchmark.
//!
//! ```text
//! brain-eval plan run smoke --endpoint 127.0.0.1:9090 --namespace eval \
//!     --service-space <uuid> --data-token-env BRAIN_EVAL_DATA_TOKEN
//! brain-eval run locomo --profile round11 --target fresh:dashboard
//! brain-eval status
//! brain-eval diag probe smoke --self-boot
//! ```
//!
//! `brain-eval --help` lists every verb; each verb's `--help` lists its
//! flags, their `BRAIN_EVAL_*` variables and defaults, offline.

mod commands;
mod lanes;
mod meta_judge;

use std::process::ExitCode;

use brain_eval::app;
use brain_eval::cli::{self, Command, DiagCommand, SystemCommand};

use crate::commands::{
    acceptance_cmd, datasets_cmd, probe_cmd, reclaim_latency_cmd, report_cmd, soak_cmd,
};
use crate::meta_judge::meta_judge_cmd;

fn main() -> ExitCode {
    dispatch(cli::parse())
}

/// Run one verb. Usage and configuration errors exit 2, failed or
/// unresultable runs 1, an interrupted run 130.
fn dispatch(command: Command) -> ExitCode {
    match command {
        Command::Plan(plan) => app::plan(&plan),
        Command::Run(args) => match app::resolve(&args) {
            Ok(config) => {
                let working_dir = match std::env::current_dir() {
                    Ok(dir) => dir,
                    Err(error) => {
                        eprintln!("error: the working directory is unreadable: {error}");
                        return ExitCode::from(1);
                    }
                };
                app::init_tracing(config.redactor().clone());
                block_on(app::run(config, &working_dir))
            }
            Err(error) => {
                eprintln!("error: {error}");
                ExitCode::from(2)
            }
        },
        Command::Resume(args) => match app::resolve_resume(&args) {
            Ok((config, folder)) => {
                app::init_tracing(config.redactor().clone());
                block_on(app::resume(config, folder))
            }
            Err(error) => {
                eprintln!("error: {error}");
                ExitCode::from(2)
            }
        },
        Command::Cleanup(args) => match app::resolve_recorded_run(&args) {
            Ok((config, folder)) => {
                app::init_tracing(config.redactor().clone());
                block_on(app::cleanup(config, folder))
            }
            Err(error) => {
                eprintln!("error: {error}");
                ExitCode::from(2)
            }
        },
        Command::Runs(args) => inspected(app::inspect::runs(&args)),
        Command::Status(args) => inspected(app::inspect::status(&args)),
        Command::Watch(args) => inspected(app::inspect::watch(&args)),
        Command::Cancel(args) => inspected(app::inspect::cancel(&args)),
        Command::Compare(args) => inspected(app::inspect::compare(&args)),
        Command::Report(args) => report_cmd(&args),
        Command::Datasets(args) => datasets_cmd(&args),
        Command::Diag(diag) => {
            init_plain_tracing();
            match diag {
                DiagCommand::Probe(args) => block_on(probe_cmd(&args)),
                DiagCommand::Lanes(args) => block_on(lanes::lanes_cmd(&args)),
                DiagCommand::Judge(args) => block_on(meta_judge_cmd(&args)),
            }
        }
        Command::System(system) => {
            init_plain_tracing();
            match system {
                SystemCommand::Acceptance(args) => block_on(acceptance_cmd(&args)),
                SystemCommand::Soak(args) => block_on(soak_cmd(&args)),
                SystemCommand::ReclaimLatency(args) => block_on(reclaim_latency_cmd(&args)),
            }
        }
    }
}

/// Parse `args` (without the program name) and run the verb; for tests.
#[cfg(test)]
fn dispatch_args(args: &[&str]) -> ExitCode {
    use clap::Parser as _;

    let argv = std::iter::once("brain-eval").chain(args.iter().copied());
    match cli::Cli::try_parse_from(argv) {
        Ok(parsed) => dispatch(parsed.into_command()),
        Err(error) => {
            eprintln!("{error}");
            ExitCode::from(2)
        }
    }
}

fn inspected(result: std::io::Result<()>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::from(1)
        }
    }
}

/// Diagnostics and qualification verbs carry no run secrets; their
/// subscriber redacts nothing.
fn init_plain_tracing() {
    app::init_tracing(brain_eval::config::Redactor::default());
}

fn block_on(future: impl std::future::Future<Output = ExitCode>) -> ExitCode {
    match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime.block_on(future),
        Err(error) => {
            eprintln!("error: the async runtime failed to start: {error}");
            ExitCode::from(1)
        }
    }
}

/// Report a run that completed its control flow but cannot yield a benchmark
/// result, using the same non-zero exit path for every such precondition.
pub fn not_a_result_exit(message: &str) -> ExitCode {
    eprintln!("error: {message}");
    ExitCode::from(1)
}

#[cfg(test)]
mod tests {
    #[test]
    fn diagnostics_reject_invalid_models_before_work() {
        use std::process::{Command, ExitCode};

        const CASE: &str = "BRAIN_EVAL_CLI_POLICY_TEST_CASE";
        const TEST: &str = "tests::diagnostics_reject_invalid_models_before_work";
        const INVALID: &str = "gpt-5-private-model-marker";
        if let Ok(case) = std::env::var(CASE) {
            let args: &[&str] = match case.as_str() {
                "probe-self-boot" => &["diag", "probe", "smoke", "--self-boot"],
                "probe-endpoint" => &["diag", "probe", "smoke", "--endpoint", "127.0.0.1:0"],
                "judge" => &["diag", "judge", "missing-gold-for-policy-test.jsonl"],
                _ => panic!("unknown test case"),
            };
            assert_eq!(super::dispatch_args(args), ExitCode::from(1));
            return;
        }

        for (case, judge, synth) in [
            ("probe-self-boot", INVALID, "gpt-6.2-sol"),
            ("probe-endpoint", INVALID, "gpt-6.2-sol"),
            ("judge", INVALID, "gpt-6.2-sol"),
        ] {
            let output = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", TEST, "--nocapture"])
                .env_clear()
                .env(CASE, case)
                .env("BRAIN_EVAL_JUDGE_MODEL", judge)
                .env("BRAIN_EVAL_SYNTH_MODEL", synth)
                .env("PATH", "")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{case}"
            );
            assert!(
                stderr.contains("Eval requires a GPT-6 OpenAI model ID"),
                "{case}"
            );
            if case.starts_with("probe-") {
                assert!(
                    stderr.contains("error: probe judge configuration:"),
                    "{case}"
                );
            }
            assert!(
                !stderr.contains(INVALID) && !stdout.contains(INVALID),
                "{case}"
            );
        }
    }
}
