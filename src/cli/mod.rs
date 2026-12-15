mod compare;
mod runs;
mod status;
mod watch;

use std::io::{self, IsTerminal as _};
use std::path::PathBuf;

use crate::config::inspection_root;
use crate::run::{RunFolder, RunId};

/// Run an inspection command using only local run artifacts.
/// Returns `None` for commands handled by the benchmark CLI.
pub fn inspect(command: &str, args: &[String]) -> Option<io::Result<()>> {
    let usage = match command {
        "status" => "status [RUN-ID]",
        "watch" => "watch [RUN-ID] [--json]",
        "runs" => "runs [--suite SUITE]",
        "compare" => "compare RUN-ID BASELINE [--allow-profile-drift]",
        "cancel" => "cancel RUN-ID",
        _ => return None,
    };
    let stdout = io::stdout();
    if matches!(args, [flag] if matches!(flag.as_str(), "-h" | "--help")) {
        println!("Usage: brain-eval {usage} [--runs-dir DIR]");
        return Some(Ok(()));
    }
    let tty = stdout.is_terminal();
    Some(execute(command, args, &mut stdout.lock(), tty))
}

fn execute(command: &str, args: &[String], out: &mut impl io::Write, tty: bool) -> io::Result<()> {
    let input = Options::parse(command, args)?;
    let root = inspection_root(input.root).map_err(io::Error::other)?;
    match command {
        "status" => status::show(&RunFolder::find(&root, input.ids.first().copied())?, out),
        "cancel" => {
            RunFolder::find(&root, input.ids.first().copied())?.request_cancel()?;
            writeln!(out, "Cancellation requested")
        }
        "watch" => watch::follow(
            &RunFolder::find(&root, input.ids.first().copied())?,
            out,
            input.json,
            tty,
        ),
        "runs" => runs::list(&root, input.suite.as_deref(), out),
        "compare" => compare::show(
            &RunFolder::find(&root, Some(input.ids[0]))?,
            &RunFolder::find(&root, Some(input.ids[1]))?,
            input.allow_drift,
            out,
        ),
        _ => unreachable!("inspection command is selected before dispatch"),
    }
}

/// Locate the required run ID for the resume command.
pub fn resume_folder(args: &[String]) -> io::Result<RunFolder> {
    let input = Options::parse("resume", args)?;
    let root = inspection_root(input.root).map_err(io::Error::other)?;
    RunFolder::find(&root, input.ids.first().copied())
}

#[derive(Default)]
struct Options {
    root: Option<PathBuf>,
    suite: Option<String>,
    json: bool,
    allow_drift: bool,
    ids: Vec<RunId>,
}

impl Options {
    fn parse(command: &str, args: &[String]) -> io::Result<Self> {
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid inspection options; use --help",
            )
        };
        let mut options = Self::default();
        let mut args = args.iter().map(String::as_str);
        while let Some(arg) = args.next() {
            match arg {
                "--runs-dir" if options.root.is_none() => {
                    options.root = Some(PathBuf::from(
                        args.next()
                            .filter(|value| !value.is_empty() && !value.starts_with("--"))
                            .ok_or_else(invalid)?,
                    ));
                }
                "--suite" if command == "runs" && options.suite.is_none() => {
                    options.suite = Some(args.next().ok_or_else(invalid)?.to_owned());
                }
                "--json" if command == "watch" && !options.json => options.json = true,
                "--allow-profile-drift" if command == "compare" && !options.allow_drift => {
                    options.allow_drift = true
                }
                _ if !arg.starts_with('-') && command != "runs" && options.ids.len() < 2 => {
                    options.ids.push(arg.parse()?);
                }
                _ => return Err(invalid()),
            }
        }
        let max_ids = if command == "compare" { 2 } else { 1 };
        if options.ids.len() > max_ids
            || (command == "compare" && options.ids.len() != 2)
            || (matches!(command, "cancel" | "resume") && options.ids.len() != 1)
        {
            return Err(invalid());
        }
        Ok(options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Redactor;
    use crate::run::{
        test_fixture::{spec, Scratch},
        Event, Failure, Phase, RunWriter,
    };

    async fn start(scratch: &Scratch, profile: char) -> RunWriter {
        RunWriter::start(
            scratch.path().to_owned(),
            spec(profile),
            "top_k = 10\n".into(),
            Redactor::default(),
        )
        .await
        .unwrap()
    }

    fn args(scratch: &Scratch, rest: &[&str]) -> Vec<String> {
        ["--runs-dir".into(), scratch.path().display().to_string()]
            .into_iter()
            .chain(rest.iter().map(|arg| (*arg).to_owned()))
            .collect()
    }

    #[tokio::test]
    async fn status_reads_a_dead_runs_snapshot_and_runs_filters_by_suite() {
        let scratch = Scratch::new();
        let writer = start(&scratch, 'a').await;
        writer
            .finish(Event::RunFailed {
                unit: None,
                cause: Failure::Run,
            })
            .await
            .unwrap();
        let folder = RunFolder::find(scratch.path(), None).unwrap();
        // The offline command needs only the snapshot and identity.
        std::fs::remove_file(folder.journal_path()).unwrap();
        let mut text = Vec::new();
        execute("status", &args(&scratch, &[]), &mut text, false).unwrap();
        let output = String::from_utf8(text).unwrap();
        assert!(output.contains(&folder.identity().id().to_string()));
        assert!(output.contains("failed") && output.contains("run=1"));

        let mut text = Vec::new();
        execute(
            "runs",
            &args(&scratch, &["--suite", "longmemeval-s"]),
            &mut text,
            false,
        )
        .unwrap();
        assert_eq!(String::from_utf8(text).unwrap().lines().count(), 1);
    }

    #[tokio::test]
    async fn watch_json_delivers_one_typed_event_per_line_through_completion() {
        let scratch = Scratch::new();
        let writer = start(&scratch, 'a').await;
        writer
            .finish(Event::PhaseChanged {
                phase: Phase::Completed,
            })
            .await
            .unwrap();
        let mut output = Vec::new();
        execute("watch", &args(&scratch, &["--json"]), &mut output, false).unwrap();
        assert_eq!(output.last(), Some(&b'\n'));
        let records: Vec<serde_json::Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0]["seq"], 1);
        assert_eq!(records[0]["event"], "phase_changed");
        assert_eq!(records[0]["phase"], "preparing");
        assert!(records[0]["at_unix_ms"].as_u64().is_some());
        assert_eq!(records[1]["phase"], "completed");
    }

    #[tokio::test]
    async fn compare_refuses_profile_drift_without_explicit_override() {
        let scratch = Scratch::new();
        let first = start(&scratch, 'a').await;
        let first_id = first
            .path()
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        first
            .finish(Event::PhaseChanged {
                phase: Phase::Completed,
            })
            .await
            .unwrap();
        let second = start(&scratch, 'b').await;
        let second_id = second
            .path()
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        second
            .finish(Event::PhaseChanged {
                phase: Phase::Completed,
            })
            .await
            .unwrap();

        let error = execute(
            "compare",
            &args(&scratch, &[&second_id, &first_id]),
            &mut Vec::new(),
            false,
        )
        .unwrap_err();
        assert!(error.to_string().contains("profile SHA-256 differs"));
        let mut output = Vec::new();
        execute(
            "compare",
            &args(&scratch, &[&second_id, &first_id, "--allow-profile-drift"]),
            &mut output,
            false,
        )
        .unwrap();
        assert!(String::from_utf8(output)
            .unwrap()
            .contains("Profile drift explicitly allowed"));
    }
}
