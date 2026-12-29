//! The verbs that read recorded runs without connecting anywhere: `runs`,
//! `status`, `watch`, `cancel` and `compare`.

mod compare;
mod runs;
mod status;
mod watch;

use std::io::{self, IsTerminal as _};
use std::path::{Path, PathBuf};

use crate::cli::{CompareArgs, RunIdArgs, RunRefArgs, RunsArgs, RunsDirArgs, WatchArgs};
use crate::config::{runs_dir, EnvLayer, PROJECT_FILE};
use crate::run::{RunFolder, RunId};

/// `runs`: one line per recorded run, optionally of one suite.
///
/// # Errors
/// Refuses an unreadable runs directory or settings file.
pub fn runs(args: &RunsArgs) -> io::Result<()> {
    runs::list(&root(args.root())?, args.suite(), &mut io::stdout().lock())
}

/// `status`: the latest snapshot of one run.
///
/// # Errors
/// Refuses a run that cannot be found or read.
pub fn status(args: &RunRefArgs) -> io::Result<()> {
    status::show(&folder(args.root(), args.id())?, &mut io::stdout().lock())
}

/// `watch`: follow one run's journal until it ends.
///
/// # Errors
/// Refuses a run that cannot be found or read.
pub fn watch(args: &WatchArgs) -> io::Result<()> {
    let stdout = io::stdout();
    let tty = stdout.is_terminal();
    let run = args.run();
    watch::follow(
        &folder(run.root(), run.id())?,
        &mut stdout.lock(),
        args.json(),
        tty,
    )
}

/// `cancel`: ask one run to stop at its next checkpoint.
///
/// # Errors
/// Refuses a run that cannot be found or written.
pub fn cancel(args: &RunIdArgs) -> io::Result<()> {
    folder(args.root(), Some(args.id()))?.request_cancel()?;
    println!("Cancellation requested");
    Ok(())
}

/// `compare`: a candidate against a baseline of the same suite and dataset.
///
/// # Errors
/// Refuses runs of another suite or dataset, and a profile difference
/// unless it is allowed.
pub fn compare(args: &CompareArgs) -> io::Result<()> {
    let root = root(args.root())?;
    let (candidate, baseline) = args.runs();
    compare::show(
        &RunFolder::find(&root, Some(candidate))?,
        &RunFolder::find(&root, Some(baseline))?,
        args.allow_profile_drift(),
        &mut io::stdout().lock(),
    )
}

/// The recorded run `id`, or the latest one, under the runs directory.
///
/// # Errors
/// Refuses an unreadable runs directory or a run that cannot be found.
pub fn folder(root_args: &RunsDirArgs, id: Option<RunId>) -> io::Result<RunFolder> {
    RunFolder::find(&root(root_args)?, id)
}

fn root(args: &RunsDirArgs) -> io::Result<PathBuf> {
    let cli = args.cli_layer().map_err(io::Error::other)?;
    let env = EnvLayer::process().map_err(io::Error::other)?;
    runs_dir(&cli, &env, Some(Path::new(PROJECT_FILE))).map_err(io::Error::other)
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
        status::show(&RunFolder::find(scratch.path(), None).unwrap(), &mut text).unwrap();
        let output = String::from_utf8(text).unwrap();
        assert!(output.contains(&folder.identity().id().to_string()));
        assert!(output.contains("failed") && output.contains("run=1"));

        let mut text = Vec::new();
        runs::list(scratch.path(), Some("longmemeval-s"), &mut text).unwrap();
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
        let folder = RunFolder::find(scratch.path(), None).unwrap();
        watch::follow(&folder, &mut output, true, false).unwrap();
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

        let find = |id: &str| RunFolder::find(scratch.path(), Some(id.parse().unwrap())).unwrap();
        let error =
            compare::show(&find(&second_id), &find(&first_id), false, &mut Vec::new()).unwrap_err();
        assert!(error.to_string().contains("profile SHA-256 differs"));
        let mut output = Vec::new();
        compare::show(&find(&second_id), &find(&first_id), true, &mut output).unwrap();
        assert!(String::from_utf8(output)
            .unwrap()
            .contains("Profile drift explicitly allowed"));
    }
}
