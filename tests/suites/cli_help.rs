//! Every verb and subverb answers `-h` offline: exit 0, help on stdout,
//! nothing on stderr, with an empty environment and before anything
//! connects or reads a dataset. The help text is pinned in
//! `tests/fixtures/cli/help.txt`; after an intended change, rerun with
//! `BRAIN_EVAL_BLESS_HELP=1` to rewrite it and review the diff.

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use brain_eval::cli::Cli;
use clap::CommandFactory;

/// Longest a help request may take; help never waits on a network.
const HELP_DEADLINE: Duration = Duration::from_secs(10);

/// Every command path, the root first, then each verb before its subverbs.
fn command_paths(command: &clap::Command, prefix: &[String], paths: &mut Vec<Vec<String>>) {
    paths.push(prefix.to_vec());
    for sub in command.get_subcommands() {
        if sub.get_name() == "help" {
            continue;
        }
        let mut path = prefix.to_vec();
        path.push(sub.get_name().to_owned());
        command_paths(sub, &path, paths);
    }
}

/// The help request as typed.
fn shown(path: &[String]) -> String {
    std::iter::once("brain-eval")
        .chain(path.iter().map(String::as_str))
        .chain(["-h"])
        .collect::<Vec<_>>()
        .join(" ")
}

fn help(path: &[String]) -> String {
    let started = Instant::now();
    let output = Command::new(env!("CARGO_BIN_EXE_brain-eval"))
        .args(path)
        .arg("-h")
        .env_clear()
        .stdin(Stdio::null())
        .output()
        .expect("run brain-eval");
    let shown = shown(path);
    assert!(
        started.elapsed() < HELP_DEADLINE,
        "{shown} took {:?}",
        started.elapsed()
    );
    assert_eq!(
        output.status.code(),
        Some(0),
        "{shown}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "{shown} wrote to stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 help");
    let usage = if path.is_empty() {
        "Usage: brain-eval ".to_owned()
    } else {
        format!("Usage: brain-eval {} ", path.join(" "))
    };
    assert!(
        stdout.contains(&usage),
        "{shown} lacks `{usage}`:\n{stdout}"
    );
    stdout
}

#[test]
fn every_verb_answers_help_offline_as_pinned() {
    let mut paths = Vec::new();
    command_paths(&Cli::command(), &[], &mut paths);
    for verb in [
        "run", "plan", "resume", "report", "datasets", "diag", "system",
    ] {
        assert!(
            paths
                .iter()
                .any(|path| path.first().map(String::as_str) == Some(verb)),
            "the command tree has no {verb} verb"
        );
    }

    let mut snapshot = String::new();
    for path in &paths {
        let text = help(path);
        snapshot.push_str(&format!("==== {}\n", shown(path)));
        snapshot.push_str(&text);
    }

    let pinned = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cli/help.txt");
    if std::env::var_os("BRAIN_EVAL_BLESS_HELP").is_some() {
        fs::write(&pinned, &snapshot).expect("write help snapshot");
        return;
    }
    let expected = fs::read_to_string(&pinned).expect("read help snapshot");
    if snapshot != expected {
        let first = snapshot
            .lines()
            .zip(expected.lines())
            .position(|(got, want)| got != want)
            .unwrap_or_else(|| snapshot.lines().count().min(expected.lines().count()));
        panic!(
            "help differs from tests/fixtures/cli/help.txt at line {}:\n  got:  {:?}\n  want: {:?}\n\
             rerun with BRAIN_EVAL_BLESS_HELP=1 after an intended change",
            first + 1,
            snapshot.lines().nth(first),
            expected.lines().nth(first),
        );
    }
}
