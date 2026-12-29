use std::io::{self, Write};
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

use crate::run::{now_ms, JournalReader, RunFolder, RunState};

pub fn follow(folder: &RunFolder, out: &mut impl Write, json: bool, tty: bool) -> io::Result<()> {
    tail(&folder.journal_path(), out, json, tty, |offset| {
        eprintln!("warning: incomplete journal line at byte {offset}; awaiting its newline");
    })
}

fn tail(
    path: &Path,
    out: &mut impl Write,
    json: bool,
    tty: bool,
    mut report_torn: impl FnMut(u64),
) -> io::Result<()> {
    let mut reader = JournalReader::open(path)?;
    let mut state = RunState::default();
    let mut last_render = None;
    let mut reported_tail = None;
    loop {
        while let Some(record) = reader.read_next()? {
            state.apply(&record)?;
            if json {
                serde_json::to_writer(&mut *out, &record)?;
                out.write_all(b"\n")?;
                out.flush()?;
            }
        }
        let was_reported = reported_tail;
        reported_tail = reader.torn_tail();
        if let Some(offset) = reported_tail.filter(|offset| Some(*offset) != was_reported) {
            report_torn(offset);
        }
        let terminal = state.phase().is_terminal();
        if !json
            && (terminal
                || last_render.is_none_or(|at: Instant| at.elapsed() >= Duration::from_secs(2)))
        {
            if tty {
                out.write_all(b"\x1b[H\x1b[J")?;
            }
            writeln!(out, "{}", state.snapshot(now_ms()).render())?;
            out.flush()?;
            last_render = Some(Instant::now());
        }
        if terminal {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(250));
    }
}
