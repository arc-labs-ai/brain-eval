//! `datasets` and `report`: offline inspection of datasets and partial results.

use std::process::ExitCode;

use brain_eval::cli::{print_metrics, DatasetsArgs, ReportArgs};
use brain_eval::config::process_environment;

/// `brain-eval datasets` — inspect every dataset without a server or ingestion.
///
/// An `UNAVAILABLE` row names the path it looked at, so the resolved root is
/// printed above the table: a row is only evidence of a missing dataset once
/// the reader knows which directory was consulted.
pub fn datasets_cmd(args: &DatasetsArgs) -> ExitCode {
    let datasets_dir = match args.datasets_dir() {
        Some(dir) => dir.to_owned(),
        None => match brain_eval::engine::datasets_dir(&process_environment()) {
            Ok(resolved) => resolved.path().to_owned(),
            Err(error) => {
                eprintln!("error: dataset matrix failed: {error}");
                return ExitCode::from(1);
            }
        },
    };
    println!("datasets: {}", datasets_dir.display());
    match brain_eval::bench::datasets::matrix::inspect(&datasets_dir) {
        Ok(rows) => {
            print!("{}", brain_eval::bench::datasets::matrix::render(&rows));
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("error: dataset matrix failed: {error}");
            ExitCode::from(1)
        }
    }
}

/// `brain-eval report <partial.jsonl>` — recompute the full metrics
/// from a streamed per-question results file. The runner streams every
/// graded question to `<output_dir>/<id>-<ts>.partial.jsonl` as it goes,
/// so even an interrupted run leaves a complete record to summarize.
pub fn report_cmd(args: &ReportArgs) -> ExitCode {
    let path = args.partial().display();
    let text = match std::fs::read_to_string(args.partial()) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: cannot read {path}: {e}");
            return ExitCode::from(1);
        }
    };
    let mut results = Vec::new();
    let mut unparseable = 0usize;
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<brain_eval::bench::core::outcome::QuestionResult>(line) {
            Ok(r) => results.push(r),
            Err(_) => unparseable += 1,
        }
    }
    if results.is_empty() {
        eprintln!("error: no parseable question results in {path}");
        return ExitCode::from(1);
    }
    // `&[]` for the conversation-write records is CORRECT and must stay. A
    // `.partial.jsonl` carries per-question write counters that are amortised
    // copies of one conversation's writes — every question in a conversation
    // repeats the same totals — so summing them inflates the figure by the
    // question-per-conversation factor. That was a real bug: a 419-turn
    // conversation shared by 199 questions reported `total_attempted: 83381`.
    // There is no per-conversation record in this file to pass instead.
    let metrics = brain_eval::bench::score::metrics::compute_full_metrics(&results, &[]);
    println!("=== report :: {path} ===");
    println!(
        "parsed    : {} graded questions ({unparseable} unparseable lines skipped)",
        results.len()
    );
    print_metrics(&metrics);
    // With no records, `write_quality` is all zeros with a `None` store rate —
    // which a reader takes for a measured zero. Say it was not measured, in
    // the same `unavailable` terms the rest of the report uses for a figure
    // the inputs could not supply.
    println!(
        "write-q   : unavailable   (a partial-results file carries no per-conversation write \
         records, so attempted/stored/dedup and their rates are not measured here — not zero. \
         Read them from the run's own report.)"
    );
    ExitCode::SUCCESS
}
