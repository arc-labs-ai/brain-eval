//! `brain-eval diag lanes` — retrieval-only per-lane measurement over an
//! already-ingested space.

use std::process::ExitCode;

use brain_db_sdk::wire::types::WireUuid;
use brain_eval::bench::lanes::{
    run_lanes, LanesConfig, LanesReport, MetricSpread, QuestionObservation, ScoredList,
};
use brain_eval::cli::LanesArgs;

/// Run the lanes measurement `args` describe.
pub async fn lanes_cmd(args: &LanesArgs) -> ExitCode {
    let environment = brain_eval::config::process_environment();
    let dataset = match args.dataset() {
        Some(path) => path.to_owned(),
        None => match brain_eval::config::datasets_dir(&environment) {
            Ok(directory) => directory.path().join("locomo/locomo10.json"),
            Err(error) => return fail(&error.to_string(), 1),
        },
    };
    let output_dir = args.out().to_owned();
    let config = LanesConfig {
        endpoint: args.endpoint(),
        namespace: args.namespace().to_owned(),
        space_id: WireUuid::from(args.space().into_bytes()),
        dataset,
        top_k: args.top_k(),
        repetitions: args.repeat(),
        question_time: args.question_time(),
        max_questions: args.max_questions(),
        label: args.label().to_owned(),
    };
    let (report, observations) = match run_lanes(&config, &environment).await {
        Ok(result) => result,
        Err(error) => return fail(&error, 1),
    };
    if let Err(error) = std::fs::create_dir_all(&output_dir) {
        return fail(
            &format!(
                "could not create output directory `{}`: {error}",
                output_dir.display()
            ),
            1,
        );
    }
    let tag = match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(duration) => duration.as_nanos(),
        Err(error) => return fail(&format!("could not create run tag: {error}"), 1),
    };
    let json_path = output_dir.join(format!("lanes-{}-{tag}.json", report.label));
    let jsonl_path = output_dir.join(format!("lanes-{}-{tag}.jsonl", report.label));
    if let Err(error) = write_outputs(&json_path, &jsonl_path, &report, &observations) {
        return fail(&error, 1);
    }
    print_report(&report, &json_path, &jsonl_path);
    ExitCode::SUCCESS
}

fn fail(message: &str, code: u8) -> ExitCode {
    eprintln!("error: {message}");
    ExitCode::from(code)
}
fn write_outputs(
    json_path: &std::path::Path,
    jsonl_path: &std::path::Path,
    report: &LanesReport,
    observations: &[QuestionObservation],
) -> Result<(), String> {
    let json = std::fs::File::create(json_path)
        .map_err(|error| format!("could not create `{}`: {error}", json_path.display()))?;
    serde_json::to_writer_pretty(json, report)
        .map_err(|error| format!("could not write `{}`: {error}", json_path.display()))?;
    let mut jsonl = std::io::BufWriter::new(
        std::fs::File::create(jsonl_path)
            .map_err(|error| format!("could not create `{}`: {error}", jsonl_path.display()))?,
    );
    use std::io::Write;
    for observation in observations {
        serde_json::to_writer(&mut jsonl, observation)
            .map_err(|error| format!("could not write `{}`: {error}", jsonl_path.display()))?;
        writeln!(jsonl)
            .map_err(|error| format!("could not write `{}`: {error}", jsonl_path.display()))?;
    }
    Ok(())
}

fn print_report(report: &LanesReport, json_path: &std::path::Path, jsonl_path: &std::path::Path) {
    println!("conversation: {}", report.conversation_id);
    println!("label: {}", report.label);
    println!(
        "labelled: {}/{} turns, {}/{} scoreable questions, {} unresolved refs, {} unmatched turns",
        report.turns_matched_to_memories,
        report.turns_in_conversation,
        report.questions_scoreable,
        report.questions_total,
        report.unresolved_evidence_refs,
        report.unmatched_evidence_turns
    );
    println!(
        "list              recall@1       recall@5       recall@10      mrr@{}",
        report.top_k
    );
    for list in ScoredList::ALL {
        let row = report.noise_floor.get(list.id());
        println!(
            "{:<17} {}  {}  {}  {}",
            list.id(),
            display_metric(row, "recall_at_1"),
            display_metric(row, "recall_at_5"),
            display_metric(row, "recall_at_10"),
            display_metric(row, "mrr")
        );
    }
    println!("gold_in_some_lane: {:.4}", report.gold_in_some_lane);
    for (step, count) in &report.gold_dropped_by {
        if *count > 0 {
            println!("gold_dropped_by {step}: {count}");
        }
    }
    println!("report: {}", json_path.display());
    println!("observations: {}", jsonl_path.display());
}

fn display_metric(
    metrics: Option<&std::collections::BTreeMap<String, MetricSpread>>,
    name: &str,
) -> String {
    metrics.and_then(|map| map.get(name)).map_or_else(
        || "n/a".to_owned(),
        |metric| format!("{:.4} ({:.4})", metric.mean, metric.spread),
    )
}
