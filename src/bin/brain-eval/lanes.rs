//! `brain-eval lanes` — retrieval-only per-lane measurement over an
//! already-ingested space.

use std::path::PathBuf;
use std::process::ExitCode;

use brain_db_sdk::wire::types::WireUuid;
use brain_eval::bench::lanes::{
    run_lanes, LanesConfig, LanesReport, MetricSpread, QuestionObservation, ScoredList,
};

/// Run the lanes measurement from the trailing command-line args.
pub(crate) async fn lanes_cmd(rest: &[String], endpoint: std::net::SocketAddr) -> ExitCode {
    let space = match value_flag(rest, "--space") {
        Ok(Some(value)) => match uuid::Uuid::parse_str(&value) {
            Ok(uuid) => WireUuid::from(*uuid.as_bytes()),
            Err(error) => return fail(&format!("invalid --space `{value}`: {error}"), 2),
        },
        Ok(None) => return fail("missing required flag --space", 2),
        Err(error) => return fail(&error, 2),
    };
    let namespace = match value_flag(rest, "--namespace") {
        Ok(Some(value)) => value,
        Ok(None) => std::env::var("BRAIN_EVAL_NAMESPACE").unwrap_or_else(|_| "eval".to_owned()),
        Err(error) => return fail(&error, 2),
    };
    let dataset = match value_flag(rest, "--dataset") {
        Ok(Some(value)) => PathBuf::from(value),
        Ok(None) => match brain_eval::bench::datasets_dir() {
            Ok(directory) => directory.path().join("locomo/locomo10.json"),
            Err(error) => return fail(&error.to_string(), 1),
        },
        Err(error) => return fail(&error, 2),
    };
    let top_k = match parsed_value(rest, "--top-k", 10_u32) {
        Ok(value) => value,
        Err(error) => return fail(&error, 2),
    };
    let repetitions = match parsed_value(rest, "--repeat", 3_usize) {
        Ok(0) => return fail("--repeat must be greater than zero", 2),
        Ok(value) => value,
        Err(error) => return fail(&error, 2),
    };
    let max_questions = match optional_value::<usize>(rest, "--max-questions") {
        Ok(value) => value,
        Err(error) => return fail(&error, 2),
    };
    let label = match value_flag(rest, "--label") {
        Ok(Some(value)) => value,
        Ok(None) => "unlabelled".to_owned(),
        Err(error) => return fail(&error, 2),
    };
    let output_dir = match value_flag(rest, "--out") {
        Ok(Some(value)) => PathBuf::from(value),
        Ok(None) => std::env::var("BRAIN_EVAL_OUTPUT_DIR")
            .map_or_else(|_| PathBuf::from("."), PathBuf::from),
        Err(error) => return fail(&error, 2),
    };
    // The dispatch has already resolved `--endpoint`, `BRAIN_EVAL_ENDPOINT`
    // and the default into `endpoint`.
    let config = LanesConfig {
        endpoint,
        namespace,
        space_id: space,
        dataset,
        top_k,
        repetitions,
        max_questions,
        label,
    };
    let (report, observations) = match run_lanes(&config).await {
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
fn value_flag(rest: &[String], flag: &str) -> Result<Option<String>, String> {
    let prefix = format!("{flag}=");
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if let Some(value) = arg.strip_prefix(&prefix) {
            return Ok(Some(value.to_owned()));
        } else if arg == flag {
            return iter
                .next()
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
                .map(Some);
        }
    }
    Ok(None)
}
fn optional_value<T: std::str::FromStr>(rest: &[String], flag: &str) -> Result<Option<T>, String>
where
    T::Err: std::fmt::Display,
{
    value_flag(rest, flag)?.map_or(Ok(None), |value| {
        value
            .parse()
            .map(Some)
            .map_err(|error| format!("invalid {flag} `{value}`: {error}"))
    })
}
fn parsed_value<T: std::str::FromStr>(rest: &[String], flag: &str, default: T) -> Result<T, String>
where
    T::Err: std::fmt::Display,
{
    Ok(optional_value(rest, flag)?.unwrap_or(default))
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
        "list       recall@1       recall@5       recall@10      mrr@{}",
        report.top_k
    );
    for list in ScoredList::ALL {
        let row = report.noise_floor.get(list.id());
        println!(
            "{:<10} {}  {}  {}  {}",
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
