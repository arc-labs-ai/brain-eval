//! The method-and-provenance section.

use std::io::{self, Write};

use super::markup::{field, field_with, optional, write_list};
use crate::report::format::format_judge_temperature;
use crate::report::run_report::RunReport;

pub fn write_methodology<W: Write>(report: &RunReport, out: &mut W) -> io::Result<()> {
    let run = &report.run;
    write!(
        out,
        "<section class=\"audit-section\" id=\"audit-run\"><h3>Method and provenance</h3>\
         <p>Run report schema version: {}</p><dl class=\"audit-fields\">",
        report.schema_version
    )?;
    field(
        out,
        "Benchmark",
        format_args!("{} ({})", run.benchmark_name, run.benchmark_id),
    )?;
    field(out, "Dataset source URL", &run.benchmark_url)?;
    field(out, "Instances selected", run.instance_count.to_string())?;
    field(
        out,
        "Full dataset instances",
        optional(run.full_instance_count),
    )?;
    field(out, "Run mode", format!("{:?}", run.mode))?;
    field(out, "Judge type", &run.judge_type)?;
    field(out, "Judge model", &run.judge_model)?;
    field(out, "Retrieval only", run.retrieval_only.to_string())?;
    field(out, "Judge prompt version", &run.judge_prompt_version)?;
    field(out, "Judge prompt SHA-256", &run.judge_prompt_sha256)?;
    field(
        out,
        "Judge temperature",
        format_judge_temperature(run.judge_temperature),
    )?;
    field(
        out,
        "Heuristic judge fallbacks",
        run.judge_heuristic_fallbacks.to_string(),
    )?;
    field(out, "Brain server version", &run.server_version)?;
    field(out, "brain-eval version", &run.brain_eval_version)?;
    field(out, "Build profile", &run.build_profile)?;
    field(out, "Concurrency", run.concurrency.to_string())?;
    field(
        out,
        "Top-k / max results",
        format!("{} / {}", run.top_k, run.max_results),
    )?;
    field(out, "Question cap", optional(run.max_questions))?;
    match &run.question_types {
        Some(values) => field_with(out, "Question types", |escaped| {
            write_list(escaped, values, "Empty recorded filter", |out, value| {
                out.write_all(value.as_bytes())
            })
        })?,
        None => field(out, "Question types", "All (no filter recorded)")?,
    }
    field(out, "Repetitions", run.repetitions.to_string())?;
    field(out, "Repeat scope", format!("{:?}", run.repeat_scope))?;
    field(out, "Ingest wait policy", format!("{:?}", run.ingest_wait))?;
    field(
        out,
        "Run started (Unix ns)",
        run.run_started_unix_nanos.to_string(),
    )?;
    field(
        out,
        "Run finished (Unix ns)",
        run.run_finished_unix_nanos.to_string(),
    )?;
    field(out, "Build commit", &run.pipeline_code.build_commit)?;
    field(
        out,
        "Dirty build",
        run.pipeline_code.dirty_build.to_string(),
    )?;
    field(
        out,
        "Input budget",
        format!("{} tokens", run.context_budget.input_tokens),
    )?;
    field(
        out,
        "Requests trimmed to budget",
        run.context_budget.requests_trimmed.to_string(),
    )?;
    field(
        out,
        "Candidates dropped to budget",
        run.context_budget.candidates_dropped.to_string(),
    )?;
    field(
        out,
        "Context trimming applied",
        run.context_budget.trimming_applied.to_string(),
    )?;
    for (label, counts) in [
        (
            "Question counts by type",
            &run.question_counts.by_question_type,
        ),
        (
            "Question counts by dataset category",
            &run.question_counts.by_dataset_category,
        ),
    ] {
        field_with(out, label, |escaped| {
            write_list(
                escaped,
                counts,
                "No counts recorded",
                |out, (key, count)| write!(out, "{key}: {count}"),
            )
        })?;
    }
    field(
        out,
        "Task failures / missing / duplicates",
        format!(
            "{} / {} / {}",
            run.task_completeness.failed,
            run.task_completeness.missing,
            run.task_completeness.duplicated
        ),
    )?;
    field(
        out,
        "Incomplete derivations",
        format!(
            "{} total · {} failed · {} timed out · {} unobserved",
            run.task_completeness.incomplete_derivation,
            run.task_completeness.incomplete_derivation_failed,
            run.task_completeness.incomplete_derivation_timed_out,
            run.task_completeness.incomplete_derivation_unobserved
        ),
    )?;
    field(
        out,
        "Meets publication bar",
        run.task_completeness.meets_publication_bar.to_string(),
    )?;
    field(
        out,
        "Top-k violations / contract errors",
        format!(
            "{} / {}",
            run.contract_errors.top_k_violations, run.contract_errors.total_errors
        ),
    )?;
    field(
        out,
        "Dataset bundles",
        run.dataset_bundles.len().to_string(),
    )?;
    for (index, bundle) in run.dataset_bundles.iter().enumerate() {
        field(
            out,
            &format!("Dataset bundle {}", index + 1),
            format_args!(
                "{} · {} bytes · SHA-256 {}",
                bundle.path, bundle.size_bytes, bundle.sha256
            ),
        )?;
    }
    out.write_all(b"</dl></section>")
}
