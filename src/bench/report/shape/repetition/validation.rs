//! Declared-identity validation and the measured signal of one run.

use std::iter::once;

use crate::bench::config::RepeatScope;
use crate::bench::score::metrics::SignalMetric;

use super::super::BenchmarkMeta;
#[cfg(test)]
use super::super::BenchmarkReport;
use super::{PopulationEvidence, RepeatedReportError, RunObservation};

pub fn measured_signal(report: RunObservation<'_>) -> Option<f64> {
    match report.meta.signal_metric {
        SignalMetric::ContextRecall => report
            .metrics
            .context_recall
            .as_ref()
            .filter(|m| m.n_judged > 0)
            .map(|m| m.supported_rate),
        SignalMetric::SubstringRecall => report
            .metrics
            .retrieval
            .as_ref()
            .filter(|m| m.query_count > 0)
            .map(|m| m.recall_at_1),
        SignalMetric::NdcgAt5 => report
            .metrics
            .retrieval
            .as_ref()
            .filter(|m| m.ndcg_at_5_count > 0)
            .and_then(|m| m.ndcg_at_5),
    }
}

/// Validate declared identity, excluding per-run execution observations.
pub fn validate_observations<'a>(
    first: RunObservation<'a>,
    rest: impl Iterator<Item = RunObservation<'a>> + Clone,
    tolerance: f64,
    scope: RepeatScope,
) -> Result<(), RepeatedReportError> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(RepeatedReportError::InvalidTolerance);
    }
    let runs = once(first).chain(rest);
    let known_server = runs
        .clone()
        .find_map(|report| report.meta.observed_server_version());
    let selected_population = runs.clone().find_map(|report| {
        report
            .meta
            .task_completeness
            .selected_question_population_id(report.meta.instance_count)
    });
    for (index, report) in runs.enumerate() {
        if report.flags.already_repeated {
            return Err(RepeatedReportError::AlreadyRepeated {
                run_index: index + 1,
            });
        }
        if let (Some(reference), Some(observed)) =
            (known_server, report.meta.observed_server_version())
        {
            if reference != observed {
                return Err(RepeatedReportError::IncompatibleRun {
                    run_index: index + 1,
                    field: "build provenance",
                });
            }
        }
        if let Some(selected) = report
            .meta
            .task_completeness
            .selected_question_population_id(report.meta.instance_count)
        {
            if selected_population.is_some_and(|reference| selected != reference) {
                return Err(RepeatedReportError::IncompatibleRun {
                    run_index: index + 1,
                    field: "selected question population",
                });
            }
            if matches!(
                report.flags.population,
                PopulationEvidence::CompleteMismatch
            ) {
                return Err(RepeatedReportError::IncompatibleRun {
                    run_index: index + 1,
                    field: "actual question population",
                });
            }
        }
        if report.flags.headline_arm != first.flags.headline_arm {
            return Err(RepeatedReportError::IncompatibleRun {
                run_index: index + 1,
                field: "headline arm",
            });
        }
        let mismatch = if report.meta.repeat_scope != scope {
            Some("repeat scope")
        } else {
            identity_mismatch(first.meta, report.meta)
        };
        if let Some(field) = mismatch {
            return Err(RepeatedReportError::IncompatibleRun {
                run_index: index + 1,
                field,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
pub fn validate(
    first: &BenchmarkReport,
    rest: &[BenchmarkReport],
    tolerance: f64,
    scope: RepeatScope,
) -> Result<(), RepeatedReportError> {
    validate_observations(
        RunObservation::from_report(first),
        rest.iter().map(RunObservation::from_report),
        tolerance,
        scope,
    )
}

fn identity_mismatch(a: &BenchmarkMeta, b: &BenchmarkMeta) -> Option<&'static str> {
    if a.benchmark_id != b.benchmark_id || a.signal_metric != b.signal_metric {
        return Some("benchmark/signal identity");
    }
    if a.instance_count != b.instance_count
        || a.full_instance_count != b.full_instance_count
        || a.question_counts.total_instances != b.question_counts.total_instances
        || a.question_counts.by_question_type != b.question_counts.by_question_type
        || a.question_counts.by_dataset_category != b.question_counts.by_dataset_category
    {
        return Some("declared question composition");
    }
    fn bundles(meta: &BenchmarkMeta) -> Vec<(&str, u64, &str)> {
        let mut values: Vec<_> = meta
            .dataset_bundles
            .iter()
            .map(|v| (v.path.as_str(), v.size_bytes, v.sha256.as_str()))
            .collect();
        values.sort_unstable();
        values
    }
    if bundles(a) != bundles(b) {
        return Some("corpus provenance");
    }
    if a.judge_type != b.judge_type
        || a.judge_model != b.judge_model
        || a.judge_prompt_version != b.judge_prompt_version
        || a.judge_prompt_sha256 != b.judge_prompt_sha256
        || a.judge_temperature != b.judge_temperature
        || a.retrieval_only != b.retrieval_only
    {
        return Some("judge protocol");
    }
    if a.build_profile != b.build_profile
        || a.brain_eval_version != b.brain_eval_version
        || a.pipeline_code.git_commit != b.pipeline_code.git_commit
        || a.pipeline_code.dirty != b.pipeline_code.dirty
    {
        return Some("build provenance");
    }
    if a.ingest_wait != b.ingest_wait
        || a.top_k != b.top_k
        || a.concurrency != b.concurrency
        || a.max_questions != b.max_questions
        || a.repeat_scope != b.repeat_scope
        || a.context_budget.input_tokens != b.context_budget.input_tokens
        || a.context_budget.trimming_applied != b.context_budget.trimming_applied
    {
        return Some("execution protocol");
    }
    None
}
