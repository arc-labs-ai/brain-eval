//! Plain-text reporter — ASCII summary for terminal viewing.

use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use super::Reporter;
use crate::bench::capability::Capability;
use crate::bench::report::shape::BenchmarkReport;
use crate::bench::report::stability::stability_scope_note;
use crate::bench::score::metrics::DimensionMetrics;

/// Fixed-width ASCII summary.
pub struct TextReporter;

impl Reporter for TextReporter {
    fn write(&self, report: &BenchmarkReport, path: &Path) -> std::io::Result<()> {
        let mut f = File::create(path)?;
        writeln!(f, "Brain eval report")?;
        writeln!(f, "=================")?;
        writeln!(f)?;
        writeln!(
            f,
            "benchmark   : {} ({})",
            report.meta.benchmark_name, report.meta.benchmark_id
        )?;
        writeln!(f, "url         : {}", report.meta.benchmark_url)?;
        writeln!(f, "judge       : {}", report.meta.judge_type)?;
        if report.meta.judge_heuristic_fallbacks > 0 {
            writeln!(
                f,
                "  WARNING   : {} question(s) fell back to the HEURISTIC judge \
                 (failed/unparseable LLM call) — accuracy is NOT fully LLM-judged",
                report.meta.judge_heuristic_fallbacks,
            )?;
        }
        writeln!(
            f,
            "judge prompt: {} (sha256 {}, temp {})",
            report.meta.judge_prompt_version,
            &report.meta.judge_prompt_sha256[..report.meta.judge_prompt_sha256.len().min(12)],
            report.meta.judge_temperature,
        )?;
        writeln!(f, "instances   : {}", report.meta.instance_count)?;
        writeln!(f, "server      : {}", report.meta.server_version)?;
        writeln!(f, "brain-eval   : {}", report.meta.brain_eval_version)?;
        // Latency below was measured under this much concurrent load, so
        // say so next to the methodology rather than leaving a reader to
        // assume a quiet server.
        writeln!(
            f,
            "concurrency : {}{}",
            report.meta.concurrency,
            if report.meta.concurrency > 1 {
                "  (latency measured under concurrent load)"
            } else {
                "  (sequential)"
            }
        )?;
        writeln!(f)?;
        writeln!(f, "Comparability")?;
        writeln!(f, "-------------")?;
        writeln!(f, "dataset     : {}", report.comparability.dataset_id)?;
        match report.comparability.full_instance_count {
            Some(full) => writeln!(
                f,
                "coverage    : {} of {} ({:.1}%)",
                report.comparability.instance_count,
                full,
                report.comparability.coverage_fraction.unwrap_or(0.0) * 100.0
            )?,
            None => writeln!(
                f,
                "coverage    : {} (full benchmark size unknown)",
                report.comparability.instance_count
            )?,
        }
        writeln!(
            f,
            "judge       : {} ({})",
            report.comparability.judge_type, report.comparability.judge_model
        )?;
        writeln!(f, "retrieval   : {}", report.comparability.retrieval_only)?;
        writeln!(f, "build       : {}", report.comparability.build_profile)?;
        writeln!(f, "ingest wait : {:?}", report.comparability.ingest_wait)?;
        writeln!(f, "concurrency : {}", report.comparability.concurrency)?;
        writeln!(f, "top_k       : {}", report.comparability.top_k)?;
        writeln!(
            f,
            "signal      : {}",
            report.comparability.signal_metric.label()
        )?;
        for bundle in &report.meta.dataset_bundles {
            writeln!(
                f,
                "dataset file: {} ({} bytes, sha256 {})",
                bundle.path, bundle.size_bytes, bundle.sha256
            )?;
        }
        writeln!(
            f,
            "pipeline    : git {} (dirty={})",
            report.meta.pipeline_code.git_commit, report.meta.pipeline_code.dirty
        )?;
        writeln!(
            f,
            "question counts: total {} types {:?} categories {:?}",
            report.meta.question_counts.total_instances,
            report.meta.question_counts.by_question_type,
            report.meta.question_counts.by_dataset_category
        )?;
        writeln!(
            f,
            "context     : {} input tokens; trimming={} requests={} candidates_dropped={}",
            report.meta.context_budget.input_tokens,
            report.meta.context_budget.trimming_applied,
            report.meta.context_budget.requests_trimmed,
            report.meta.context_budget.candidates_dropped
        )?;
        writeln!(
            f,
            "contracts   : top_k violations {} total errors {}",
            report.meta.contract_errors.top_k_violations, report.meta.contract_errors.total_errors
        )?;
        writeln!(
            f,
            "tasks       : failed {} missing {} duplicated {} ingest_failed_conversations {} incomplete_derivation {} (failed {} unobserved {}; timed_out {}) publication_bar={}",
            report.meta.task_completeness.failed,
            report.meta.task_completeness.missing,
            report.meta.task_completeness.duplicated,
            report.meta.task_completeness.ingest_failed_conversations,
            report.meta.task_completeness.incomplete_derivation,
            report.meta.task_completeness.incomplete_derivation_failed,
            report.meta.task_completeness.incomplete_derivation_unobserved,
            report.meta.task_completeness.incomplete_derivation_timed_out,
            report.meta.task_completeness.meets_publication_bar
        )?;
        if !report.meta.task_completeness.meets_publication_bar {
            writeln!(
                f,
                "PUBLICATION  : does not meet the publication bar; every task must succeed"
            )?;
        }
        if report.meta.task_completeness.incomplete_derivation > 0 {
            writeln!(f, "INCOMPLETE   : {} fresh memor{} lack successful HyPE derivation (failed {} never observed {}); this run is not clean",
                report.meta.task_completeness.incomplete_derivation,
                if report.meta.task_completeness.incomplete_derivation == 1 { "y" } else { "ies" },
                report.meta.task_completeness.incomplete_derivation_failed,
                report.meta.task_completeness.incomplete_derivation_unobserved)?;
        }
        if report
            .meta
            .task_completeness
            .incomplete_derivation_timed_out
            > 0
        {
            writeln!(f, "HYPE TIMEOUTS: {} waiter timeout(s) recorded; derivation completeness is not reduced",
                report.meta.task_completeness.incomplete_derivation_timed_out)?;
        }
        writeln!(
            f,
            "limit       : {}",
            report.comparability.leaderboard_limit
        )?;
        for note in &report.comparability.compliance_notes {
            writeln!(f, "non-compliance: {note}")?;
        }
        writeln!(
            f,
            "repeats     : {} ({:?})",
            report.comparability.repetitions, report.comparability.repeat_scope
        )?;
        writeln!(f, "verdict     : {}", report.comparability.verdict)?;
        writeln!(f)?;

        let m = &report.metrics;
        writeln!(f, "Summary")?;
        writeln!(f, "-------")?;
        let all_ingests_failed = report.meta.task_completeness.ingest_failed_conversations > 0
            && report.meta.task_completeness.failed == report.meta.instance_count;
        if all_ingests_failed {
            writeln!(
                f,
                "accuracy            : UNAVAILABLE — every conversation ingest failed; no score was produced (cause: {})",
                report.meta.task_completeness.ingest_failure_cause.as_deref().unwrap_or("unknown ingest failure")
            )?;
        } else {
            writeln!(
                f,
            "accuracy            : {} ({}/{} graded; {} total questions; {} partial, {} incorrect)",
                m.accuracy
                    .map_or("not covered".to_owned(), |value| format!("{value:.4}")),
                m.correct,
                m.graded_questions,
                m.total_questions,
                m.partial,
                m.incorrect
            )?;
        }
        if let Some(stability) = &report.stability {
            writeln!(f, "{}", stability.scope.stability_heading())?;
            writeln!(
                f,
                "  scope: {}",
                stability_scope_note(stability.scope, report.comparability.repetitions)
            )?;
            for (name, metric) in &stability.headline {
                writeln!(
                    f,
                    "  {name:<18}: repetitions {:?}  spread {:.4}  median {:.4}",
                    metric.repetitions, metric.spread, metric.median,
                )?;
            }
        }
        writeln!(
            f,
            "ingestion errors    : {}    retrieval errors : {}",
            m.ingestion_errors, m.retrieval_errors
        )?;
        writeln!(f)?;
        writeln!(f, "Latency (ms)")?;
        writeln!(
            f,
            "  write  : p50 {}  p95 {}  mean {}",
            latency(m.latency.write_p50_ms),
            latency(m.latency.write_p95_ms),
            latency(m.latency.write_mean_ms)
        )?;
        writeln!(
            f,
            "  read   : p50 {}  p95 {}  mean {}",
            latency(m.latency.read_p50_ms),
            latency(m.latency.read_p95_ms),
            latency(m.latency.read_mean_ms)
        )?;
        writeln!(
            f,
            "write quality      : store rate {}  dedup rate {}",
            rate(m.write_quality.store_rate),
            rate(m.write_quality.dedup_rate)
        )?;
        writeln!(
            f,
            "answer shape       : single {} (acc {})  many {} (acc {})  abstained {} (acc {})",
            m.answer_shape.single,
            accuracy(m.answer_shape.single_accuracy),
            m.answer_shape.many,
            accuracy(m.answer_shape.many_accuracy),
            m.answer_shape.abstained,
            accuracy(m.answer_shape.abstained_accuracy)
        )?;
        writeln!(
            f,
            "committed precision: {} ({} committed answers)",
            accuracy(m.answer_shape.committed_precision),
            m.answer_shape.committed
        )?;
        if !report.write_stage_latency.is_empty() {
            writeln!(f)?;
            writeln!(f, "Encode stage latency (per-memory trace, µs)")?;
            writeln!(f, "------------------------------------------")?;
            for stage in &report.write_stage_latency {
                writeln!(
                    f,
                    "  {:<16} median {:>8}  p95 {:>8}  failures {:>4}  timeouts {:>4}",
                    stage.stage,
                    stage.median_us,
                    stage.p95_us,
                    stage.failure_count,
                    stage.timeout_count
                )?;
            }
        }
        writeln!(f)?;
        writeln!(
            f,
            "Tokens   : write_avg {:.1}  read_avg {:.1}  total {}",
            m.tokens.write_avg, m.tokens.read_avg, m.tokens.grand_total
        )?;
        writeln!(f)?;

        writeln!(f, "Retrieval quality")?;
        writeln!(f, "  Signal metric: {}", report.meta.signal_metric.label())?;
        // Headline: answer-supporting context recall (semantic, LLM-judged).
        match &m.context_recall {
            Some(c) => writeln!(
                f,
                "  Context recall (headline) : {:.4}  ({}/{} answer-supporting)",
                c.supported_rate, c.n_supported, c.n_judged
            )?,
            None => writeln!(
                f,
                "  Context recall (headline) : n/a  (no LLM judge; run with --features live-llm)"
            )?,
        }
        // Deprecated diagnostic: substring recall@k. Rewards lexical
        // overlap (Kamalloo 2023 / NoLiMa); kept only to contrast.
        if let Some(r) = &m.retrieval {
            writeln!(
                f,
                "  Substring recall@k (DEPRECATED diagnostic — Kamalloo 2023 / NoLiMa):"
            )?;
            writeln!(f, "    Recall@1  : {:.4}", r.recall_at_1)?;
            writeln!(
                f,
                "    Recall@5  : {:.4}    Recall@10 : {:.4}",
                r.recall_at_5, r.recall_at_10
            )?;
            writeln!(
                f,
                "    NDCG@5    : {} ({}/{} queries)    NDCG@10   : {} ({}/{} queries)",
                format_ndcg(r.ndcg_at_5),
                r.ndcg_at_5_count,
                r.query_count,
                format_ndcg(r.ndcg_at_10),
                r.ndcg_at_10_count,
                r.query_count
            )?;
            // Not deprecated: MRR reads rank, not lexical overlap, so it
            // still separates runs once recall@10 saturates.
            writeln!(f, "    MRR       : {:.4}", r.mrr)?;
        }
        writeln!(f)?;

        writeln!(f, "Per-capability")?;
        writeln!(f, "--------------")?;
        writeln!(
            f,
            "  {:<26} {:>7} {:>10} {:>12}  retrieval",
            "capability", "questions", "accuracy", "confidence"
        )?;
        for c in &m.per_capability {
            if c.count == 0 {
                writeln!(
                    f,
                    "  {:<26} {:>7} {:>10} {:>12}  not covered",
                    c.capability.label(),
                    0,
                    "n/a",
                    "n/a"
                )?;
                continue;
            }
            let confidence = if c.low_confidence { "low" } else { "normal" };
            let retrieval = c.retrieval.as_ref().map_or_else(
                || "n/a".to_owned(),
                |r| {
                    format!(
                        "R@1 {:.3} R@5 {:.3} R@10 {:.3} NDCG@5 {} ({}/{}) NDCG@10 {} ({}/{}) MRR {:.3}",
                        r.recall_at_1,
                        r.recall_at_5,
                        r.recall_at_10,
                        format_ndcg(r.ndcg_at_5),
                        r.ndcg_at_5_count,
                        r.query_count,
                        format_ndcg(r.ndcg_at_10),
                        r.ndcg_at_10_count,
                        r.query_count,
                        r.mrr
                    )
                },
            );
            writeln!(
                f,
                "  {:<26} {:>7} {:>10} {:>12}  {} (graded {})",
                c.capability.label(),
                c.count,
                c.accuracy
                    .map_or("not covered".to_owned(), |value| format!("{value:.4}")),
                confidence,
                retrieval,
                c.graded_count
            )?;
            if let Some(stability) = &report.stability {
                if let Some(metrics) = stability.per_capability.get(c.capability.id()) {
                    for (name, metric) in metrics {
                        writeln!(
                            f,
                            "    stability {name}: repetitions {:?}, spread {:.4}, median {:.4}",
                            metric.repetitions, metric.spread, metric.median,
                        )?;
                    }
                }
            }
            if let Some(context) = &c.context_recall {
                writeln!(
                    f,
                    "    context recall: {:.4} ({}/{})",
                    context.supported_rate, context.n_supported, context.n_judged
                )?;
            }
        }
        if !report.arms.is_empty() {
            writeln!(
                f,
                "  control arms (floor | measured | ceiling | position; metric)"
            )?;
            let measured = report
                .arms
                .iter()
                .find(|a| a.arm == crate::bench::config::EvalArm::Measured);
            if let Some(measured) = measured {
                for bracket in &measured.brackets {
                    let Some(c) = measured
                        .metrics
                        .per_capability
                        .iter()
                        .find(|x| x.capability == bracket.capability)
                    else {
                        continue;
                    };
                    if c.count == 0 {
                        continue;
                    }
                    let value = |value: Option<f64>| {
                        value.map_or_else(|| "n/a".to_owned(), |value| format!("{value:.4}"))
                    };
                    let warning = bracket.at_or_below_floor;
                    let metric = match bracket.metric {
                        Some(crate::bench::report::shape::CapabilityBracketMetric::Accuracy) => "accuracy",
                        Some(crate::bench::report::shape::CapabilityBracketMetric::RetrievalRecallAt1) => "retrieval_recall_at_1",
                        None => "unavailable (no judged accuracy or retrieval figure)",
                    };
                    writeln!(
                        f,
                        "    {:<26} {} | {} | {} | {}  ({}){}",
                        c.capability.label(),
                        value(bracket.floor),
                        value(bracket.measured),
                        value(bracket.ceiling),
                        bracket
                            .position
                            .map_or_else(|| "n/a".to_owned(), |p| format!("{p:.3}")),
                        metric,
                        if warning {
                            "  WARNING: memory contributed nothing on this axis"
                        } else {
                            ""
                        }
                    )?;
                }
            }
        }
        writeln!(f)?;

        if !m.per_dimension.is_empty() {
            writeln!(f, "Per-dimension")?;
            let mut entries: Vec<(&String, &DimensionMetrics)> = m.per_dimension.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            for (tag, d) in entries {
                writeln!(
                    f,
                    "  {:<18} {}  ({}/{})",
                    tag,
                    d.accuracy
                        .map_or("not covered".to_owned(), |value| format!("{value:.4}")),
                    d.correct,
                    d.graded_count
                )?;
            }
            writeln!(f)?;
        }

        write!(
            f,
            "{}",
            category_block(report.per_category.as_deref(), report.uncategorized_count)
        )?;

        if !report.competitors.is_empty() {
            writeln!(f, "Competitor comparison")?;
            writeln!(f, "---------------------")?;
            for c in &report.competitors {
                writeln!(f, "  {:<18} {:.4}    {}", c.system, c.accuracy, c.source)?;
                if !c.note.is_empty() {
                    writeln!(f, "                       note: {}", c.note)?;
                }
            }
        }

        f.flush()?;
        Ok(())
    }
}

/// Render the dataset-native category section, or nothing for an untagged
/// benchmark.
pub(crate) fn category_block(
    categories: Option<&[crate::bench::report::category::CategoryMetrics]>,
    _uncategorized_count: usize,
) -> String {
    let Some(categories) = categories else {
        return String::new();
    };
    let mut out = String::new();
    let _ = writeln!(out, "Per-category accuracy");
    let _ = writeln!(out, "---------------------");
    let _ = writeln!(
        out,
        "  {:<34} {:>7} {:>10} {:>7}",
        "category", "questions", "accuracy", "graded"
    );
    for category in categories {
        let label = format!(
            "{}  {}",
            category.category.as_deref().unwrap_or("untagged"),
            category.meaning
        );
        if category.graded_count == 0 {
            let _ = writeln!(
                out,
                "  {:<34} {:>7} {:>10} {:>7}",
                label, category.count, "not covered", category.graded_count
            );
        } else {
            let _ = writeln!(
                out,
                "  {:<34} {:>7} {:>10.4} {:>7}",
                label,
                category.count,
                category.accuracy.expect("graded category has accuracy"),
                category.graded_count
            );
        }
    }
    let _ = writeln!(
        out,
        "  protocol: LoCoMo accuracy uses all 5 categories, including adversarial category 5; excluding it can inflate scores by about 25 points."
    );
    out.push('\n');
    out
}

fn latency(value: Option<u64>) -> String {
    value.map_or_else(|| "unavailable".to_owned(), |value| format!("{value} ms"))
}

fn rate(value: Option<f64>) -> String {
    value.map_or_else(|| "unavailable".to_owned(), |value| format!("{value:.4}"))
}

fn accuracy(value: Option<f64>) -> String {
    value.map_or_else(|| "unavailable".to_owned(), |value| format!("{value:.4}"))
}

/// Render the seven-axis capability section for terminal output.
pub(crate) fn capability_block(report: &BenchmarkReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Per-capability");
    let _ = writeln!(out, "--------------");
    let _ = writeln!(
        out,
        "  {:<26} {:>7} {:>10} {:>12}  retrieval",
        "capability", "questions", "accuracy", "confidence"
    );
    for capability in Capability::ALL {
        let metrics = report
            .metrics
            .per_capability
            .iter()
            .find(|metrics| metrics.capability == capability);
        let Some(metrics) = metrics else {
            let _ = writeln!(
                out,
                "  {:<26} {:>7} {:>10} {:>12}  not covered",
                capability.label(),
                0,
                "n/a",
                "n/a"
            );
            continue;
        };
        if metrics.count == 0 {
            let _ = writeln!(
                out,
                "  {:<26} {:>7} {:>10} {:>12}  not covered",
                capability.label(),
                0,
                "n/a",
                "n/a"
            );
            continue;
        }
        let confidence = if metrics.low_confidence {
            "low"
        } else {
            "normal"
        };
        let retrieval = metrics.retrieval.as_ref().map_or_else(
            || "n/a".to_owned(),
            |retrieval| {
                format!(
                    "R@1 {:.3} R@5 {:.3} R@10 {:.3} NDCG@5 {} ({}/{}) NDCG@10 {} ({}/{}) MRR {:.3}",
                    retrieval.recall_at_1,
                    retrieval.recall_at_5,
                    retrieval.recall_at_10,
                    format_ndcg(retrieval.ndcg_at_5),
                    retrieval.ndcg_at_5_count,
                    retrieval.query_count,
                    format_ndcg(retrieval.ndcg_at_10),
                    retrieval.ndcg_at_10_count,
                    retrieval.query_count,
                    retrieval.mrr
                )
            },
        );
        let _ = writeln!(
            out,
            "  {:<26} {:>7} {:>10} {:>12}  {} (graded {})",
            capability.label(),
            metrics.count,
            metrics
                .accuracy
                .map_or("not covered".to_owned(), |value| format!("{value:.4}")),
            confidence,
            retrieval,
            metrics.graded_count
        );
        if let Some(context) = &metrics.context_recall {
            let _ = writeln!(
                out,
                "    context recall: {:.4} ({}/{})",
                context.supported_rate, context.n_supported, context.n_judged
            );
        }
    }
    out
}

fn format_ndcg(value: Option<f64>) -> String {
    value.map_or_else(|| "n/a".to_owned(), |score| format!("{score:.3}"))
}

#[cfg(test)]
mod tests {
    use super::{capability_block, category_block};
    use crate::bench::report::category::CategoryMetrics;
    use crate::bench::report::shape::{BenchmarkMeta, BenchmarkReport};
    use crate::bench::score::metrics::compute_full_metrics;

    #[test]
    fn stdout_capability_block_lists_all_axes_as_not_covered() {
        let report = BenchmarkReport::build(
            BenchmarkMeta::new("test", "Test", "", "heuristic", 0),
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let block = capability_block(&report);
        for label in [
            "Fact recall",
            "Compositional inference",
            "Temporal reasoning",
            "Memory governance",
            "Personalization",
            "Context execution",
            "Safety / privacy",
        ] {
            assert!(block.contains(label), "missing capability {label}");
        }
        assert_eq!(block.matches("not covered").count(), 7);
    }

    #[test]
    fn category_block_marks_zero_questions_as_not_covered() {
        let categories = vec![CategoryMetrics {
            category: Some(String::from("5")),
            meaning: String::from("adversarial / unanswerable"),
            count: 0,
            graded_count: 0,
            correct_count: 0,
            accuracy: None,
        }];
        let block = category_block(Some(categories.as_slice()), 0);
        assert!(block.contains("5  adversarial / unanswerable"));
        assert!(block.contains("not covered"));
        assert!(!block.contains("0.0000"));
    }

    #[test]
    fn category_block_is_absent_for_untagged_benchmarks() {
        assert!(category_block(None, 0).is_empty());
    }

    #[test]
    fn category_accuracy_and_graded_count_are_consistent() {
        let categories = vec![CategoryMetrics {
            category: Some(String::from("1")),
            meaning: String::from("single-hop"),
            count: 2,
            graded_count: 2,
            correct_count: 1,
            accuracy: Some(0.75),
        }];
        let block = category_block(Some(categories.as_slice()), 0);
        assert!(block.contains("0.7500"));
        assert!(block.contains("graded"));
        assert!(!block.contains("1/2 correct/graded"));
    }

    #[test]
    fn category_label_distinguishes_literal_uncategorized_from_untagged() {
        let categories = vec![
            CategoryMetrics {
                category: Some(String::from("uncategorized")),
                meaning: String::from("unknown"),
                count: 1,
                graded_count: 1,
                correct_count: 1,
                accuracy: Some(1.0),
            },
            CategoryMetrics {
                category: None,
                meaning: String::from("not tagged"),
                count: 1,
                graded_count: 1,
                correct_count: 1,
                accuracy: Some(1.0),
            },
        ];
        let block = category_block(Some(categories.as_slice()), 1);
        assert!(block.contains("uncategorized  unknown"));
        assert!(block.contains("untagged  not tagged"));
    }
}
