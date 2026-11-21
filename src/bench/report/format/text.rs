//! Plain-text reporter — ASCII summary for terminal viewing.

use std::collections::HashMap;
use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use super::Reporter;
use crate::bench::capability::Capability;
use crate::bench::report::run_report::DrainBarrierStats;
use crate::bench::report::shape::BenchmarkReport;
use crate::bench::report::stability::stability_scope_note;
use crate::bench::score::metrics::DimensionMetrics;
use crate::bench::score::stats::ConfidenceInterval;
// Not re-exported beside `DrainBarrierStats`, so it comes from the barrier's
// own module.
use crate::client::drain::DrainVerdict;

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
        // The artifacts are named by the nanosecond epoch below and the
        // directory they land in is whatever the operator typed, so the
        // only trustworthy "when" is this one.
        writeln!(
            f,
            "run started : {}",
            utc_timestamp(report.meta.run_started_unix_nanos)
        )?;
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
            report.meets_publication_bar()
        )?;
        // The bar is task completeness AND a settled write path, so the line
        // has to name which half failed: "every task succeeded" is not the
        // same claim as "the corpus the tasks read was finished".
        if !report.meets_publication_bar() {
            let cause = if report.meta.task_completeness.meets_publication_bar {
                "the write path was never proven settled, so every figure is a floor"
            } else {
                "every task must succeed"
            };
            writeln!(
                f,
                "PUBLICATION  : does not meet the publication bar; {cause}"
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
        // The two write-path caveats, beside the figures they bound rather
        // than in the run-report sidecar. Both print only when there is
        // something to say: a settled drain and a clean extraction are the
        // expected case and need no line.
        if let Some(drain) = report.drain.as_ref() {
            if !drain.flushed {
                writeln!(f, "DRAIN        : {}", drain_clause(drain))?;
            }
        }
        if let Some(extraction) = report.extraction.as_ref() {
            if extraction.dropped > 0 || extraction.tier_failed > 0 {
                writeln!(
                    f,
                    "EXTRACTION   : {} item(s) dropped and {} tier failure(s) over {} LLM-tier \
                     run(s); dropped input never became retrievable graph, which caps recall \
                     before the read path is reached",
                    extraction.dropped, extraction.tier_failed, extraction.tier_ran_llm
                )?;
            }
            // The per-reason breakdown, when the scrape kept it. Named as a
            // subset: `dropped` also sums enqueue and schema-filter drops,
            // which carry no `reason` label, so these need not add up to it.
            if !extraction.dropped_by_reason.is_empty() {
                let reasons = extraction
                    .dropped_by_reason
                    .iter()
                    .map(|(reason, count)| format!("{reason} {count}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                writeln!(
                    f,
                    "  apply-pass drop reasons: {reasons} (a subset of the dropped total; \
                     enqueue and schema-filter drops carry no reason label)"
                )?;
            }
        }
        // A read-only run's figures are bounded by an ingest it did not
        // perform, and the only record of that ingest is the corpus manifest.
        for caveat in &report.meta.corpus_caveats {
            writeln!(f, "CORPUS       : {caveat}")?;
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
            // The headline is a mean score over a 1.0 / 0.5 / 0.0 scale, so
            // the same number means two different things depending on
            // whether any answer took half credit. Say which one produced
            // it rather than leaving a reader to divide correct by graded
            // and wonder why it disagrees.
            writeln!(
                f,
                "  scoring regime    : {}",
                scoring_regime(
                    m.correct,
                    m.partial,
                    m.graded_questions,
                    &report.meta.judge_type
                )
            )?;
        }
        if let Some(stability) = &report.stability {
            writeln!(f, "{}", stability.scope.stability_heading())?;
            writeln!(
                f,
                "  scope: {}",
                // `StabilityReport::repetitions` is the count of reports that
                // were actually merged. `Comparability::repetitions` is the
                // published sub-run's own metadata, which reads `1` on a
                // read-scope stability run — printing it would announce one
                // repetition directly above three-value spreads.
                stability_scope_note(stability.scope, stability.repetitions)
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
        // `unavailable` beside a figure is not noise: each of these is gated
        // on its own evidence, so one side reading `unavailable` while the
        // other carries a number is the expected shape while the plumbing
        // lands one side at a time.
        writeln!(
            f,
            "Tokens   : write_avg {:.1}  read_avg {:.1}  total {}",
            m.tokens.write_avg, m.tokens.read_avg, m.tokens.grand_total
        )?;
        // Ours, not Brain's, and on its own line so it cannot be read as part
        // of the store's cost above.
        writeln!(
            f,
            "Harness  : synthesis avg {:.1}  synthesis total {}  judging total {}",
            m.tokens.synth_avg,
            m.tokens.synth_total,
            report
                .meta
                .judge_token_total
                .map_or_else(|| "unavailable".to_owned(), |total| total.to_string())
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
            // NDCG is conditional on a query having a relevant item at all,
            // so its denominator is not the recall@k denominator. Printing
            // the figures side by side without that fact is how a 0.88
            // ends up next to a recall@1 of 0.065.
            writeln!(
                f,
                "      {}",
                ndcg_population_note(r.ndcg_at_5, r.ndcg_at_5_count, r.query_count)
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

        write!(f, "{}", per_dimension_block(&m.per_dimension))?;

        write!(
            f,
            "{}",
            category_block(report.per_category.as_deref(), report.uncategorized_count)
        )?;

        if !report.competitors.is_empty() {
            writeln!(f, "Competitor comparison")?;
            writeln!(f, "---------------------")?;
            // Published rows are scored binary, and they are measurements of
            // a full benchmark run. Whether our figure may be read against
            // them turns on the scoring regime AND on the run itself, so the
            // block has to carry both before anyone reads the two columns as
            // the same measurement.
            writeln!(
                f,
                "{}",
                competitor_scoring_caveat(
                    m.correct,
                    m.partial,
                    m.graded_questions,
                    ComparabilityGates::of(report),
                    report
                        .stability
                        .as_ref()
                        .and_then(|stability| stability.accuracy_sampling_ci),
                )
            )?;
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

/// The DRAIN caveat, keyed on WHY the barrier stopped waiting.
///
/// Every give-up used to print one sentence, because `flushed: false` was
/// the whole of what reached here, and the conclusions differ: queues that
/// never emptied bound the figures below from underneath, while a metrics
/// endpoint that never answered says nothing about them at all. The second
/// is an address to fix, not an extractor to wait for, and the line must
/// not send its reader after the wrong one —
/// [`DrainBarrierStats::verdict`](crate::client::drain::DrainBarrierStats::verdict)
/// is what tells them apart.
fn drain_clause(drain: &DrainBarrierStats) -> String {
    match drain.verdict {
        // No scrape succeeded, so the pipeline was not observed slow — it
        // was not observed. "A floor, not a measurement" would be a claim
        // this run cannot make either way.
        Some(DrainVerdict::NeverScraped) => format!(
            "the write path was NOT observed at all: {}. Whether the reads below raced \
             extraction is unknown, and the usual cause is a wrong metrics address rather \
             than a slow server, so every accuracy figure below is unattested.",
            DrainVerdict::NeverScraped.as_str()
        ),
        // The remaining give-ups each observed the pipeline still working,
        // which is what makes the figures below a lower bound.
        Some(verdict) => format!(
            "the write path was NOT proven settled before the first read: {}. Reads may have \
             raced extraction, so every accuracy figure below is a floor, not a measurement. {}",
            verdict.as_str(),
            drain_counter_clause(drain)
        ),
        // An archived report from before the verdict was recorded.
        None => format!(
            "the write path was NOT proven settled before the first read, and this report \
             records no reason; reads may have raced extraction, so every accuracy figure \
             below is a floor, not a measurement. {}",
            drain_counter_clause(drain)
        ),
    }
}

/// What the drain counters are allowed to say, which is less than they look.
///
/// Both fields are cumulative per-process Prometheus counters read
/// absolutely, not deltas over this run: two archived runs of the same corpus
/// report 5527 and 5315 extractor items — it went DOWN, so those were
/// separate server processes. Attributing either figure to this run would
/// manufacture a per-run measurement out of a server-lifetime total.
///
/// A counter no scrape ever read is now `None` rather than `0`, so there is
/// no longer an ambiguous zero to explain away: the only caller that can
/// reach the unobserved arm is a verdict-less archived report, since
/// [`DrainVerdict::NeverScraped`] is handled above and every other verdict
/// implies a scrape succeeded.
fn drain_counter_clause(drain: &DrainBarrierStats) -> String {
    let (Some(items), Some(rows)) = (drain.extractor_items_written, drain.statement_rows_embedded)
    else {
        return "No drain counter was observed.".to_owned();
    };
    format!(
        "At the last scrape the server's counters stood at {items} extractor item(s) written \
         and {rows} statement row(s) embedded — cumulative per-process totals over everything \
         that server has ingested, not this run's output."
    )
}

/// Points earned under the grading scale the scorer actually uses:
/// correct 1.0, partial 0.5, incorrect 0.0.
fn scored_points(correct: usize, partial: usize) -> f64 {
    correct as f64 + partial as f64 * 0.5
}

/// Which scoring regime produced a mean score, and — when partials
/// contributed — how much of the figure they are.
///
/// With no partials the mean score IS the binary correct/graded rate and is
/// directly comparable with a binary-scored published number. With partials
/// it is not, and the only honest thing to print beside it is the share of
/// the score they carry plus the binary re-score a leaderboard would read.
///
/// `judge_type` is needed because the heuristic judge is now binary too, so
/// the partial-free branch no longer implies an LLM-graded run. A matching
/// REGIME is not a matching JUDGE: the heuristic grader agrees with the LLM
/// judge on 79 of 199 answers, with 45 Correct↔Incorrect flips, and conv-26's
/// 0.4925 re-reads as 0.1759 under it. Comparable arithmetic over
/// incomparable grades is still not comparable.
fn scoring_regime(correct: usize, partial: usize, graded: usize, judge_type: &str) -> String {
    if graded == 0 {
        return "not measured — no answer was graded, so no scoring regime applies".to_owned();
    }
    if partial == 0 && judge_type == "heuristic" {
        return format!(
            "binary, heuristically graded — every one of the {graded} graded answers scored 1.0 or 0.0, \
             the same regime as published numbers, but the grades are the heuristic judge's, which \
             disagreed with the LLM judge on 120 of the 199 answers both have graded. Read this as a \
             floor; it is not publishable"
        );
    }
    if partial == 0 {
        return format!(
            "binary — no partial credits, so every one of the {graded} graded answers scored 1.0 or 0.0 \
             and this figure is directly comparable with binary-scored published numbers"
        );
    }
    let points = scored_points(correct, partial);
    let partial_points = partial as f64 * 0.5;
    let share = if points > 0.0 {
        partial_points / points * 100.0
    } else {
        0.0
    };
    let binary = correct as f64 / graded as f64;
    format!(
        "PARTIAL CREDIT — {partial} partial answer(s) at 0.5 contribute {partial_points:.1} of the \
         {points:.1} scored points ({share:.1}% of the figure); re-scored binary (a partial counts \
         wrong) it reads {binary:.4} ({correct}/{graded}). Do NOT quote the figure above against \
         binary-scored published numbers"
    )
}

/// The run-level conditions that decide whether our figure may be set beside
/// a published row, whatever regime graded it.
///
/// Each one has its own remedy, which is why they are reported separately
/// rather than as a single "not comparable": a canary protocol is re-run under
/// the protocol the verdict names, a run below the publication bar read a
/// corpus whose write path was never proven settled, and an unstable headline
/// needs repetitions. A reader told only that the figure is unquotable cannot
/// tell which run to do again.
#[derive(Debug, Clone, Copy)]
struct ComparabilityGates {
    /// The protocol conditions permit comparing this run with another.
    cross_comparable: bool,
    /// Every task succeeded and the write path was proven settled.
    publishable: bool,
    /// No published figure moved further than its tolerance across
    /// repetitions.
    stable: bool,
}

impl ComparabilityGates {
    /// Read the three gates off an assembled report.
    fn of(report: &BenchmarkReport) -> Self {
        Self {
            cross_comparable: report.is_cross_comparable(),
            publishable: report.meets_publication_bar(),
            stable: !report.is_unstable(),
        }
    }

    /// The reasons our figure may not be quoted beside the competitor rows,
    /// each naming the line of this report that details it. Empty only when
    /// all three gates pass.
    fn blockers(self) -> Vec<&'static str> {
        let mut blockers = Vec::new();
        if !self.cross_comparable {
            blockers.push(
                "the protocol is not cross-comparable (the `verdict` line above names the conditions that failed)",
            );
        }
        if !self.publishable {
            blockers.push(
                "the run misses the publication bar (the `PUBLICATION` line above names which half of it failed)",
            );
        }
        if !self.stable {
            blockers.push(
                "a published figure moves further than its tolerance between repetitions (see the stability block above)",
            );
        }
        blockers
    }
}

/// The question-sampling interval on our headline accuracy, for the one branch
/// that invites a reader to set it beside a published row.
///
/// The repetition spreads in the summary bound which RUN was quoted. This
/// bounds which QUESTIONS were asked, which no number of repetitions reduces,
/// and on the LoCoMo corpus it is the wider of the two: a published row inside
/// the interval is not separated from our figure at all. It is available
/// exactly where it is needed — a run can only reach the comparable branch
/// with more than one repetition, and that is also what produces the stability
/// report this interval travels on.
fn sampling_interval_clause(sampling_ci: Option<ConfidenceInterval>) -> String {
    sampling_ci.map_or_else(String::new, |ci| {
        format!(
            ", to within our question-sampling {:.0}% CI of ±{:.4} ([{:.4}, {:.4}]); a row inside \
             that interval is not separated from our figure",
            ci.level * 100.0,
            ci.half_width(),
            ci.lower,
            ci.upper,
        )
    })
}

/// The lines that have to sit above the competitor rows so the table is not
/// read as apples-to-apples.
///
/// Two independent things make our figure unquotable beside a published row,
/// and the block carries both. The scoring REGIME is one: a mean over
/// 1.0 / 0.5 / 0.0 is not the binary rate those rows report. The RUN is the
/// other, and it is the one that fires in practice — a debug, question-capped,
/// read-scope or unrepeated run is a canary however its answers were graded,
/// and `ComparabilityGates` is the only thing here that knows it.
///
/// Both judges score binary, so `partial` is zero on every run a current judge
/// grades and the partial-credit arithmetic is a defensive path, not the
/// common one: [`Verdict::Partial`](crate::bench::core::outcome::Verdict::Partial)
/// still scores 0.5, so a judge that emits one must still find the binary
/// re-score printed beside the table. A partial count of zero is therefore
/// evidence about the grades alone and says nothing about the run.
fn competitor_scoring_caveat(
    correct: usize,
    partial: usize,
    graded: usize,
    gates: ComparabilityGates,
    sampling_ci: Option<ConfidenceInterval>,
) -> String {
    if graded == 0 {
        return "  scoring: nothing in this run was graded, so there is no figure of ours to compare \
                with the rows below."
            .to_owned();
    }
    let blockers = gates.blockers();
    let mut out = String::new();
    if partial == 0 {
        let _ = write!(
            out,
            "  scoring: our accuracy above is binary (no partial credits), the same regime as the \
             rows below"
        );
        if blockers.is_empty() {
            let _ = write!(
                out,
                " — these are directly comparable{}.",
                sampling_interval_clause(sampling_ci)
            );
        } else {
            let _ = write!(
                out,
                "; the regime is the only thing this run shares with them."
            );
        }
    } else {
        let points = scored_points(correct, partial);
        let partial_points = partial as f64 * 0.5;
        let share = if points > 0.0 {
            partial_points / points * 100.0
        } else {
            0.0
        };
        let binary = correct as f64 / graded as f64;
        let _ = write!(
            out,
            "  WARNING: not apples-to-apples — our accuracy above carries partial credit ({partial} answers \
             at 0.5, {share:.1}% of the figure) while the rows below are scored binary; the binary re-score \
             a leaderboard would read is {binary:.4} ({correct}/{graded}), not the headline."
        );
    }
    if !blockers.is_empty() {
        let _ = write!(
            out,
            "\n  WARNING: our figure above must NOT be quoted against the rows below — {}.",
            blockers.join("; ")
        );
    }
    out
}

/// How a mean score was earned, for the parenthetical beside it.
///
/// A half-credit score cannot be produced by a correct/total fraction, so
/// printing one there invites the reader to conclude the report is wrong.
/// This spells the arithmetic out instead.
fn score_breakdown(correct: usize, partial: usize, incorrect: usize, graded: usize) -> String {
    if graded == 0 {
        return "no graded questions".to_owned();
    }
    if partial == 0 {
        return format!("{correct}/{graded} correct, no partial credit");
    }
    format!(
        "{:.1}/{graded} points: {correct} correct, {partial} partial at 0.5, {incorrect} incorrect",
        scored_points(correct, partial)
    )
}

/// What the NDCG denominator is, since it is not the recall@k denominator.
///
/// ONE COUNT COVERS BOTH CUTS. `mean_ndcg_at_k` excludes a query only when
/// `ndcg_at_k` returns `None`, and its two exits are `relevant.is_empty()` —
/// k-independent, since `relevant` is collected over the whole retrieved list
/// — and `idcg == 0.0`, which cannot happen for `k >= 1` because the ideal
/// gain's first term is `1/log2(2) = 1`. So `ndcg_at_5_count` and
/// `ndcg_at_10_count` are always equal, and printing them as two figures sent
/// the reader looking for a difference that cannot exist.
///
/// `ndcg` is passed so the note explains what is actually printed beside it:
/// `compute_retrieval_stats` withholds both figures when recall@10 is zero
/// while leaving the counts non-zero, and the closing clause about NDCG
/// reading high is nonsense above two `n/a`s.
fn ndcg_population_note(ndcg: Option<f64>, ndcg_count: usize, queries: usize) -> String {
    if queries == 0 {
        return "NDCG has no population: no query was scored.".to_owned();
    }
    if ndcg_count == 0 {
        return format!(
            "NDCG is conditional on a query having a relevant item; none of the {queries} queries did, \
             so there is no NDCG figure to read."
        );
    }
    if ndcg.is_none() {
        return format!(
            "NDCG is withheld: {ndcg_count} of {queries} queries had a relevant item somewhere in the \
             list, but none of them retrieved it within rank 10, so there is no ranking quality to \
             report."
        );
    }
    let excluded = queries.saturating_sub(ndcg_count);
    format!(
        "NDCG is conditional: only the {ndcg_count} of {queries} queries with a relevant item are scored, \
         the same population at both cuts. The other {excluded} are excluded, not scored zero, which is \
         why NDCG can read high beside a low recall@1."
    )
}

/// Render the per-dimension section, with each mean score's arithmetic
/// beside it. Empty for a run with no dimension tags.
pub(crate) fn per_dimension_block(dimensions: &HashMap<String, DimensionMetrics>) -> String {
    if dimensions.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    let _ = writeln!(out, "Per-dimension");
    let _ = writeln!(
        out,
        "  accuracy is the mean score over graded questions (correct 1.0, partial 0.5, incorrect 0.0);"
    );
    let _ = writeln!(
        out,
        "  the parenthetical is how those points were earned, so it accounts for the figure beside it."
    );
    let mut entries: Vec<(&String, &DimensionMetrics)> = dimensions.iter().collect();
    entries.sort_by(|a, b| a.0.cmp(b.0));
    for (tag, d) in entries {
        let _ = writeln!(
            out,
            "  {:<18} {}  ({})",
            tag,
            d.accuracy
                .map_or("not covered".to_owned(), |value| format!("{value:.4}")),
            score_breakdown(d.correct, d.partial, d.incorrect, d.graded_count)
        );
    }
    out.push('\n');
    out
}

/// A run's start time as a human-readable UTC instant, with the nanosecond
/// epoch that names its artifacts.
///
/// A zero is the "not recorded" sentinel the meta block stores when the
/// wall clock could not be read, not midnight 1970, so it says so.
fn utc_timestamp(unix_nanos: u128) -> String {
    if unix_nanos == 0 {
        return "unavailable (the run start time was not recorded)".to_owned();
    }
    let secs = i64::try_from(unix_nanos / 1_000_000_000).unwrap_or(i64::MAX);
    let (year, month, day) = civil_from_days(secs.div_euclid(86_400));
    let tod = secs.rem_euclid(86_400);
    let (hour, minute, second) = (tod / 3600, (tod % 3600) / 60, tod % 60);
    format!(
        "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z \
         (unix nanos {unix_nanos}, the suffix in this run's artifact filenames)"
    )
}

/// Proleptic-Gregorian year / month / day from a day count since the unix
/// epoch, via Howard Hinnant's `civil_from_days` algorithm. The inverse of
/// the `days_from_civil` the LoCoMo loader uses; no date crate is in the
/// dependency set.
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let day = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let month = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    (if month <= 2 { year + 1 } else { year }, month, day)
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
    use std::collections::HashMap;

    use super::{
        capability_block, category_block, competitor_scoring_caveat, ndcg_population_note,
        per_dimension_block, scoring_regime, utc_timestamp, ComparabilityGates,
    };
    use crate::bench::report::category::CategoryMetrics;
    use crate::bench::report::shape::{BenchmarkMeta, BenchmarkReport};
    use crate::bench::score::metrics::{compute_full_metrics, DimensionMetrics};
    use crate::bench::score::stats::ConfidenceInterval;

    /// A run whose protocol, task completeness and repetitions all clear.
    const fn clear() -> ComparabilityGates {
        ComparabilityGates {
            cross_comparable: true,
            publishable: true,
            stable: true,
        }
    }

    /// One tagged dimension, with its scoring counts.
    fn dimension(
        tag: &str,
        accuracy: Option<f64>,
        correct: usize,
        partial: usize,
        incorrect: usize,
    ) -> HashMap<String, DimensionMetrics> {
        let mut map = HashMap::new();
        map.insert(
            tag.to_owned(),
            DimensionMetrics {
                accuracy,
                count: correct + partial + incorrect,
                graded_count: correct + partial + incorrect,
                correct,
                partial,
                incorrect,
            },
        );
        map
    }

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

    /// The heuristic-judge run that motivated this: 0.4925 is 35 outright
    /// correct answers plus 126 half credits. The line must say so, and it
    /// must offer the binary re-score, because 0.4925 next to a binary
    /// 0.58 is not a comparison.
    #[test]
    fn scoring_regime_quantifies_the_partial_credit_share() {
        let note = scoring_regime(35, 126, 199, "llm:openai:gpt-4o-mini@v3");
        assert!(note.contains("PARTIAL CREDIT"), "{note}");
        assert!(note.contains("126 partial answer(s) at 0.5"), "{note}");
        assert!(note.contains("63.0 of the 98.0 scored points"), "{note}");
        assert!(note.contains("64.3% of the figure"), "{note}");
        assert!(note.contains("0.1759 (35/199)"), "{note}");
        assert!(note.contains("Do NOT quote"), "{note}");
    }

    #[test]
    fn scoring_regime_says_a_partial_free_run_is_binary() {
        let note = scoring_regime(134, 0, 199, "llm:openai:gpt-4o-mini@v3");
        assert!(note.starts_with("binary"), "{note}");
        assert!(note.contains("directly comparable"), "{note}");
        assert!(!note.contains("PARTIAL CREDIT"), "{note}");
    }

    /// The heuristic judge is binary now too, so the partial-free branch no
    /// longer implies an LLM-graded run. A matching regime is not a matching
    /// judge, and the old line called such a run directly comparable.
    #[test]
    fn scoring_regime_does_not_call_a_heuristic_run_comparable() {
        let note = scoring_regime(134, 0, 199, "heuristic");
        assert!(note.starts_with("binary"), "{note}");
        assert!(note.contains("heuristically graded"), "{note}");
        assert!(note.contains("not publishable"), "{note}");
        assert!(
            !note.contains("directly comparable"),
            "a heuristic run must not claim comparability: {note}"
        );
    }

    #[test]
    fn scoring_regime_does_not_claim_a_regime_without_grading() {
        let note = scoring_regime(0, 0, 0, "heuristic");
        assert!(note.contains("not measured"), "{note}");
        assert!(!note.contains("binary"), "{note}");
    }

    #[test]
    fn competitor_caveat_warns_when_the_regimes_differ() {
        let caveat = competitor_scoring_caveat(35, 126, 199, clear(), None);
        assert!(caveat.contains("not apples-to-apples"), "{caveat}");
        assert!(caveat.contains("126 answers"), "{caveat}");
        assert!(caveat.contains("0.1759 (35/199)"), "{caveat}");
    }

    #[test]
    fn competitor_caveat_confirms_a_binary_run_is_comparable() {
        let caveat = competitor_scoring_caveat(134, 0, 199, clear(), None);
        assert!(caveat.contains("binary (no partial credits)"), "{caveat}");
        assert!(caveat.contains("directly comparable"), "{caveat}");
        assert!(!caveat.contains("WARNING"), "{caveat}");
    }

    /// The regression this block exists to prevent: both judges score binary,
    /// so a canary run produces no partials and its regime matches the
    /// published rows exactly. The regime was never the question — the run is.
    #[test]
    fn competitor_caveat_refuses_a_canary_run_that_has_no_partials() {
        let caveat = competitor_scoring_caveat(
            134,
            0,
            199,
            ComparabilityGates {
                cross_comparable: false,
                publishable: true,
                stable: true,
            },
            None,
        );
        assert!(
            !caveat.contains("directly comparable"),
            "a canary run must not be called comparable: {caveat}"
        );
        assert!(caveat.contains("must NOT be quoted"), "{caveat}");
        assert!(caveat.contains("not cross-comparable"), "{caveat}");
        assert!(caveat.contains("`verdict` line above"), "{caveat}");
        // The verdict is rendered in full further up the report; beside the
        // table it is pointed at, not repeated.
        assert!(!caveat.contains("canary:"), "{caveat}");
    }

    /// Three gates, three different runs to do again, so the line names the
    /// ones that fired and no others.
    #[test]
    fn competitor_caveat_names_only_the_gate_that_failed() {
        let bar = competitor_scoring_caveat(
            134,
            0,
            199,
            ComparabilityGates {
                cross_comparable: true,
                publishable: false,
                stable: true,
            },
            None,
        );
        assert!(bar.contains("publication bar"), "{bar}");
        assert!(bar.contains("`PUBLICATION` line above"), "{bar}");
        assert!(!bar.contains("cross-comparable"), "{bar}");
        assert!(!bar.contains("tolerance"), "{bar}");

        let unstable = competitor_scoring_caveat(
            134,
            0,
            199,
            ComparabilityGates {
                cross_comparable: true,
                publishable: true,
                stable: false,
            },
            None,
        );
        assert!(
            unstable.contains("tolerance between repetitions"),
            "{unstable}"
        );
        assert!(unstable.contains("stability block"), "{unstable}");
        assert!(!unstable.contains("publication bar"), "{unstable}");
        assert!(!unstable.contains("cross-comparable"), "{unstable}");
    }

    /// A half credit is a defensive path now, not a dead one: the re-score
    /// arithmetic still has to print, and the run-level refusal stacks on top
    /// of it rather than replacing it.
    #[test]
    fn competitor_caveat_keeps_the_binary_re_score_on_a_canary_run() {
        let caveat = competitor_scoring_caveat(
            35,
            126,
            199,
            ComparabilityGates {
                cross_comparable: false,
                publishable: false,
                stable: false,
            },
            None,
        );
        assert!(caveat.contains("not apples-to-apples"), "{caveat}");
        assert!(caveat.contains("0.1759 (35/199)"), "{caveat}");
        assert!(caveat.contains("must NOT be quoted"), "{caveat}");
    }

    /// The comparable branch is the only one that invites the comparison, so
    /// it is the one that carries the question-sampling interval — ±0.063 on
    /// the measured LoCoMo runs, wider than the run-to-run spread, and the
    /// axis that decides whether the gap to a published row exists.
    #[test]
    fn competitor_caveat_bounds_a_comparable_figure_with_the_sampling_interval() {
        let caveat = competitor_scoring_caveat(
            134,
            0,
            199,
            clear(),
            Some(ConfidenceInterval {
                point: 0.6734,
                lower: 0.608,
                upper: 0.734,
                level: 0.95,
                resamples: 1000,
            }),
        );
        assert!(caveat.contains("directly comparable"), "{caveat}");
        assert!(caveat.contains("95% CI of ±0.0630"), "{caveat}");
        assert!(caveat.contains("[0.6080, 0.7340]"), "{caveat}");
        assert!(caveat.contains("not separated from our figure"), "{caveat}");
    }

    /// An ungraded run has no figure of ours at all, so the gates have nothing
    /// to refuse and must not manufacture a warning about a number that does
    /// not exist.
    #[test]
    fn competitor_caveat_says_there_is_nothing_to_compare_without_grading() {
        let caveat = competitor_scoring_caveat(
            0,
            0,
            0,
            ComparabilityGates {
                cross_comparable: false,
                publishable: false,
                stable: false,
            },
            None,
        );
        assert!(
            caveat.contains("nothing in this run was graded"),
            "{caveat}"
        );
        assert!(!caveat.contains("WARNING"), "{caveat}");
    }

    /// The gates come off the report, not off the scoring counts. A heuristic,
    /// read-scope, unrepeated, debug-built run is a canary whose task set
    /// nonetheless completed — exactly the reading the call site passes in.
    #[test]
    fn gates_read_the_protocol_off_the_report() {
        let mut meta = BenchmarkMeta::new("test", "Test", "", "heuristic", 0);
        meta.task_completeness.meets_publication_bar = true;
        let report = BenchmarkReport::build(
            meta,
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let gates = ComparabilityGates::of(&report);
        assert!(!gates.cross_comparable);
        assert!(gates.publishable);
        assert!(gates.stable);
    }

    /// `multi_hop 0.4324 (1/37)` was the bug: 1 correct out of 37 is
    /// 0.027, and the 30 partials that make up the rest were invisible.
    #[test]
    fn per_dimension_parenthetical_accounts_for_a_half_credit_score() {
        let block = per_dimension_block(&dimension("multi_hop", Some(16.0 / 37.0), 1, 30, 6));
        assert!(block.contains("0.4324"), "{block}");
        assert!(
            block.contains("16.0/37 points: 1 correct, 30 partial at 0.5, 6 incorrect"),
            "{block}"
        );
        assert!(!block.contains("(1/37)"), "{block}");
    }

    #[test]
    fn per_dimension_parenthetical_stays_a_fraction_without_partials() {
        let block = per_dimension_block(&dimension("single_hop", Some(0.8), 8, 0, 2));
        assert!(block.contains("8/10 correct, no partial credit"), "{block}");
    }

    #[test]
    fn per_dimension_block_is_absent_without_dimensions() {
        assert!(per_dimension_block(&HashMap::new()).is_empty());
    }

    #[test]
    fn per_dimension_marks_an_ungraded_dimension_as_not_covered() {
        let block = per_dimension_block(&dimension("other", None, 0, 0, 0));
        assert!(block.contains("not covered"), "{block}");
        assert!(block.contains("no graded questions"), "{block}");
        assert!(!block.contains("0.0000"), "{block}");
    }

    /// This is why NDCG 0.88 can sit beside recall@1 0.065: the two are
    /// not measured over the same queries.
    ///
    /// The population is stated once, because it is one population: the only
    /// exclusion `mean_ndcg_at_k` applies is "this query has no relevant
    /// item", which does not depend on k. The note used to print a separate
    /// `@10` count that was arithmetically incapable of differing.
    #[test]
    fn ndcg_note_names_the_contributing_population_once() {
        let note = ndcg_population_note(Some(0.8757), 13, 199);
        assert!(note.contains("only the 13 of 199 queries"), "{note}");
        assert!(note.contains("the same population at both cuts"), "{note}");
        assert!(note.contains("The other 186 are excluded, not"), "{note}");
        assert!(
            !note.contains("toward NDCG@10"),
            "a second count invites a comparison that cannot differ: {note}"
        );
    }

    #[test]
    fn ndcg_note_says_when_no_query_qualified() {
        let note = ndcg_population_note(None, 0, 199);
        assert!(note.contains("none of the 199 queries"), "{note}");
        assert!(note.contains("no NDCG figure to read"), "{note}");
    }

    /// `compute_retrieval_stats` nulls both NDCG figures when recall@10 is
    /// zero but leaves the counts alone, so the note has to explain an `n/a`
    /// rather than explain why a figure that is not printed reads high.
    #[test]
    fn ndcg_note_explains_a_withheld_figure_instead_of_a_high_one() {
        let note = ndcg_population_note(None, 13, 199);
        assert!(note.contains("NDCG is withheld"), "{note}");
        assert!(note.contains("within rank 10"), "{note}");
        assert!(
            !note.contains("can read high beside a low recall@1"),
            "there is no figure to read: {note}"
        );
    }

    #[test]
    fn ndcg_note_handles_an_empty_population() {
        assert!(ndcg_population_note(None, 0, 0).contains("no query was scored"));
    }

    #[test]
    fn run_start_renders_as_utc_beside_its_epoch() {
        let stamp = utc_timestamp(1_783_469_918_256_338_000);
        assert!(stamp.starts_with("2026-07-08T00:18:38Z"), "{stamp}");
        assert!(stamp.contains("1783469918256338000"), "{stamp}");
    }

    #[test]
    fn run_start_handles_the_epoch_boundary() {
        assert!(utc_timestamp(1_000_000_000).starts_with("1970-01-01T00:00:01Z"));
        assert!(utc_timestamp(951_782_400_000_000_000).starts_with("2000-02-29T00:00:00Z"));
    }

    /// Zero is the "clock unreadable" sentinel the meta block stores, not a
    /// 1970 run.
    #[test]
    fn unrecorded_run_start_is_not_printed_as_1970() {
        let stamp = utc_timestamp(0);
        assert!(stamp.contains("unavailable"), "{stamp}");
        assert!(!stamp.contains("1970"), "{stamp}");
    }

    /// The whole file, rendered once: a partial-credit run must carry the
    /// regime beside the headline, the arithmetic beside each dimension,
    /// the NDCG population beside the NDCG figures, the non-comparability
    /// warning above the competitor rows, and a readable run start.
    #[test]
    fn a_partial_credit_report_never_reads_as_binary() {
        use crate::bench::report::format::Reporter;
        use crate::bench::report::shape::CompetitorRow;
        use crate::bench::score::retrieval::RetrievalStats;

        let mut metrics = compute_full_metrics(&[], &[]);
        metrics.accuracy = Some(0.4925);
        metrics.total_questions = 199;
        metrics.graded_questions = 199;
        metrics.correct = 35;
        metrics.partial = 126;
        metrics.incorrect = 38;
        metrics
            .per_dimension
            .extend(dimension("multi_hop", Some(16.0 / 37.0), 1, 30, 6));
        metrics
            .per_dimension
            .extend(dimension("single_hop", Some(0.8), 8, 0, 2));
        metrics.retrieval = Some(RetrievalStats {
            recall_at_1: 0.0653,
            recall_at_5: 0.1055,
            recall_at_10: 0.1457,
            ndcg_at_5: Some(0.8757),
            ndcg_at_10: Some(0.8865),
            ndcg_at_5_count: 13,
            ndcg_at_10_count: 13,
            query_count: 199,
            mrr: 0.0912,
        });
        let meta = BenchmarkMeta::new("locomo", "LoCoMo", "", "llm:openai:gpt-4o-mini@v3", 199);
        let report = BenchmarkReport::build(
            meta,
            metrics,
            vec![CompetitorRow {
                system: "GPT-4 (full-context)".to_owned(),
                accuracy: 0.58,
                source: "Maharana et al., ACL 2024".to_owned(),
                note: "Full-context baseline.".to_owned(),
            }],
            Vec::new(),
            Vec::new(),
        );

        // The pid keeps two concurrent `cargo test` invocations from writing
        // the same path, as in `write_path_caveat_tests::render`.
        let out = std::env::temp_dir().join(format!(
            "brain-eval-text-reporter-partial-credit-{}.txt",
            std::process::id()
        ));
        super::TextReporter.write(&report, &out).expect("write");
        let text = std::fs::read_to_string(&out).expect("read back");
        let _ = std::fs::remove_file(&out);

        assert!(
            text.contains("scoring regime    : PARTIAL CREDIT"),
            "{text}"
        );
        assert!(text.contains("63.0 of the 98.0 scored points"), "{text}");
        assert!(
            text.contains("16.0/37 points: 1 correct, 30 partial at 0.5, 6 incorrect"),
            "{text}"
        );
        assert!(
            text.contains("NDCG@5    : 0.876 (13/199 queries)"),
            "{text}"
        );
        assert!(text.contains("only the 13 of 199 queries"), "{text}");
        assert!(
            text.contains("WARNING: not apples-to-apples"),
            "competitor block must not read as comparable: {text}"
        );
        // The run start is printed as UTC, not left to the artifact name.
        assert!(text.contains("run started : 20"), "{text}");
        assert!(text.contains("Z (unix nanos "), "{text}");
    }
}

#[cfg(test)]
mod write_path_caveat_tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::bench::report::format::Reporter;
    use crate::bench::report::run_report::{DrainBarrierStats, ExtractionHealth};
    use crate::bench::report::shape::BenchmarkMeta;
    use crate::bench::score::metrics::compute_full_metrics;

    /// The smallest report that renders: a read-only run with nothing to say
    /// about the write path, which each test then gives one fact to.
    fn sample_report() -> BenchmarkReport {
        let meta = BenchmarkMeta::new("locomo", "LoCoMo", "", "heuristic", 1);
        BenchmarkReport::build(
            meta,
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
    }

    /// `label` must be unique per test: these run in parallel in one process,
    /// so a shared path lets one test read another's output — which is how
    /// this helper first "proved" a flushed drain printed a DRAIN line.
    fn render(report: &BenchmarkReport, label: &str) -> String {
        let out = std::env::temp_dir().join(format!(
            "brain-eval-write-path-caveat-{}-{}.txt",
            std::process::id(),
            label
        ));
        super::TextReporter.write(report, &out).expect("write");
        let text = std::fs::read_to_string(&out).expect("read back");
        let _ = std::fs::remove_file(&out);
        text
    }

    /// An unsettled drain must reach the summary, because it is the one fact
    /// that turns an accuracy figure into a lower bound.
    ///
    /// Its counters must NOT read as this run's output. They are cumulative
    /// per-process Prometheus counters read absolutely: two archived runs of
    /// the same corpus report 5527 and 5315 extractor items — it went down,
    /// so those were separate server processes.
    #[test]
    fn an_unflushed_drain_warns_in_the_summary() {
        let mut report = sample_report();
        report.drain = Some(DrainBarrierStats {
            extractor_items_written: Some(5315),
            statement_rows_embedded: Some(369),
            flushed: false,
            verdict: Some(DrainVerdict::QueuesNotEmpty),
        });
        let text = render(&report, "unflushed");
        assert!(text.contains("DRAIN"), "{text}");
        assert!(text.contains("NOT proven settled"), "{text}");
        assert!(text.contains("floor, not a measurement"), "{text}");
        assert!(text.contains("cumulative per-process totals"), "{text}");
        assert!(
            !text.contains("(5315 extractor item(s) written"),
            "a server-lifetime total must not be printed as this run's count: {text}"
        );
        // The verdict names the laggard's stage, which is the difference
        // between a reader going to look at a queue and a reader guessing.
        assert!(
            text.contains("the write-path queues still held work"),
            "{text}"
        );
    }

    /// The six verdicts are six different things to go and fix, and the line
    /// has to carry which one — a reader handed only "not proven settled"
    /// goes looking at the extractor whatever actually happened.
    #[test]
    fn every_unsettled_verdict_names_itself_in_the_summary() {
        for (label, verdict) in [
            ("queues", DrainVerdict::QueuesNotEmpty),
            ("hype", DrainVerdict::HypeStillRefreshing),
            ("counters", DrainVerdict::CountersStillMoving),
            ("gauge", DrainVerdict::GaugeLost),
            ("unscraped", DrainVerdict::NeverScraped),
        ] {
            let mut report = sample_report();
            report.drain = Some(DrainBarrierStats {
                extractor_items_written: Some(5315),
                statement_rows_embedded: Some(369),
                flushed: false,
                verdict: Some(verdict),
            });
            let text = render(&report, label);
            assert!(
                text.contains(verdict.as_str()),
                "the DRAIN line must say {verdict:?}: {text}"
            );
        }
    }

    /// A metrics endpoint that never answered is not a slow extractor.
    ///
    /// Both arrive here as `flushed: false`, and the line used to read the
    /// same for either: "reads may have raced extraction ... a floor, not a
    /// measurement". That is a claim about the write path, and an
    /// unreachable endpoint supports no claim about it — the thing to go and
    /// fix is almost always the metrics address. The counters cannot settle
    /// it either: they are `None`, because nothing looked.
    #[test]
    fn a_never_scraped_drain_is_not_reported_as_a_racing_extractor() {
        let mut report = sample_report();
        report.drain = Some(DrainBarrierStats {
            extractor_items_written: None,
            statement_rows_embedded: None,
            flushed: false,
            verdict: Some(DrainVerdict::NeverScraped),
        });
        let text = render(&report, "never-scraped");
        assert!(
            text.contains("the metrics endpoint never answered a single scrape"),
            "{text}"
        );
        assert!(text.contains("NOT observed at all"), "{text}");
        assert!(
            !text.contains("floor, not a measurement"),
            "a wait that observed nothing cannot bound the figures below: {text}"
        );
        assert!(
            !text.contains("0 extractor item(s) written"),
            "an unscraped counter must not print as a count of zero: {text}"
        );
    }

    /// A drain recorded before the verdict existed. `reports/` holds such
    /// artifacts and a read-only run renders them, so the line has to admit
    /// the gap rather than pick one of the six causes.
    #[test]
    fn a_verdict_less_drain_says_so_instead_of_guessing() {
        let mut report = sample_report();
        report.drain = Some(DrainBarrierStats::default());
        let text = render(&report, "no-verdict");
        assert!(text.contains("records no reason"), "{text}");
        assert!(text.contains("No drain counter was observed"), "{text}");
        assert!(
            !text.contains("0 extractor item(s) written"),
            "an unscraped counter must not print as a count of zero: {text}"
        );
    }

    /// The publication bar is task completeness AND a settled write path. A
    /// run whose reads raced extraction was publishable — and directly
    /// comparable to a settled one — on task completeness alone.
    #[test]
    fn an_unflushed_drain_fails_the_publication_bar() {
        let mut report = sample_report();
        report.meta.task_completeness.meets_publication_bar = true;
        assert!(
            report.meets_publication_bar(),
            "a complete run with no drain recorded clears the bar"
        );
        report.drain = Some(DrainBarrierStats {
            extractor_items_written: Some(5315),
            statement_rows_embedded: Some(369),
            flushed: false,
            verdict: Some(DrainVerdict::QueuesNotEmpty),
        });
        assert!(!report.meets_publication_bar());
        let text = render(&report, "bar");
        assert!(text.contains("publication_bar=false"), "{text}");
        assert!(
            text.contains("the write path was never proven settled"),
            "the line must name which half of the bar failed: {text}"
        );
    }

    /// A settled drain is the expected case and earns no line.
    #[test]
    fn a_flushed_drain_is_silent() {
        let mut report = sample_report();
        report.drain = Some(DrainBarrierStats {
            extractor_items_written: Some(10),
            statement_rows_embedded: Some(10),
            flushed: true,
            verdict: Some(DrainVerdict::QueuesEmpty),
        });
        assert!(!render(&report, "flushed").contains("DRAIN"));
    }

    /// Dropped input caps recall before retrieval is reached, so it is
    /// reported even though it is not an error.
    ///
    /// The reasons matter more than the total: `dropped: 65` alone cannot
    /// distinguish a corpus the schema rejects from one a new normalisation
    /// rule prunes, and establishing which took a forensic reconstruction
    /// from the stored graph rows. The scrape had the labels all along.
    #[test]
    fn dropped_extraction_items_warn_in_the_summary() {
        let mut report = sample_report();
        report.extraction = Some(ExtractionHealth {
            tier_ran_pattern: 419,
            tier_ran_classifier: 419,
            tier_ran_llm: 419,
            tier_failed: 0,
            dropped: 65,
            dropped_by_reason: [
                ("clause_object".to_owned(), 32),
                ("subject_unresolved".to_owned(), 33),
            ]
            .into_iter()
            .collect(),
            entities: 179,
            statements: 370,
            relations: 126,
        });
        let text = render(&report, "dropped");
        assert!(text.contains("EXTRACTION"), "{text}");
        assert!(text.contains("65 item(s) dropped"), "{text}");
        assert!(text.contains("clause_object 32"), "{text}");
        assert!(text.contains("subject_unresolved 33"), "{text}");
        assert!(
            text.contains("a subset of the dropped total"),
            "the reasons cover only the apply pass, so they need not sum to \
             `dropped`: {text}"
        );
    }

    /// A clean extraction earns no line either.
    #[test]
    fn clean_extraction_is_silent() {
        let mut report = sample_report();
        report.extraction = Some(ExtractionHealth {
            tier_ran_pattern: 419,
            tier_ran_classifier: 419,
            tier_ran_llm: 419,
            tier_failed: 0,
            dropped: 0,
            dropped_by_reason: BTreeMap::new(),
            entities: 179,
            statements: 370,
            relations: 126,
        });
        assert!(!render(&report, "clean").contains("EXTRACTION"));
    }

    /// A read-only run has neither value, and must not grow a caveat it
    /// cannot support.
    #[test]
    fn absent_write_path_evidence_prints_nothing() {
        let report = sample_report();
        let text = render(&report, "absent");
        assert!(!text.contains("DRAIN"), "{text}");
        assert!(!text.contains("EXTRACTION"), "{text}");
    }
}
