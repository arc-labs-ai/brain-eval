//! The headline summary: accuracy and its scoring regime, stability spreads,
//! latency, write quality, answer shape, and the token ledgers.

use std::io::Write;

use super::values::{accuracy, latency, rate, spread_line};
use crate::report::format::honesty::ScoringRegime;
use crate::report::shape::BenchmarkReport;
use crate::report::stability::{stability_scope_note, UNGATED_FIGURES};

/// The floor on the stability block's label column.
///
/// At this width a figure's colon lands in the column the block's own
/// hand-padded lines use — `accuracy`, `scoring regime` and
/// `ingestion errors` all print theirs there. A label wider than the floor
/// raises the column for every line in the block, not for its own line alone.
const STABILITY_LABEL_FLOOR: usize = 18;

pub fn summary_block(f: &mut impl Write, report: &BenchmarkReport) -> std::io::Result<()> {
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
            ScoringRegime::of(
                m.correct,
                m.partial,
                m.graded_questions,
                &report.meta.judge_type
            )
            .statement()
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
        // The other axis of uncertainty on the accuracy printed above, and on
        // the LoCoMo corpus the wider of the two: it bounds which QUESTIONS
        // were asked rather than which repetition was quoted. The two add, and
        // a reader setting the headline against a published baseline needs
        // both. This is the report's only rendering of it — the competitor
        // caveat points here rather than restating the numbers.
        if let Some(ci) = stability.accuracy_sampling_ci {
            writeln!(
                f,
                "  question sampling: accuracy {:.4}, {:.0}% CI ±{:.4} ([{:.4}, {:.4}], {} resamples) — bounds which QUESTIONS were asked, not which repetition; repeating the run does not shrink it",
                ci.point,
                ci.level * 100.0,
                ci.half_width(),
                ci.lower,
                ci.upper,
                ci.resamples
            )?;
        }
        // Which of the figures below is the one the benchmark asks to be
        // judged on, and what that figure's spread supports. The retrieval
        // block names the METRIC; without this line a reader quoting the
        // headline cannot tell which of these spreads bounds it, or whether it
        // is bounded at all.
        match stability
            .signal_figure
            .as_deref()
            .and_then(|key| stability.headline.get(key).map(|metric| (key, metric)))
        {
            Some((key, metric)) => writeln!(
                f,
                "  signal figure: {key} bounds the declared signal metric ({}) — {}",
                report.meta.signal_metric.label(),
                metric.spread_statement()
            )?,
            None => writeln!(
                f,
                "  signal figure: NO SPREAD — the declared signal metric ({}) is not among the bounded figures below",
                report.meta.signal_metric.label()
            )?,
        }
        // Every published figure carries a spread or the reason it has none,
        // or a figure with neither reads as the steadier number. The
        // per-capability axes and the dimension tags are named beside their own
        // tables, and the families in `UNGATED_FIGURES` are named by the scope
        // note above. A dimension the published run has no row for stays here,
        // because there is no row for it to sit beside.
        let prints_unbounded = |figure: &str| {
            !figure.starts_with("per_capability.")
                && !report.metrics.per_dimension.contains_key(figure)
                && !UNGATED_FIGURES.iter().any(|(family, _)| *family == figure)
        };
        // A dimension the published run has no row for. The gate keys over
        // the UNION of the repetitions' tags, so a tag only a later
        // repetition produced carries a spread with no row of the
        // per-dimension table to sit beneath — and `is_unstable` counts it,
        // so it can refuse the run from a place no reader can see.
        let prints_dimension = |tag: &str| !report.metrics.per_dimension.contains_key(tag);
        // The label column is measured over every label this block prints in
        // it, floored at `STABILITY_LABEL_FLOOR`: `committed_precision` is 19
        // characters, so at a declared 18 that one figure's line sat a column
        // right of every figure beside it.
        let width = stability
            .headline
            .keys()
            .map(String::as_str)
            .chain(
                stability
                    .unbounded
                    .keys()
                    .map(String::as_str)
                    .filter(|figure| prints_unbounded(figure)),
            )
            .chain(
                stability
                    .per_dimension
                    .keys()
                    .map(String::as_str)
                    .filter(|tag| prints_dimension(tag)),
            )
            .map(|label| label.chars().count())
            .chain(std::iter::once(STABILITY_LABEL_FLOOR))
            .max()
            .unwrap_or(STABILITY_LABEL_FLOOR);
        for (name, metric) in &stability.headline {
            writeln!(f, "{}", spread_line(name, stability.scope, metric, width))?;
        }
        for (figure, reason) in &stability.unbounded {
            if !prints_unbounded(figure) {
                continue;
            }
            writeln!(f, "  {figure:<width$}: NO SPREAD — {reason}")?;
        }
        for (tag, metric) in &stability.per_dimension {
            if !prints_dimension(tag) {
                continue;
            }
            writeln!(f, "{}", spread_line(tag, stability.scope, metric, width))?;
        }
    }
    writeln!(
        f,
        "ingestion errors    : {}    retrieval errors : {}",
        m.ingestion_errors, m.retrieval_errors
    )?;
    writeln!(
        f,
        "degraded recalls    : {}",
        crate::report::format::degraded::per_arm(report)
    )?;
    writeln!(f)?;
    Ok(())
}

pub fn latency_block(f: &mut impl Write, report: &BenchmarkReport) -> std::io::Result<()> {
    let m = &report.metrics;
    writeln!(f, "Latency (ms)")?;
    writeln!(
        f,
        "  write ack    : p50 {}  p95 {}  mean {}  ({} writes, ENCODE to acknowledgement)",
        latency(m.latency.write_ack_p50_ms),
        latency(m.latency.write_ack_p95_ms),
        latency(m.latency.write_ack_mean_ms),
        m.latency.write_ack_count
    )?;
    writeln!(
        f,
        "  write settle : p50 {}  p95 {}  mean {}  ({} writes, ENCODE to observed settlement)",
        latency(m.latency.write_settle_p50_ms),
        latency(m.latency.write_settle_p95_ms),
        latency(m.latency.write_settle_mean_ms),
        m.latency.write_settle_count
    )?;
    writeln!(
        f,
        "  read         : p50 {}  p95 {}  mean {}",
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
        "answer shape       : single {} (acc {})  many {} (acc {})  passages {} (acc {})  abstained {} (acc {})",
        m.answer_shape.single,
        accuracy(m.answer_shape.single_accuracy),
        m.answer_shape.many,
        accuracy(m.answer_shape.many_accuracy),
        m.answer_shape.passages,
        accuracy(m.answer_shape.passages_accuracy),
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
        writeln!(
            f,
            "Write stage latency (encode trace and lifecycle journal, µs)"
        )?;
        writeln!(
            f,
            "-----------------------------------------------------------"
        )?;
        for stage in &report.write_stage_latency {
            write!(
                f,
                "  {:<20} p50 {:>8}  p95 {:>8}  failures {:>4}  timeouts {:>4}",
                stage.stage, stage.p50_us, stage.p95_us, stage.failure_count, stage.timeout_count
            )?;
            match stage.items {
                Some(items) => writeln!(f, "  items {items}")?,
                None => writeln!(f)?,
            }
        }
    }
    Ok(())
}

pub fn tokens_block(f: &mut impl Write, report: &BenchmarkReport) -> std::io::Result<()> {
    let m = &report.metrics;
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
    Ok(())
}
