//! What a run writes to the terminal when it ends: the headline metrics.

use crate::bench::report::BenchmarkReport;
use crate::bench::score::metrics::EvalMetrics;

/// Print a finished report's benchmark name and headline metrics.
pub fn print_summary(report: &BenchmarkReport) {
    println!("=== {} ===", report.meta.benchmark_name);
    print_metrics(&report.metrics);
}

/// Render the headline metrics, the answer-shape breakdown (one memory
/// vs a set vs honest abstention — how the router actually behaves), and
/// the committed-answer precision (the hard invariant: never confidently
/// wrong).
pub fn print_metrics(m: &EvalMetrics) {
    let format_accuracy = |value: Option<f64>, precision: usize| {
        value.map_or_else(
            || "unavailable".to_owned(),
            |value| format!("{value:.precision$}"),
        )
    };
    println!("questions : {}", m.total_questions);
    println!(
        "accuracy  : {}   ({}/{}/{} correct/partial/incorrect)",
        format_accuracy(m.accuracy, 4),
        m.correct,
        m.partial,
        m.incorrect
    );
    let s = &m.answer_shape;
    println!(
        "shape     : single {} (acc {}) | many {} (acc {}) | abstained {} (acc {}) | errored {}",
        s.single,
        format_accuracy(s.single_accuracy, 3),
        s.many,
        format_accuracy(s.many_accuracy, 3),
        s.abstained,
        format_accuracy(s.abstained_accuracy, 3),
        s.errored,
    );
    println!(
        "precision : {}   ({} committed answers; fraction never scored incorrect)",
        s.committed_precision
            .map_or_else(|| "unavailable".to_owned(), |value| format!("{value:.4}")),
        s.committed
    );
    // Headline retrieval metric: did Brain surface the supporting context?
    // (LLM-judged, semantic — see Kamalloo 2023 / NoLiMa.)
    if let Some(c) = &m.context_recall {
        println!(
            "ctx-recall: {:.4}   ({}/{} answer-supporting; LLM-judged headline)",
            c.supported_rate, c.n_supported, c.n_judged
        );
    } else {
        println!("ctx-recall: n/a    (no LLM judge configured — run with --features live-llm)");
    }
    // Substring recall@k is a DEPRECATED diagnostic kept only to contrast
    // with ctx-recall; it rewards lexical overlap, not retrieval.
    if let Some(r) = &m.retrieval {
        println!(
            "recall@k  : @1 {:.4}   @5 {:.4}   @10 {:.4}   (DEPRECATED substring diagnostic)",
            r.recall_at_1, r.recall_at_5, r.recall_at_10
        );
        // MRR is rank-based rather than lexical, so it stays informative
        // where the recall@k line above has already saturated.
        println!("mrr       : {:.4}", r.mrr);
    }
    println!(
        "latency   : write p50/p95 {}/{}    read p50/p95 {}/{}",
        m.latency
            .write_p50_ms
            .map_or_else(|| "unavailable".to_owned(), |v| format!("{v} ms")),
        m.latency
            .write_p95_ms
            .map_or_else(|| "unavailable".to_owned(), |v| format!("{v} ms")),
        m.latency
            .read_p50_ms
            .map_or_else(|| "unavailable".to_owned(), |v| format!("{v} ms")),
        m.latency
            .read_p95_ms
            .map_or_else(|| "unavailable".to_owned(), |v| format!("{v} ms")),
    );
}
