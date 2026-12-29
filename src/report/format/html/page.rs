//! The summary page body: header, headline cards and every summary section in page order.

use std::fmt::Write as _;

use super::capability::capability_section;
use super::cells::{
    answer_kind_label, latency, meta_item, pct_bar, pct_bar_opt, rate, stat_card, verdict_class,
};
use super::integrity::{competitor_caveat, refusal, run_integrity};
use super::spread::{dimension_stability_row, stability_section};
use super::style::STYLE;
use crate::bench::score::metrics::DimensionMetrics;
use crate::report::format::honesty::{Blocker, ScoringRegime};
use crate::report::format::{degraded, esc, format_judge_temperature};
use crate::report::shape::BenchmarkReport;

/// The page from `<!doctype>` through the last summary section, in page order.
pub fn render_prefix(report: &BenchmarkReport) -> String {
    let mut h = String::with_capacity(16 * 1024);
    document_head(&mut h, report);
    page_header(&mut h, report);
    h.push_str("<main class=\"wrap\">");
    run_integrity(&mut h, report);
    if let Some(stability) = &report.stability {
        stability_section(&mut h, report, stability);
    }
    let unquotable = headline_cards(&mut h, report);
    latency_and_tokens(&mut h, report);
    stage_latency(&mut h, report);
    retrieval_quality(&mut h, report);
    capability_section(&mut h, report);
    per_dimension(&mut h, report);
    per_category(&mut h, report);
    competitors(&mut h, report, unquotable);
    question_ledger(&mut h, report);
    h
}

/// `<head>` with the page title and the stylesheet, and the opening `<body>`.
fn document_head(h: &mut String, report: &BenchmarkReport) {
    let meta = &report.meta;
    h.push_str("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">");
    h.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">");
    let _ = write!(
        h,
        "<title>Brain eval — {}</title>",
        esc(&meta.benchmark_name)
    );
    h.push_str(STYLE);
    h.push_str("</head><body>");
}

/// The header: benchmark name, source, judge and build provenance.
fn page_header(h: &mut String, report: &BenchmarkReport) {
    let meta = &report.meta;
    h.push_str("<header class=\"hdr\"><div class=\"hdr-in\">");
    let _ = write!(
        h,
        "<div class=\"eyebrow\">Brain evaluation</div><h1>{}</h1>",
        esc(&meta.benchmark_name)
    );
    h.push_str("<div class=\"meta-grid\">");
    meta_item(h, "benchmark id", &esc(&meta.benchmark_id));
    if meta.benchmark_url.is_empty() {
        meta_item(h, "source", "—");
    } else {
        meta_item(
            h,
            "source",
            &format!(
                "<a href=\"{u}\" rel=\"noreferrer noopener\">{u}</a>",
                u = esc(&meta.benchmark_url)
            ),
        );
    }
    meta_item(h, "judge", &esc(&meta.judge_type));
    meta_item(h, "signal metric", &esc(meta.signal_metric.label()));
    meta_item(
        h,
        "judge prompt",
        &esc(&format!(
            "{} ({}…, temp {})",
            meta.judge_prompt_version,
            &meta.judge_prompt_sha256[..meta.judge_prompt_sha256.len().min(12)],
            format_judge_temperature(meta.judge_temperature)
        )),
    );
    meta_item(h, "instances", &meta.instance_count.to_string());
    meta_item(h, "server build", &esc(&meta.server_version));
    meta_item(h, "brain-eval version", &esc(&meta.brain_eval_version));
    meta_item(h, "run (unix ns)", &meta.run_started_unix_nanos.to_string());
    h.push_str("</div></div></header>");
}

/// The headline stat cards and the scoring-regime statement under them.
/// Returns whether the accuracy figure must not be quoted.
fn headline_cards(h: &mut String, report: &BenchmarkReport) -> bool {
    let m = &report.metrics;
    let regime = ScoringRegime::of(
        m.correct,
        m.partial,
        m.graded_questions,
        &report.meta.judge_type,
    );
    // The accuracy card is the number that gets screenshotted, so the refusal
    // belongs on the card and not only in the block that explains it.
    let unquotable =
        m.graded_questions > 0 && (regime.refuses() || !Blocker::of(report).is_empty());
    h.push_str("<section class=\"cards\">");
    stat_card(
        h,
        "accuracy",
        &m.accuracy.map_or_else(
            || "not covered".to_owned(),
            |value| format!("{:.1}%", value * 100.0),
        ),
        &format!(
            "{}/{} graded correct · {} partial · {} incorrect · {} total questions",
            m.correct, m.graded_questions, m.partial, m.incorrect, m.total_questions
        ),
        "accent",
        if unquotable {
            "<div class=\"card-badge\"><span class=\"chip b-none\">DO NOT QUOTE</span></div>"
        } else {
            ""
        },
    );
    match &m.context_recall {
        Some(c) => stat_card(
            h,
            "context recall",
            &format!("{:.1}%", c.supported_rate * 100.0),
            &format!(
                "{}/{} answer-supporting (LLM-judged)",
                c.n_supported, c.n_judged
            ),
            "ok",
            "",
        ),
        None => stat_card(
            h,
            "context recall",
            "n/a",
            "no LLM judge (run with --features live-llm)",
            "muted",
            "",
        ),
    }
    let err_tone = if m.ingestion_errors + m.retrieval_errors == 0 {
        "ok"
    } else {
        "bad"
    };
    stat_card(
        h,
        "errors",
        &(m.ingestion_errors + m.retrieval_errors).to_string(),
        &format!(
            "{} ingestion · {} retrieval",
            m.ingestion_errors, m.retrieval_errors
        ),
        err_tone,
        "",
    );
    stat_card(
        h,
        "read latency p50",
        &latency(m.latency.read_p50_ms),
        &format!(
            "p95 {} · write ack p50 {}",
            latency(m.latency.read_p95_ms),
            latency(m.latency.write_ack_p50_ms)
        ),
        "muted",
        "",
    );
    h.push_str("</section>");
    // What the mean score above actually is. A mean over 1.0 / 0.5 / 0.0 is
    // not the binary rate a leaderboard publishes, and the heuristic judge is
    // binary without being the same grader.
    if regime.refuses() {
        refusal(h, "scoring", &esc(&regime.statement()));
    } else {
        let _ = write!(
            h,
            "<p class=\"note\">scoring regime: {}</p>",
            esc(&regime.statement())
        );
    }
    let _ = write!(
        h,
        "<p class=\"note\">degraded recalls (answered without part of the read pipeline): {}</p>",
        esc(&degraded::per_arm(report))
    );
    unquotable
}

/// Write and read latency percentiles, write quality, answer shape and tokens.
fn latency_and_tokens(h: &mut String, report: &BenchmarkReport) {
    let m = &report.metrics;
    h.push_str("<section class=\"panel\"><h2>Latency &amp; tokens</h2><div class=\"tbl-wrap\"><table class=\"kv\">");
    h.push_str("<thead><tr><th></th><th>p50</th><th>p95</th><th>mean</th></tr></thead><tbody>");
    let _ = write!(
        h,
        "<tr><th>write ack (ms, {} writes)</th><td>{}</td><td>{}</td><td>{}</td></tr>",
        m.latency.write_ack_count,
        latency(m.latency.write_ack_p50_ms),
        latency(m.latency.write_ack_p95_ms),
        latency(m.latency.write_ack_mean_ms)
    );
    let _ = write!(
        h,
        "<tr><th>write settle (ms, {} writes)</th><td>{}</td><td>{}</td><td>{}</td></tr>",
        m.latency.write_settle_count,
        latency(m.latency.write_settle_p50_ms),
        latency(m.latency.write_settle_p95_ms),
        latency(m.latency.write_settle_mean_ms)
    );
    let _ = write!(
        h,
        "<tr><th>read (ms)</th><td>{}</td><td>{}</td><td>{}</td></tr>",
        latency(m.latency.read_p50_ms),
        latency(m.latency.read_p95_ms),
        latency(m.latency.read_mean_ms)
    );
    h.push_str("</tbody></table>");
    // A `<p>` inside `<tbody>` is foster-parented out of the table by every
    // browser, which renders these two notes ABOVE the figures they annotate.
    let _ = write!(h, "<p class=\"note\">write quality — store rate {} · dedup rate {} · committed precision {} </p>",
        rate(m.write_quality.store_rate), rate(m.write_quality.dedup_rate), rate(m.answer_shape.committed_precision));
    let _ = write!(h, "<p class=\"note\">answer shape — single {} (acc {}) · many {} (acc {}) · passages {} (acc {}) · abstained {} (acc {})</p>",
        m.answer_shape.single, rate(m.answer_shape.single_accuracy),
        m.answer_shape.many, rate(m.answer_shape.many_accuracy),
        m.answer_shape.passages, rate(m.answer_shape.passages_accuracy),
        m.answer_shape.abstained, rate(m.answer_shape.abstained_accuracy));
    let _ = write!(
        h,
        "<p class=\"note\">tokens — write avg {:.1} · read avg {:.1} · total {}</p>",
        m.tokens.write_avg, m.tokens.read_avg, m.tokens.grand_total
    );
    h.push_str("</div></section>");
}

/// Per-stage write latency from the encode trace and the lifecycle journal,
/// when recorded.
fn stage_latency(h: &mut String, report: &BenchmarkReport) {
    if !report.write_stage_latency.is_empty() {
        h.push_str("<section class=\"panel\"><h2>Write stage latency <span class=\"note\">(encode trace and lifecycle journal, µs)</span></h2><div class=\"tbl-wrap\"><table class=\"kv\"><thead><tr><th>stage</th><th>p50</th><th>p95</th><th>failures</th><th>timeouts</th><th>items</th></tr></thead><tbody>");
        for stage in &report.write_stage_latency {
            let _ = write!(
                h,
                "<tr><th>{}</th><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
                stage.stage,
                stage.p50_us,
                stage.p95_us,
                stage.failure_count,
                stage.timeout_count,
                stage
                    .items
                    .map_or_else(|| "—".to_owned(), |items| items.to_string())
            );
        }
        h.push_str("</tbody></table></div></section>");
    }
}

/// The signal metric and the retrieval diagnostics.
fn retrieval_quality(h: &mut String, report: &BenchmarkReport) {
    let m = &report.metrics;
    let meta = &report.meta;
    let _ = write!(
        h,
        "<section class=\"panel\"><h2>Retrieval quality</h2><p class=\"note\">Signal metric: <b>{}</b></p>",
        esc(meta.signal_metric.label())
    );
    if let Some(r) = &m.retrieval {
        h.push_str(
            "<div class=\"tbl-wrap\"><table class=\"kv\"><thead><tr>\
            <th>retrieval rank</th><th>value</th></tr></thead><tbody>",
        );
        for (label, v) in [
            ("ndcg@5", r.ndcg_at_5),
            ("ndcg@10", r.ndcg_at_10),
            ("mrr", Some(r.mrr)),
        ] {
            let cell = v.map_or_else(|| "n/a".to_owned(), pct_bar);
            let _ = write!(h, "<tr><th>{label}</th><td>{cell}</td></tr>");
        }
        h.push_str("</tbody></table>");
        let _ = write!(
            h,
            "<p class=\"note\">NDCG sample: @5 {}/{} queries · @10 {}/{} queries · \
             ranked by cited evidence turns {}/{}, the rest by gold string</p>",
            r.ndcg_at_5_count,
            r.query_count,
            r.ndcg_at_10_count,
            r.query_count,
            r.evidence_query_count,
            r.query_count
        );
        h.push_str("</div>");
    } else {
        h.push_str("<p class=\"note\">no retrieval ranking recorded.</p>");
    }
    h.push_str("</section>");
}

/// Accuracy per question dimension, with its stability row.
fn per_dimension(h: &mut String, report: &BenchmarkReport) {
    let m = &report.metrics;
    if !m.per_dimension.is_empty() {
        h.push_str("<section class=\"panel\"><h2>Per-dimension accuracy</h2><div class=\"tbl-wrap\"><table><thead><tr><th>dimension</th><th>accuracy</th><th>n</th></tr></thead><tbody>");
        let mut entries: Vec<(&String, &DimensionMetrics)> = m.per_dimension.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        for (tag, d) in entries {
            let _ = write!(
                h,
                "<tr><th>{}</th><td>{}</td><td class=\"num\">{}/{}</td></tr>",
                esc(tag),
                pct_bar_opt(d.accuracy),
                d.correct,
                d.graded_count
            );
            dimension_stability_row(h, report.stability.as_ref(), tag);
        }
        h.push_str("</tbody></table></div></section>");
    }
}

/// Accuracy per dataset category, and the questions no category accounts for.
fn per_category(h: &mut String, report: &BenchmarkReport) {
    if let Some(categories) = &report.per_category {
        h.push_str("<section class=\"panel\"><h2>Per-category accuracy</h2><div class=\"tbl-wrap\"><table><thead><tr><th>category</th><th>accuracy</th><th>questions</th><th>graded</th></tr></thead><tbody>");
        for category in categories {
            let label = format!(
                "{}  {}",
                category.category.as_deref().unwrap_or("untagged"),
                category.meaning
            );
            if category.graded_count == 0 {
                let _ = write!(
                    h,
                    "<tr><th>{}</th><td>not covered</td><td class=\"num\">{}</td><td class=\"num\">{}</td></tr>",
                    esc(&label),
                    category.count,
                    category.graded_count
                );
            } else {
                let _ = write!(
                    h,
                    "<tr><th>{}</th><td>{}</td><td class=\"num\">{}</td><td class=\"num\">{}</td></tr>",
                    esc(&label),
                    pct_bar(category.accuracy.expect("graded category has accuracy")),
                    category.count,
                    category.graded_count
                );
            }
        }
        h.push_str("</tbody></table></div>");
        // The questions the dataset gave no category. They are a row of the
        // table like any other, but the dataset's own categories do not
        // account for them, so the count is stated beneath the rows for a
        // reader reconciling the table against the headline denominator.
        if report.uncategorized_count > 0 {
            let _ = write!(
                h,
                "<p class=\"note\">untagged: {} question(s) carry no dataset category — the <code>untagged</code> row above — so the dataset's own categories do not account for the whole run.</p>",
                report.uncategorized_count
            );
        }
        h.push_str("<p class=\"note\">Protocol: LoCoMo accuracy uses all 5 categories, including adversarial category 5; excluding it can inflate scores by about 25 points.");
        h.push_str("</p></section>");
    }
}

/// This run beside published competitor figures, carrying the quoting refusal.
fn competitors(h: &mut String, report: &BenchmarkReport, unquotable: bool) {
    let m = &report.metrics;
    if !report.competitors.is_empty() {
        h.push_str("<section class=\"panel\"><h2>Competitor comparison</h2>");
        competitor_caveat(h, report);
        h.push_str("<div class=\"tbl-wrap\"><table><thead><tr><th>system</th><th>accuracy</th><th>source</th><th>note</th></tr></thead><tbody>");
        // Brain's own row first, highlighted — and carrying the refusal, because
        // the highlight is what invites the comparison the caveat above refuses.
        let _ = write!(
            h,
            "<tr class=\"self-row\"><th>Brain (this run){}</th><td>{}</td><td>—</td><td>—</td></tr>",
            if unquotable {
                " <span class=\"chip b-none\">DO NOT QUOTE</span>"
            } else {
                ""
            },
            pct_bar_opt(m.accuracy)
        );
        for c in &report.competitors {
            let _ = write!(
                h,
                "<tr><th>{}</th><td>{}</td><td>{}</td><td class=\"note-cell\">{}</td></tr>",
                esc(&c.system),
                pct_bar(c.accuracy),
                esc(&c.source),
                esc(&c.note)
            );
        }
        h.push_str("</tbody></table></div>");
        let _ = write!(
            h,
            "<p class=\"note\">limit: {}</p>",
            esc(&report.comparability.leaderboard_limit)
        );
        h.push_str("</section>");
    }
}

/// One row per question: verdict, answer and judge reasoning.
fn question_ledger(h: &mut String, report: &BenchmarkReport) {
    if !report.per_question.is_empty() {
        let _ = write!(
            h,
            "<section class=\"panel\"><h2>Per-question ledger <span class=\"count\">({})</span></h2>",
            report.per_question.len()
        );
        h.push_str(
            "<div class=\"tbl-wrap\"><table class=\"ledger\"><thead><tr>\
            <th>#</th><th>type</th><th>verdict</th><th>shape</th><th>question</th>\
            <th>ground truth</th><th>system answer</th><th>judge reasoning</th><th>ret</th>\
            </tr></thead><tbody>",
        );
        for (i, q) in report.per_question.iter().enumerate() {
            let (vclass, vlabel) = verdict_class(q.verdict);
            let _ = write!(
                h,
                "<tr class=\"{vclass}\"><td class=\"num\">{}</td><td>{}</td>\
                 <td><span class=\"chip {vclass}\">{vlabel}</span></td>\
                 <td>{}</td><td class=\"q\">{}</td><td class=\"gt\">{}</td>\
                 <td class=\"ans\">{}</td><td class=\"rz\">{}</td><td class=\"num\">{}</td></tr>",
                i + 1,
                esc(&format!("{:?}", q.question_type)),
                answer_kind_label(q.answer_kind),
                esc(&q.question),
                esc(&q.ground_truth),
                esc(&q.system_answer),
                esc(&q.judge_reasoning),
                q.memories_retrieved,
            );
        }
        h.push_str("</tbody></table></div></section>");
    }
}
