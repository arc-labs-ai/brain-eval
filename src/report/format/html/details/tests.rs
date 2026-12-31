use std::io::{self, BufWriter, Write};

use super::markup::HtmlEscapingWriter;
use super::write;
use crate::bench::score::metrics::{
    compute_full_metrics, ConversationWriteCounts, WriteQualityMetrics,
};
use crate::report::format::html::{write_complete_page, HtmlReporter, REPORT_CLOSE, REPORT_FOOTER};
use crate::report::run_report::RunReport;
use crate::report::shape::{BenchmarkMeta, BenchmarkReport};

fn report() -> RunReport {
    let metrics = compute_full_metrics(&[], &[]);
    let mut fixture: serde_json::Value = serde_json::from_str(
        r#"{
                "schema_version": 2,
                "run": {
                    "benchmark_id": "audit-fixture",
                    "benchmark_name": "Audit <script>alert(1)</script>",
                    "benchmark_url": "",
                    "instance_count": 1,
                    "endpoint": "127.0.0.1:9090",
                    "namespace": "audit-space",
                    "max_results": 10,
                    "mode": "ingest",
                    "judge_type": "heuristic",
                    "judge_model": "heuristic",
                    "judge_prompt_version": "v1",
                    "judge_prompt_sha256": "abc",
                    "judge_temperature": 0.0,
                    "judge_heuristic_fallbacks": 0,
                    "run_started_unix_nanos": 10,
                    "run_finished_unix_nanos": 20
                },
            "write": {
                    "summary": {},
                    "conversations": [],
                    "extraction": null,
                    "drain": null,
                    "stage_latency": []
                },
                "read": {
                    "per_question": [{
                        "question_id": "q-1",
                        "question_type": "single_hop",
                        "dataset_category": null,
                        "question": "Where is Alice?",
                        "ground_truth": "Paris",
                        "system_answer": "Paris",
                        "answer_kind": "single",
                        "verdict": "correct",
                        "score": 1.0,
                        "write_latency_ms": 2,
                        "read_latency_ms": 3,
                        "tokens_write": 0,
                        "tokens_read": 0,
                        "synth_tokens": null,
                        "memories_retrieved": 1,
                        "retrieved_memory_contents": ["Alice lives in Paris"],
                        "judge_reasoning": "The answer matches.",
                        "context_supported": true,
                        "context_support_reasoning": "The memory supports the answer.",
                        "ingestion_failed": false,
                        "retrieval_failed": false,
                        "write_attempted": 1,
                        "write_stored": 1,
                        "write_deduplicated": 0,
                        "retrieved": [{
                            "memory_id": "42",
                            "text": "Alice lives in Paris",
                            "ingested_at": 1,
                            "similarity_score": 0.91,
                            "fused_score": 0.88,
                            "rerank_score": null,
                            "confidence": 0.8,
                            "contributing_retrievers": ["semantic"],
                            "graph": null,
                            "exchange": []
                        }],
                        "reader_context_tokens": 0,
                        "fail_stage": null,
                        "plan_trace": null
                    }],
                    "reader_context_tokens_sum": 0,
                    "reader_context_tokens_mean": 0.0,
                    "failure_attribution": {
                        "fail_retrieval": 0,
                        "fail_answer_drop": 0,
                        "fail_abstention": 0,
                        "fail_unattributed": 0
                    }
                },
                "competitors": []
            }"#,
    )
    .expect("JSON fixture");
    fixture["metrics"] = serde_json::to_value(metrics).expect("metrics fixture");
    let run = &mut fixture["run"];
    run["full_instance_count"] = serde_json::Value::Null;
    run["max_questions"] = serde_json::Value::Null;
    run["question_types"] = serde_json::Value::Null;
    run["retrieval_only"] = serde_json::json!(false);
    run["server_version"] = serde_json::json!("fixture-build");
    run["brain_eval_version"] = serde_json::json!("0.0.0");
    run["build_profile"] = serde_json::json!("debug");
    run["concurrency"] = serde_json::json!(1);
    run["top_k"] = serde_json::json!(10);
    run["repetitions"] = serde_json::json!(1);
    run["dataset_bundles"] = serde_json::json!([]);
    let defaults = BenchmarkMeta::new("audit-fixture", "Audit", "", "heuristic", 1);
    for (field, value) in [
        ("ingest_wait", serde_json::to_value(defaults.ingest_wait)),
        ("repeat_scope", serde_json::to_value(defaults.repeat_scope)),
        (
            "question_counts",
            serde_json::to_value(&defaults.question_counts),
        ),
        (
            "pipeline_code",
            serde_json::to_value(&defaults.pipeline_code),
        ),
        (
            "context_budget",
            serde_json::to_value(&defaults.context_budget),
        ),
        (
            "contract_errors",
            serde_json::to_value(&defaults.contract_errors),
        ),
        (
            "task_completeness",
            serde_json::to_value(&defaults.task_completeness),
        ),
    ] {
        run[field] = value.expect("run fixture field");
    }
    fixture["write"]["summary"] =
        serde_json::to_value(WriteQualityMetrics::default()).expect("write summary fixture");
    serde_json::from_value(fixture).expect("fixture report")
}

fn captured_report() -> RunReport {
    let mut value = serde_json::to_value(report()).expect("base fixture");
    value["run"]["benchmark_url"] = serde_json::json!("https://example.test/benchmark");
    value["run"]["dataset_bundles"] = serde_json::json!([{
        "path": "dataset <img src=x onerror=alert(1)>",
        "size_bytes": 8,
        "sha256": "abc123"
    }]);
    value["read"]["per_question"][0]["question"] =
        serde_json::json!("Where is <script>alert(1)</script>? https://evil.test");
    value["read"]["per_question"][0]["ground_truth"] = serde_json::json!("<b>Paris</b> & 'France'");
    value["read"]["per_question"][0]["system_answer"] = serde_json::json!("<svg onload=alert(1)>");
    value["read"]["per_question"][0]["plan_trace"] = serde_json::json!({
        "trace_text": "route <script>alert(1)</script> & retrieve https://evil.test",
        "total_latency_ms": 4.25
    });
    value["read"]["per_question"][0]["retrieved"][0]["text"] =
        serde_json::json!("Memory <img src=x onerror=alert(1)> & details");
    value["read"]["per_question"][0]["retrieved"][0]["graph"] = serde_json::json!({
        "entities": [{"name": "<script>Entity</script>", "type_qname": "brain:Person"}],
        "statements": [{"subject": "Alice", "predicate": "worksAt", "object": "Acme", "confidence": 0.9}],
        "relations": [{
            "subject": "Alice",
            "predicate": "employedBy",
            "object": "Acme",
            "polarity": "positive",
            "modality": "actual",
            "recurrence": "single"
        }]
    });
    value["write"]["drain"] = serde_json::json!({
        "extractor_items_written": 0,
        "flushed": true,
        "verdict": "queues_empty"
    });
    value["write"]["extraction"] = serde_json::json!({
        "tier_ran_pattern": 0,
        "tier_ran_classifier": 0,
        "tier_ran_llm": 0,
        "tier_failed": 0,
        "dropped": {"availability": "measured", "value": 0},
        "dropped_by_reason": {},
        "entities": 0,
        "statements": 0,
        "relations": 0
    });
    value["write"]["conversations"] = serde_json::json!([{
        "conversation_id": "c0",
        "space_id": "space-1",
        "write_latency_ms": 25,
        "attempted": 1,
        "stored": 1,
        "deduplicated": 0,
        "overloaded_retries": 0,
        "stored_memory_ids": ["42"],
        "memory_extractions": [{
            "memory_id": "conversation:c0",
            "graph": {
                "entities": [{"name": "Alice", "type_qname": "brain:Person"}],
                "statements": [],
                "relations": []
            }
        }],
        "extraction_capture_complete": true,
        "extraction_capture_error": null,
        "memory_lifecycles": [{
            "memory_id": "42",
            "lsn": 7,
            "text_sha256": "deadbeef",
            "issued_at_unix_nanos": 100,
            "returned_at_unix_nanos": 200,
            "pending_stages": [],
            "observed_completions": [],
            "journal": [],
            "fully_written_at_unix_nanos": 300,
            "synchronous_latency_us": 15,
            "async_latency_us": 4,
            "estimated_async_started_at_unix_nanos": 115,
            "total_latency_us": 19,
            "stages": [
                {"name": "persist", "status": "ok", "latency_us": 15},
                {"name": "extract", "status": "ok", "latency_us": 4}
            ]
        }],
        "completion_observation_incomplete": false,
        "pending_stage_count": 0,
        "unobserved_pending_stage_count": 0,
        "ingest_failed": false
    }]);
    serde_json::from_value(value).expect("captured fixture")
}

fn partial_report() -> RunReport {
    let mut value = serde_json::to_value(captured_report()).expect("captured fixture");
    value["write"]["drain"]["flushed"] = serde_json::json!(false);
    value["write"]["drain"]["extractor_items_written"] = serde_json::json!(0);
    value["write"]["drain"]["verdict"] = serde_json::json!("queues_not_empty");
    value["write"]["extraction"] = serde_json::json!({
        "tier_ran_pattern": 3,
        "tier_ran_classifier": null,
        "tier_ran_llm": null,
        "tier_failed": 1,
        "dropped": {"availability": "partial", "known": 2, "observed_families": 1},
        "dropped_by_reason": {"schema": 2},
        "entities": null,
        "statements": null,
        "relations": null
    });
    value["write"]["conversations"][0]["extraction_capture_complete"] = serde_json::json!(false);
    value["write"]["conversations"][0]["extraction_capture_error"] =
        serde_json::json!("<script>capture failed</script>");
    value["write"]["conversations"][0]["completion_observation_incomplete"] =
        serde_json::json!(true);
    value["write"]["conversations"][0]["pending_stage_count"] = serde_json::json!(2);
    value["write"]["conversations"][0]["unobserved_pending_stage_count"] = serde_json::json!(1);
    value["write"]["conversations"][0]["memory_lifecycles"][0]["stages"][0]["status"] =
        serde_json::json!("failed");
    serde_json::from_value(value).expect("partial fixture")
}

fn summary(report: &RunReport) -> BenchmarkReport {
    let meta = BenchmarkMeta::new(
        report.run.benchmark_id.as_str(),
        report.run.benchmark_name.as_str(),
        report.run.benchmark_url.as_str(),
        report.run.judge_type.as_str(),
        report.run.instance_count,
    );
    BenchmarkReport::build(
        meta,
        report.metrics.clone(),
        report.competitors.clone(),
        Vec::new(),
        Vec::new(),
    )
    .expect("summary fixture")
}

fn production_page(report: &RunReport, label: &str) -> String {
    let summary = summary(report);
    let path = std::env::temp_dir().join(format!(
        "brain-eval-complete-html-{}-{label}.html",
        std::process::id()
    ));
    HtmlReporter
        .write_complete(&summary, report, &path)
        .expect("production HTML writer");
    let html = std::fs::read_to_string(&path).expect("read complete report");
    let _ = std::fs::remove_file(path);
    html
}

fn assert_raw_round_trip(report: &RunReport, html: &str) {
    let start = html
        .find("<code id=\"audit-raw-json\">")
        .expect("raw JSON block")
        + "<code id=\"audit-raw-json\">".len();
    let end = html[start..].find("</code>").expect("raw JSON end") + start;
    let decoded = decode_html(&html[start..end]);
    let expected = serde_json::to_string_pretty(report).expect("canonical JSON");
    assert_eq!(decoded, expected);
    let parsed: RunReport = serde_json::from_str(&decoded).expect("decode RunReport");
    assert_eq!(
        serde_json::to_string_pretty(&parsed).expect("re-encode RunReport"),
        expected
    );
}

fn decode_html(value: &str) -> String {
    value
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&amp;", "&")
}

fn typed_entry<'a>(html: &'a str, id: &str) -> &'a str {
    html.split_once(&format!("id=\"{id}\""))
        .expect("typed entry")
        .1
        .split_once("</section>")
        .expect("typed section end")
        .0
}

#[test]
fn typed_fields_stream_full_escaped_values_and_counts() {
    use serde_json::json;

    let long = "<é>&\"'".repeat(4096);
    let escaped = "&lt;é&gt;&amp;&quot;&#39;".repeat(4096);
    let mut value = serde_json::to_value(captured_report()).expect("captured fixture");
    value["run"]["benchmark_name"] = json!(long);
    value["run"]["benchmark_id"] = json!(long);
    value["run"]["dataset_bundles"][0]["path"] = json!(long);
    value["run"]["dataset_bundles"][0]["sha256"] = json!(long);
    value["run"]["question_types"] = json!([long, "second & filter"]);
    value["run"]["question_counts"]["by_question_type"] = json!({(long.clone()): 7});
    value["run"]["question_counts"]["by_dataset_category"] =
        json!({(long.clone()): 8, "z <last>": 9});
    value["read"]["per_question"][0]["dataset_category"] = json!(long);
    value["read"]["per_question"][0]["retrieved"][0]["contributing_retrievers"] =
        json!([long, "second & retriever"]);
    value["write"]["conversations"][0]["memory_lifecycles"][0]["pending_stages"] = json!([2, 1]);
    value["write"]["extraction"]["dropped_by_reason"] =
        json!({(long): 0, "missing <count>": null, "observed & positive": 2});

    let report = serde_json::from_value(value).expect("long field fixture");
    let mut bytes = Vec::new();
    write(&report, &mut bytes).expect("write audit");
    let html = String::from_utf8(bytes).expect("UTF-8 HTML");
    let method = typed_entry(&html, "audit-run");
    for field in [
        format!("Benchmark</dt><dd>{escaped} ({escaped})</dd>"),
        format!("Dataset bundle 1</dt><dd>{escaped} · 8 bytes · SHA-256 {escaped}</dd>"),
        format!("Question types</dt><dd>{escaped}, second &amp; filter</dd>"),
        format!("Question counts by type</dt><dd>{escaped}: 7</dd>"),
        format!("Question counts by dataset category</dt><dd>{escaped}: 8, z &lt;last&gt;: 9</dd>"),
    ] {
        assert!(method.contains(&field));
    }
    let question = typed_entry(&html, "audit-question-0");
    assert!(question.contains(&format!("Dataset category</dt><dd>{escaped}</dd>")));
    assert!(question.contains(&format!(
        "Contributing retrievers</dt><dd>{escaped}, second &amp; retriever</dd>"
    )));
    let writes = typed_entry(&html, "audit-write");
    assert!(writes.contains("Pending stages</dt><dd>Extractor, TemporalEdge</dd>"));
    assert!(writes.contains(&format!(
            "apply-pass drop reasons: {escaped} 0, missing &lt;count&gt; unobserved, observed &amp; positive 2 (a subset of the dropped total;"
        )));
    assert!(!html.contains("<é>"));
    assert_raw_round_trip(&report, &html);
}

#[test]
fn typed_fields_distinguish_empty_and_absent_evidence() {
    use serde_json::json;

    for (filter, expected) in [
        (json!(null), "All (no filter recorded)"),
        (json!([]), "Empty recorded filter"),
    ] {
        let mut value = serde_json::to_value(captured_report()).expect("captured fixture");
        value["run"]["question_types"] = filter;
        value["read"]["per_question"][0]["retrieved"][0]["contributing_retrievers"] = json!([]);
        let report = serde_json::from_value(value).expect("empty field fixture");
        let mut bytes = Vec::new();
        write(&report, &mut bytes).expect("write audit");
        let html = String::from_utf8(bytes).expect("UTF-8 HTML");
        let method = typed_entry(&html, "audit-run");
        assert!(method.contains(&format!("Question types</dt><dd>{expected}</dd>")));
        assert!(method.contains("Question counts by type</dt><dd>No counts recorded</dd>"));
        let question = typed_entry(&html, "audit-question-0");
        assert!(question.contains("Dataset category</dt><dd>Unavailable (not recorded)</dd>"));
        assert!(question.contains("Contributing retrievers</dt><dd>None recorded</dd>"));
        let writes = typed_entry(&html, "audit-write");
        assert!(writes.contains("Pending stages</dt><dd>None recorded</dd>"));
        assert!(!writes.contains("apply-pass drop reasons:"));
        assert_raw_round_trip(&report, &html);
    }
}

#[test]
fn detailed_report_embeds_all_sections_safely_without_external_resources() {
    let base = report();
    assert_eq!(base.run.judge_temperature, Some(0.0));
    let html = production_page(&base, "absent");
    assert!(html.contains("<dt>Judge temperature</dt><dd>0</dd>"));
    assert!(html.contains("id=\"audit-run\""));
    assert!(html.contains("Run report schema version: 2"));
    assert!(html.contains("id=\"audit-write\""));
    assert!(html.contains("id=\"audit-read\""));
    assert!(html.contains("id=\"audit-metrics\""));
    assert!(html.contains("id=\"audit-competitors\""));
    assert!(html.contains("id=\"audit-raw-json\""));
    assert!(html.contains("Where is Alice?"));
    assert!(html.contains("Alice lives in Paris"));
    assert!(html.contains("Drain observation unavailable (not recorded)."));
    assert!(html.contains("Extraction health unavailable (no observation recorded)."));
    assert!(html.contains("Graph evidence unavailable (not captured or not returned)."));
    assert!(html.contains("Query trace unavailable (not captured or not returned)."));
    assert!(html.contains("<header class=\"hdr\">"));
    assert!(html.contains("class=\"cards\""));
    assert!(html.contains("Audit &lt;script&gt;alert(1)&lt;/script&gt;"));
    assert!(!html.contains("<script>alert(1)</script>"));
    assert!(!html.contains("src=\""));
    assert!(!html.contains("onerror="));
    assert_raw_round_trip(&base, &html);
}

#[test]
fn typed_questions_distinguish_unavailable_retrieval_and_observed_results() {
    use serde_json::json;

    let base = serde_json::to_value(report()).expect("base fixture");
    let empty = "No memories returned (recorded count: 0).";
    for (label, kind, ingest_failed, recall_failed, hits, ranked, expected) in [
        (
            "failed-recall",
            "error",
            false,
            true,
            0,
            false,
            "Retrieval evidence unavailable (recall failed or was skipped).",
        ),
        (
            "pre-read-failure",
            "error",
            true,
            false,
            0,
            false,
            "Retrieval evidence unavailable (no completed read).",
        ),
        (
            "missing-ranked-details",
            "single",
            false,
            false,
            1,
            false,
            "Ranked retrieval details unavailable (recorded hit count: 1).",
        ),
        ("empty-recall", "none", false, false, 0, false, empty),
        (
            "empty-after-incomplete-ingest",
            "none",
            true,
            false,
            0,
            false,
            empty,
        ),
        (
            "hits-after-incomplete-ingest",
            "single",
            true,
            false,
            1,
            true,
            "Rank 1 · memory 42",
        ),
    ] {
        let mut value = base.clone();
        let question = &mut value["read"]["per_question"][0];
        question["answer_kind"] = json!(kind);
        question["ingestion_failed"] = json!(ingest_failed);
        question["retrieval_failed"] = json!(recall_failed);
        question["memories_retrieved"] = json!(hits);
        if !ranked && hits > 0 {
            question["retrieved"] = json!([]);
        }
        if hits == 0 {
            question["retrieved"] = json!([]);
            question["retrieved_memory_contents"] = json!([]);
            question["system_answer"] = json!("");
        }
        if kind == "error" {
            if ingest_failed {
                question["write_latency_ms"] = json!(0);
                question["write_attempted"] = json!(0);
                question["write_stored"] = json!(0);
            }
            question["read_latency_ms"] = json!(0);
            question["verdict"] = json!("incorrect");
            question["score"] = json!(0.0);
            question["context_supported"] = json!(null);
            question["context_support_reasoning"] = json!("");
            question["judge_reasoning"] = json!("<script>read error</script>");
        } else {
            question["synth_tokens"] = json!(0);
        }
        let report = serde_json::from_value(value).expect("question fixture");
        let html = production_page(&report, label);
        let entry = typed_entry(&html, "audit-question-0");
        assert!(entry.contains(expected), "{label}");
        assert_eq!(entry.contains(empty), expected == empty, "{label}");
        assert!(entry.contains("Server write / read tokens</dt><dd>Unmeasured</dd>"));
        let timings = match (kind, ingest_failed) {
            ("error", true) => {
                "Unavailable (no successful session confirmed) / Unavailable (no completed read)"
            }
            ("error", false) => "2 / Unavailable (read failed or was skipped)",
            (_, true) => "2 (partial: successful-session timings only) / 3",
            _ => "2 / 3",
        };
        assert!(
            entry.contains(&format!("Write / read latency (ms)</dt><dd>{timings}</dd>")),
            "{label}"
        );
        if kind == "error" {
            assert!(entry.contains("&lt;script&gt;read error&lt;/script&gt;"));
            assert!(!html.contains("<script>read error</script>"));
            assert!(entry.contains("Synthesis tokens</dt><dd>Unavailable (not observed)</dd>"));
        } else {
            assert!(entry.contains("Synthesis tokens</dt><dd>0 (observed)</dd>"));
        }
        assert!(typed_entry(&html, "audit-metrics")
            .contains("Average server write / read tokens</dt><dd>Unmeasured</dd>"));
        assert_raw_round_trip(&report, &html);
    }
}

#[test]
fn read_only_timing_preserves_a_completed_zero_ms_read() {
    use serde_json::json;

    let mut value = serde_json::to_value(report()).expect("base fixture");
    value["run"]["mode"] = json!("read_only");
    let question = &mut value["read"]["per_question"][0];
    question["write_latency_ms"] = json!(0);
    question["write_attempted"] = json!(0);
    question["write_stored"] = json!(0);
    question["read_latency_ms"] = json!(0);
    value["metrics"]["latency"]["write_ack_p50_ms"] = json!(0);
    value["metrics"]["latency"]["write_ack_p95_ms"] = json!(0);
    value["metrics"]["latency"]["read_p50_ms"] = json!(0);
    value["metrics"]["latency"]["read_p95_ms"] = json!(0);
    let report = serde_json::from_value(value).expect("read-only timing fixture");
    let html = production_page(&report, "read-only-zero-ms");
    let entry = typed_entry(&html, "audit-question-0");
    assert!(entry.contains(
        "Write / read latency (ms)</dt><dd>Unavailable (read-only run skipped writes) / 0</dd>"
    ));
    let metrics = typed_entry(&html, "audit-metrics");
    assert!(
        html.contains("Conversation write records: Unavailable (read-only run skipped writes).")
    );
    assert!(metrics.contains(
        "Write ack latency p50 / p95 (ms)</dt><dd>Unavailable (read-only run skipped writes)</dd>"
    ));
    assert!(metrics.contains("Read latency p50 / p95 (ms)</dt><dd>0 / 0</dd>"));
    assert!(metrics.contains(
            "Latency percentile coverage</dt><dd>Write: all samples are skipped-write placeholders (sample count unavailable). Read: all 1 samples were measured.</dd>"
        ));
    assert_raw_round_trip(&report, &html);
}

#[test]
fn write_timing_uses_recorded_evidence_for_questions_and_conversations() {
    use serde_json::json;

    for (label, mode, latency, attempts, ingest_failed, recall_failed, expected_write) in [
        (
            "empty-ingest",
            "ingest",
            0,
            0,
            false,
            false,
            "Unavailable (zero duration or write timing unconfirmed)",
        ),
        (
            "no-successful-session",
            "ingest",
            0,
            0,
            true,
            false,
            "Unavailable (no successful session confirmed)",
        ),
        ("measured-zero", "ingest", 0, 1, false, false, "0"),
        (
            "timed-before-failed-recall",
            "ingest",
            17,
            0,
            false,
            true,
            "17",
        ),
        (
            "partial-zero-attempt-ingest",
            "ingest",
            17,
            0,
            true,
            false,
            "17 (partial: successful-session timings only)",
        ),
        (
            "read-only",
            "read_only",
            0,
            0,
            false,
            false,
            "Unavailable (read-only run skipped writes)",
        ),
    ] {
        let mut value = serde_json::to_value(captured_report()).expect("captured fixture");
        value["run"]["mode"] = json!(mode);
        let question = &mut value["read"]["per_question"][0];
        question["write_latency_ms"] = json!(latency);
        question["write_attempted"] = json!(attempts);
        question["write_stored"] = json!(attempts);
        question["ingestion_failed"] = json!(ingest_failed);
        question["retrieval_failed"] = json!(recall_failed);
        question["read_latency_ms"] = json!(if recall_failed { 0 } else { 3 });
        if recall_failed {
            question["answer_kind"] = json!("error");
            question["system_answer"] = json!("");
            question["verdict"] = json!("incorrect");
            question["score"] = json!(0.0);
            question["memories_retrieved"] = json!(0);
            question["retrieved_memory_contents"] = json!([]);
            question["retrieved"] = json!([]);
            question["synth_tokens"] = json!(null);
            question["plan_trace"] = json!(null);
        }
        let conversation = &mut value["write"]["conversations"][0];
        conversation["write_latency_ms"] = json!(latency);
        conversation["attempted"] = json!(attempts);
        conversation["stored"] = json!(attempts);
        conversation["ingest_failed"] = json!(ingest_failed);
        if attempts == 0 {
            conversation["stored_memory_ids"] = json!([]);
            conversation["memory_lifecycles"] = json!([]);
        }
        value["metrics"]["latency"]["write_ack_p50_ms"] = json!(latency);
        value["metrics"]["latency"]["write_ack_p95_ms"] = json!(latency);

        let report = serde_json::from_value(value).expect("write timing fixture");
        let html = production_page(&report, label);
        let expected_read = if recall_failed {
            "Unavailable (read failed or was skipped)"
        } else {
            "3"
        };
        assert!(
            typed_entry(&html, "audit-question-0").contains(&format!(
                "Write / read latency (ms)</dt><dd>{expected_write} / {expected_read}</dd>"
            )),
            "{label}"
        );
        assert!(
            typed_entry(&html, "audit-conversation-0")
                .contains(&format!("Write latency (ms)</dt><dd>{expected_write}</dd>")),
            "{label}"
        );
        let metrics = typed_entry(&html, "audit-metrics");
        let expected_percentiles = if mode == "read_only" {
            expected_write.to_owned()
        } else {
            format!("{latency} / {latency}")
        };
        assert!(
            metrics.contains(&format!(
                "Write ack latency p50 / p95 (ms)</dt><dd>{expected_percentiles}</dd>"
            )),
            "{label}"
        );
        let write_coverage = match label {
            "measured-zero" | "timed-before-failed-recall" => "all 1 samples were measured",
            _ => "1 of 1 samples are placeholders",
        };
        let read_coverage = if recall_failed {
            "1 of 1 samples are placeholders"
        } else {
            "all 1 samples were measured"
        };
        assert!(metrics.contains(&format!(
                "Latency percentile coverage</dt><dd>Write: {write_coverage}. Read: {read_coverage}.</dd>"
            )), "{label}");
        assert_raw_round_trip(&report, &html);
    }
}

#[test]
fn write_percentiles_qualify_a_sample_missing_from_the_ledger() {
    use serde_json::json;

    let mut value = serde_json::to_value(captured_report()).expect("captured fixture");
    value["run"]["instance_count"] = json!(2);
    value["write"]["conversations"][0]["write_latency_ms"] = json!(17);
    let questions = value["read"]["per_question"].as_array_mut().unwrap();
    questions[0]["write_latency_ms"] = json!(17);
    let mut skipped = questions[0].clone();
    for (key, field) in [
        ("question_id", json!("skipped")),
        ("system_answer", json!("")),
        ("answer_kind", json!("error")),
        ("verdict", json!("incorrect")),
        ("score", json!(0.0)),
        ("write_latency_ms", json!(0)),
        ("read_latency_ms", json!(0)),
        ("write_attempted", json!(0)),
        ("write_stored", json!(0)),
        ("write_deduplicated", json!(0)),
        ("memories_retrieved", json!(0)),
        ("retrieved_memory_contents", json!([])),
        ("retrieved", json!([])),
        ("retrieval_failed", json!(true)),
        ("ingestion_failed", json!(false)),
        ("context_supported", json!(null)),
        ("context_support_reasoning", json!("")),
        ("judge_reasoning", json!("Read skipped")),
        ("synth_tokens", json!(null)),
        ("fail_stage", json!(null)),
        ("plan_trace", json!(null)),
    ] {
        skipped[key] = field;
    }
    questions.push(skipped);
    let mut report: RunReport = serde_json::from_value(value).expect("omitted write fixture");
    let results = report
        .read
        .per_question
        .iter()
        .map(|row| row.result.clone())
        .collect::<Vec<_>>();
    report.metrics = compute_full_metrics(
        &results,
        &[
            ConversationWriteCounts {
                ack_ms: vec![17],
                attempted: 1,
                stored: 1,
                ..Default::default()
            },
            ConversationWriteCounts::default(),
        ],
    );
    let html = production_page(&report, "write-sample-missing-from-ledger");
    assert_eq!(report.write.conversations.len(), 1);
    assert!(
        typed_entry(&html, "audit-conversation-0").contains("Write latency (ms)</dt><dd>17</dd>")
    );
    let metrics = typed_entry(&html, "audit-metrics");
    assert!(metrics.contains("Write ack latency p50 / p95 (ms)</dt><dd>17 / 17</dd>"));
    assert!(metrics.contains(
            "Latency percentile coverage</dt><dd>Write: 0 of 1 recorded conversation samples are placeholders (full percentile coverage unavailable). Read: 1 of 2 samples are placeholders.</dd>"
        ));
    assert_raw_round_trip(&report, &html);
}

#[test]
fn lifecycle_timing_reports_only_captured_stage_sums() {
    use serde_json::json;

    for (label, stages, async_latency_us, synchronous, asynchronous) in [
        (
            "no-stage-timings",
            json!([]),
            0,
            "Unavailable (no stage timing records captured)",
            "Unavailable (no stage timing records captured)",
        ),
        (
            "only-timeouts",
            json!([
                {"name": "persist", "status": "timeout", "latency_us": 0},
                {"name": "extract", "status": "timeout", "latency_us": 0}
            ]),
            0,
            "Unavailable (1 stage timing record(s) timed out)",
            "Unavailable (1 stage timing record(s) timed out)",
        ),
        (
            "synchronous-only",
            json!([{"name": "persist", "status": "ok", "latency_us": 0}]),
            0,
            "0 (sum of 1 captured stage timing record(s))",
            "Unavailable (no stage timing records captured)",
        ),
        (
            "synchronous-and-asynchronous",
            json!([
                {"name": "persist", "status": "ok", "latency_us": 0},
                {"name": "extract", "status": "ok", "latency_us": 4}
            ]),
            4,
            "0 (sum of 1 captured stage timing record(s))",
            "4 (sum of 1 captured stage timing record(s))",
        ),
    ] {
        let mut value = serde_json::to_value(captured_report()).expect("captured fixture");
        let conversation = &mut value["write"]["conversations"][0];
        conversation["ingest_failed"] = json!(true);
        let lifecycle = &mut conversation["memory_lifecycles"][0];
        lifecycle["synchronous_latency_us"] = json!(0);
        lifecycle["async_latency_us"] = json!(async_latency_us);
        lifecycle["total_latency_us"] = json!(null);
        lifecycle["stages"] = stages;
        let report = serde_json::from_value(value).expect("lifecycle timing fixture");
        let html = production_page(&report, label);
        let entry = typed_entry(&html, "audit-conversation-0");
        assert!(entry.contains(
            "Write latency (ms)</dt><dd>25 (partial: successful-session timings only)</dd>"
        ));
        assert!(
            entry.contains(&format!(
                "Synchronous latency (us)</dt><dd>{synchronous}</dd>"
            )),
            "{label}"
        );
        assert!(
            entry.contains(&format!(
                "Asynchronous latency (us)</dt><dd>{asynchronous}</dd>"
            )),
            "{label}"
        );
        assert_eq!(
            entry.contains("<tr><td>persist</td><td>ok</td><td>0</td></tr>"),
            matches!(label, "synchronous-only" | "synchronous-and-asynchronous")
        );
        assert_raw_round_trip(&report, &html);
    }
}

#[test]
fn lifecycle_and_stage_percentiles_qualify_timeout_samples() {
    use serde_json::json;

    let mut value = serde_json::to_value(captured_report()).expect("captured fixture");
    let lifecycle = &mut value["write"]["conversations"][0]["memory_lifecycles"][0];
    lifecycle["synchronous_latency_us"] = json!(7);
    lifecycle["async_latency_us"] = json!(0);
    lifecycle["stages"] = json!([
        {"name": "validate", "status": "ok", "latency_us": 0},
        {"name": "embed", "status": "failed", "latency_us": 7},
        {"name": "reserve", "status": "timeout", "latency_us": 0},
        {"name": "persist", "status": "ok", "latency_us": 0},
        {"name": "extract", "status": "timeout", "latency_us": 0}
    ]);
    value["write"]["stage_latency"] = json!([
        {"stage": "embed", "samples": 3, "p50_us": 7, "p95_us": 10,
         "failure_count": 1, "timeout_count": 1},
        {"stage": "extract", "samples": 2, "p50_us": 0, "p95_us": 0,
         "failure_count": 0, "timeout_count": 2},
        {"stage": "persist", "samples": 1, "p50_us": 0, "p95_us": 0,
         "failure_count": 0, "timeout_count": 0}
    ]);
    let report = serde_json::from_value(value).expect("timeout timing fixture");
    let html = production_page(&report, "timeout-stage-timings");
    let entry = typed_entry(&html, "audit-conversation-0");
    for expected in [
            "Synchronous latency (us)</dt><dd>7 (sum of 3 captured stage timing record(s); 1 timed out)</dd>",
            "Asynchronous latency (us)</dt><dd>Unavailable (1 stage timing record(s) timed out)</dd>",
            "<tr><td>embed</td><td>failed</td><td>7</td></tr>",
            "<tr><td>validate</td><td>ok</td><td>0</td></tr>",
            "<tr><td>reserve</td><td>timeout</td><td>Unavailable (not recorded)</td></tr>",
            "<tr><td>extract</td><td>timeout</td><td>Unavailable (not recorded)</td></tr>",
        ] {
            assert!(entry.contains(expected), "{expected}");
        }
    for expected in [
            "<tr><td>embed</td><td>3</td><td>7 (includes timeout placeholders)</td><td>10 (includes timeout placeholders)</td><td>1</td><td>1</td></tr>",
            "<tr><td>extract</td><td>2</td><td>Unavailable (all samples timed out)</td><td>Unavailable (all samples timed out)</td><td>0</td><td>2</td></tr>",
            "<tr><td>persist</td><td>1</td><td>0</td><td>0</td><td>0</td><td>0</td></tr>",
        ] {
            assert!(html.contains(expected), "{expected}");
        }
    assert_raw_round_trip(&report, &html);
}

#[test]
fn populated_evidence_labels_observed_zeros_and_renders_nested_records() {
    let report = captured_report();
    let html = production_page(&report, "captured");
    assert!(html.contains("0 (observed)"));
    let entry = typed_entry(&html, "audit-conversation-0");
    assert!(entry.contains("Conversation graph export</dt><dd>Complete</dd>"));
    assert!(entry.contains("Conversation-wide graph evidence</summary><p>Complete</p>"));
    assert!(entry.contains("Conversation graph export conversation:c0 · Observed rows: 1 entities, 0 statements, 0 relations"));
    assert!(html.contains("Captured graph · 1 entities"));
    assert!(html.contains("Captured query trace"));
    assert!(html.contains("Memory &lt;img src=x onerror=alert(1)&gt; &amp; details"));
    assert!(html.contains("&lt;script&gt;Entity&lt;/script&gt;"));
    assert!(html.contains("href=\"https://example.test/benchmark\""));
    assert!(!html.contains("<script>alert(1)</script>"));
    assert!(!html.contains("<img src=x"));
    assert!(!html.contains("src=\""));
    assert_raw_round_trip(&report, &html);
}

#[test]
fn partial_capture_and_failed_extraction_are_not_rendered_as_success() {
    let report = partial_report();
    let html = production_page(&report, "partial");
    assert!(html.contains("Pipeline settled</dt><dd>false</dd>"));
    assert!(html.contains("0 (observed)"));
    assert!(html.contains("at least 2 (partial: 1/3 drop families observed)"));
    let entry = typed_entry(&html, "audit-conversation-0");
    assert!(entry.contains(
        "Conversation graph export</dt><dd>Incomplete (partial graph rows observed)</dd>"
    ));
    assert!(entry.contains(
        "Conversation-wide graph evidence</summary><p>Incomplete (partial graph rows observed)</p>"
    ));
    assert!(entry.contains("Conversation graph export conversation:c0 · Observed rows: 1 entities, 0 statements, 0 relations"));
    assert!(entry.contains(
        "Recorded graph export error</dt><dd>&lt;script&gt;capture failed&lt;/script&gt;</dd>"
    ));
    assert!(!html.contains("<script>capture failed</script>"));
    assert!(html.contains("Incomplete; the stream ended or could not reconcile all pending stages"));
    assert!(html.contains("<td>failed</td>"));
    assert_raw_round_trip(&report, &html);
}

#[test]
fn conversation_export_distinguishes_absent_failed_and_completed_empty_capture() {
    use serde_json::json;

    let base = serde_json::to_value(captured_report()).expect("conversation fixture");
    let empty_rows = "Observed rows: 0 entities, 0 statements, 0 relations";
    for (label, attempted, complete, error, expected) in [
        (
            "absent-export",
            false,
            false,
            None,
            "Unavailable (no export evidence recorded)",
        ),
        (
            "failed-first-page",
            true,
            false,
            Some("<script>first page failed</script>"),
            "Incomplete (no graph rows observed)",
        ),
        ("complete-empty-export", true, true, None, "Complete"),
    ] {
        let mut value = base.clone();
        let conversation = &mut value["write"]["conversations"][0];
        conversation["extraction_capture_complete"] = json!(complete);
        conversation["extraction_capture_error"] = json!(error);
        if attempted {
            conversation["memory_extractions"][0]["graph"]["entities"] = json!([]);
        } else {
            conversation["memory_extractions"] = json!([]);
        }
        let report = serde_json::from_value(value).expect("export fixture");
        let html = production_page(&report, label);
        let entry = typed_entry(&html, "audit-conversation-0");
        assert!(entry.contains(&format!(
            "Conversation graph export</dt><dd>{expected}</dd>"
        )));
        assert!(entry.contains(&format!(
            "Conversation-wide graph evidence</summary><p>{expected}</p>"
        )));
        assert_eq!(entry.contains(empty_rows), complete, "{label}");
        assert_eq!(
            entry.contains("Conversation graph export conversation:c0"),
            complete,
            "{label}"
        );
        assert!(!entry.contains("Graph captured; it contains zero"));
        if error.is_some() {
            assert!(entry.contains("Recorded graph export error</dt><dd>&lt;script&gt;first page failed&lt;/script&gt;</dd>"));
            assert!(!html.contains("<script>first page failed</script>"));
        }
        assert_raw_round_trip(&report, &html);
    }
}

#[test]
fn escaping_writer_preserves_utf8_split_across_calls_and_escapes_markup() {
    let input = "é😀&<>'\"";
    let bytes = input.as_bytes();
    let mut output = Vec::new();
    {
        let mut escaped = HtmlEscapingWriter::new(&mut output);
        escaped.write_all(&bytes[..1]).expect("first UTF-8 byte");
        escaped
            .write_all(&bytes[1..])
            .expect("remaining UTF-8 bytes");
        escaped.flush().expect("flush");
    }
    assert_eq!(
        String::from_utf8(output).expect("valid UTF-8"),
        "é😀&amp;&lt;&gt;&#39;&quot;"
    );
}

enum Failure {
    EarlyWrite,
    EscapedRawWrite,
    FinalFlush,
}

struct FailingWriter {
    failure: Failure,
    written: Vec<u8>,
}

impl FailingWriter {
    fn new(failure: Failure) -> Self {
        Self {
            failure,
            written: Vec::new(),
        }
    }
}

impl Write for FailingWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if matches!(self.failure, Failure::EarlyWrite) {
            return Err(io::Error::other("early write failure"));
        }
        if matches!(self.failure, Failure::EscapedRawWrite) && bytes == b"&quot;" {
            let raw_open = b"<code id=\"audit-raw-json\">";
            if let Some(start) = self
                .written
                .windows(raw_open.len())
                .position(|w| w == raw_open)
            {
                assert!(self.written[start + raw_open.len()..].starts_with(b"{"));
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "escaped raw write failure",
                ));
            }
        }
        self.written.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        assert!(matches!(self.failure, Failure::FinalFlush));
        assert!(self
            .written
            .ends_with(format!("{REPORT_FOOTER}{REPORT_CLOSE}").as_bytes()));
        Err(io::Error::other("final flush failure"))
    }
}

#[test]
fn audit_writer_propagates_destination_write_errors() {
    let mut destination = FailingWriter::new(Failure::EarlyWrite);
    let error = write(&report(), &mut destination).expect_err("early write must fail");
    assert_eq!(error.to_string(), "early write failure");
    assert!(destination.written.is_empty());
}

#[test]
fn complete_page_propagates_escaped_raw_write_errors() {
    let report = report();
    let mut destination = FailingWriter::new(Failure::EscapedRawWrite);
    let error = write_complete_page(&summary(&report), &report, &mut destination)
        .expect_err("escaped raw write must fail");
    assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
    assert_eq!(error.to_string(), "escaped raw write failure");
}

#[test]
fn complete_page_propagates_final_buffered_flush_errors() {
    let report = report();
    let mut destination = BufWriter::new(FailingWriter::new(Failure::FinalFlush));
    let error = write_complete_page(&summary(&report), &report, &mut destination)
        .expect_err("final flush must fail");
    assert_eq!(error.to_string(), "final flush failure");
    assert!(destination.buffer().is_empty());
}

/// A question shows the claims each retrieved memory evidences and the
/// recall's sets, escaped, and the raw report keeps both.
#[test]
fn a_question_shows_its_memories_claims_and_the_recall_sets() {
    use crate::bench::synthesize::evidence::tests::{claim, literal, pets_set};

    let mut value = serde_json::to_value(report()).expect("base fixture");
    let question = &mut value["read"]["per_question"][0];
    question["retrieved"][0]["claims"] = serde_json::to_value(vec![claim(
        "Alice <b>",
        "lives in",
        literal("Paris & suburbs"),
    )])
    .expect("claims");
    question["sets"] =
        serde_json::to_value(vec![pets_set(&[("Rex", vec![0])], 2, true)]).expect("sets");
    let report: RunReport = serde_json::from_value(value).expect("claims fixture");
    let mut bytes = Vec::new();
    write(&report, &mut bytes).expect("write audit");
    let html = String::from_utf8(bytes).expect("UTF-8 HTML");
    let entry = typed_entry(&html, "audit-question-0");
    assert!(
        entry.contains(
            "<dt>Claims</dt><dd><pre>Alice &lt;b&gt; · lives in · Paris &amp; suburbs</pre></dd>"
        ),
        "{entry}"
    );
    assert!(
        entry.contains(
            "<dt>Sets</dt><dd><pre>[set] Ana · class pet — 2 members, 1 listed (truncated: budget)\n  - adopted · Rex — 2023-05-07 — &quot;Rex came home&quot;\n</pre></dd>"
        ),
        "{entry}"
    );
    assert_raw_round_trip(&report, &html);
}

#[test]
fn question_details_show_recall_paths() {
    use brain_db_sdk::wire::types::{
        Capped, ClaimRelationWire, ClaimValueWire, EntityRefWire, OccurrenceQuote, PathAnchorWire,
        PathCompletionWire, PathDirectionWire, PathEdgeEvidenceWire, PathEdgeWire, PathMemoryWire,
        PathView, Paths, RelationClassWire,
    };

    let mut report = report();
    report.read.per_question[0].result.question = "Which <part> is missing & why?".into();
    let render = |report: &RunReport| {
        let mut bytes = Vec::new();
        write_complete_page(&summary(report), report, &mut bytes).expect("write complete report");
        String::from_utf8(bytes).expect("UTF-8 HTML")
    };
    let question = "<dt>Question</dt><dd>Which &lt;part&gt; is missing &amp; why?</dd>";
    let old_html = render(&report);
    let old_entry = typed_entry(&old_html, "audit-question-0");
    assert!(old_entry.contains(question));
    assert!(!old_entry.contains("<dt>Paths</dt>"));

    let anchor = PathAnchorWire {
        entity: EntityRefWire {
            id: [1; 16],
            name: Some("Anchor".into()),
            kind: None,
        },
        operand: 0,
        ambiguous: false,
    };
    let edge = PathEdgeWire {
        evidence: PathEdgeEvidenceWire::Claim {
            statement_id: [2; 16],
        },
        relation: ClaimRelationWire {
            class: RelationClassWire::Declared,
            label: "rel <edge>".into(),
        },
        direction: PathDirectionWire::Forward,
        from: anchor.entity.clone(),
        to: ClaimValueWire::Literal {
            text: "Endpoint".into(),
        },
        memories: Capped::new(vec![PathMemoryWire {
            memory_id: 42,
            quote: Some(OccurrenceQuote::new("<quote> & source".into()).unwrap()),
        }])
        .unwrap(),
    };
    let path = PathView::new(
        anchor,
        Capped::new(vec![edge]).unwrap(),
        PathCompletionWire::Complete,
        0.0,
        0,
    )
    .unwrap();
    report.read.per_question[0].paths = Paths::new(Capped::new(vec![path]).unwrap()).unwrap();

    let html = render(&report);
    let entry = typed_entry(&html, "audit-question-0");
    assert!(entry.contains(question));
    let path = entry
        .split_once("<dt>Paths</dt><dd><pre>")
        .expect("path field")
        .1
        .split_once("</pre></dd>")
        .expect("path field end")
        .0;
    assert!(path.contains("· complete"), "{path}");
    assert!(
        path.contains("forward &quot;rel &lt;edge&gt;&quot;"),
        "{path}"
    );
    assert!(
        path.contains("source 42 quote &quot;&lt;quote&gt; &amp; source&quot;"),
        "{path}"
    );
    assert!(!path.contains('<'), "{path}");
    assert_raw_round_trip(&report, &html);
}
