use super::render;
use crate::bench::score::metrics::compute_full_metrics;
use crate::bench::score::stats::{aggregate_stage_latency, StageLatencySample};
use crate::report::category::CategoryMetrics;
use crate::report::shape::{BenchmarkMeta, BenchmarkReport};

/// One healthy observation of `stage`.
fn stage_sample(stage: &str, latency_us: u64) -> StageLatencySample {
    StageLatencySample {
        stage: stage.to_owned(),
        latency_us,
        failed: false,
        timed_out: false,
        items: None,
    }
}

/// The stage table's first figure is the p50 order statistic
/// `aggregate_stage_latency` ranks, never the mean of two middle
/// observations. Four durations settle it: the rank answers 30 where a
/// median answers 25, so a column headed `median` named a figure the
/// aggregator does not compute.
#[test]
fn the_stage_latency_table_names_the_percentile_it_prints() {
    let mut report = BenchmarkReport::build(
        BenchmarkMeta::new("test", "Test", "", "heuristic", 0),
        compute_full_metrics(&[], &[]),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .expect("raw fixture assembly");
    let observed_write_path = aggregate_stage_latency(&[
        stage_sample("persist", 10),
        stage_sample("persist", 20),
        stage_sample("persist", 30),
        stage_sample("persist", 40),
    ]);
    report = report
        .with_write_stage_latency(observed_write_path)
        .expect("raw fixture assembly");
    let html = render(&report);
    assert!(
        html.contains(
            "<th>stage</th><th>p50</th><th>p95</th><th>failures</th><th>timeouts</th><th>items</th>"
        ),
        "{html}"
    );
    assert!(
        html.contains(
            "<tr><th>persist</th><td>30</td><td>40</td><td>0</td><td>0</td><td>—</td></tr>"
        ),
        "the row under that heading is the p50 rank: {html}"
    );
    assert!(
        !html.contains("<th>stage</th><th>median</th>"),
        "the stage column must not claim a median: {html}"
    );
}

#[test]
fn category_accuracy_and_graded_count_are_consistent() {
    let mut report = BenchmarkReport::build(
        BenchmarkMeta::new("test", "Test", "", "heuristic", 0),
        compute_full_metrics(&[], &[]),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .expect("raw fixture assembly");
    report.per_category = Some(vec![CategoryMetrics {
        category: Some("1".to_owned()),
        meaning: "single-hop".to_owned(),
        count: 2,
        graded_count: 2,
        correct_count: 1,
        accuracy: Some(0.5),
    }]);
    let html = render(&report);
    assert!(html.contains("0.5000"));
    assert!(html.contains(">2</td>"));
    assert!(!html.contains("1/2"));
}

#[test]
fn category_label_distinguishes_literal_uncategorized_from_untagged() {
    let mut report = BenchmarkReport::build(
        BenchmarkMeta::new("test", "Test", "", "heuristic", 0),
        compute_full_metrics(&[], &[]),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .expect("raw fixture assembly");
    report.per_category = Some(vec![
        CategoryMetrics {
            category: Some("uncategorized".to_owned()),
            meaning: "unknown".to_owned(),
            count: 1,
            graded_count: 1,
            correct_count: 1,
            accuracy: Some(1.0),
        },
        CategoryMetrics {
            category: None,
            meaning: "not tagged".to_owned(),
            count: 1,
            graded_count: 1,
            correct_count: 1,
            accuracy: Some(1.0),
        },
    ]);
    let html = render(&report);
    assert!(html.contains("uncategorized  unknown"));
    assert!(html.contains("untagged  not tagged"));
}

/// A per-category table whose rows do not all come from the dataset's own
/// categories has to say so: the untagged row is easy to read as a sixth
/// LoCoMo category, and the protocol note below it names five.
#[test]
fn the_category_table_states_how_many_questions_carry_no_category() {
    let mut report = BenchmarkReport::build(
        BenchmarkMeta::new("test", "Test", "", "heuristic", 0),
        compute_full_metrics(&[], &[]),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .expect("raw fixture assembly");
    report.per_category = Some(vec![
        CategoryMetrics {
            category: Some("1".to_owned()),
            meaning: "multi-hop".to_owned(),
            count: 2,
            graded_count: 2,
            correct_count: 2,
            accuracy: Some(1.0),
        },
        CategoryMetrics {
            category: None,
            meaning: "not tagged".to_owned(),
            count: 3,
            graded_count: 3,
            correct_count: 0,
            accuracy: Some(0.0),
        },
    ]);
    report.uncategorized_count = 3;
    let html = render(&report);
    assert!(
        html.contains("untagged: 3 question(s) carry no dataset category"),
        "{html}"
    );
    assert!(html.contains("do not account for the whole run"), "{html}");
}

/// A fully tagged run must not grow a line about questions it does not
/// have.
#[test]
fn a_fully_tagged_category_table_says_nothing_about_untagged_questions() {
    let mut report = BenchmarkReport::build(
        BenchmarkMeta::new("test", "Test", "", "heuristic", 0),
        compute_full_metrics(&[], &[]),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .expect("raw fixture assembly");
    report.per_category = Some(vec![CategoryMetrics {
        category: Some("1".to_owned()),
        meaning: "multi-hop".to_owned(),
        count: 2,
        graded_count: 2,
        correct_count: 2,
        accuracy: Some(1.0),
    }]);
    assert_eq!(report.uncategorized_count, 0);
    let html = render(&report);
    assert!(!html.contains("carry no dataset category"), "{html}");
    assert!(html.contains("Protocol: LoCoMo accuracy"), "{html}");
}

/// The page states how many recalls answered without part of the read
/// pipeline, per arm and per reason.
#[test]
fn the_page_states_degraded_recalls_per_arm() {
    use crate::bench::config::EvalArm;
    use crate::bench::core::outcome::RecallDegradation;
    use crate::report::shape::ArmReport;
    let mut report = BenchmarkReport::measured_repetition_fixture();
    let mut degraded = report.metrics.clone();
    degraded.degraded_recalls.total = 2;
    degraded
        .degraded_recalls
        .by_reason
        .insert(RecallDegradation::SemanticUnavailable, 2);
    report.arms = vec![
        ArmReport {
            arm: EvalArm::Measured,
            metrics: degraded,
            brackets: Vec::new(),
        },
        ArmReport {
            arm: EvalArm::None,
            metrics: report.metrics.clone(),
            brackets: Vec::new(),
        },
    ];
    let html = render(&report);
    assert!(
        html.contains(
            "degraded recalls (answered without part of the read pipeline): \
             measured 2 (semantic_unavailable 2) · none 0"
        ),
        "{html}"
    );
}
