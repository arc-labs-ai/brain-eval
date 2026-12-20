use super::*;

#[test]
fn counter_samples_validate_before_reduction() {
    for values in [
        "-1\nfam 1",
        "0.5\nfam 0.5",
        "NaN",
        "+Inf",
        "-Inf",
        "18446744073709551616",
        "not-a-number",
        "18446744073709551615\nfam 1",
    ] {
        let metrics = PrometheusMetrics::parse(&format!("fam {values}\n"));
        assert!(
            matches!(metrics.counter("fam"), CounterObservation::Invalid(_)),
            "{values}"
        );
    }
    for (raw, expected) in [
        ("0", 0),
        ("1.0", 1),
        ("1e3", 1000),
        ("9007199254740993", 9007199254740993),
        ("18446744073709551615", u64::MAX),
        ("1.8446744073709551615e19", u64::MAX),
    ] {
        assert_eq!(
            PrometheusMetrics::parse(&format!("fam {raw}\n")).counter("fam"),
            CounterObservation::Measured(expected)
        );
    }
    assert_eq!(
        PrometheusMetrics::parse("fam 0\nfam 3\n").counter("fam"),
        CounterObservation::Measured(3)
    );
    assert_eq!(
        PrometheusMetrics::default().counter("fam"),
        CounterObservation::Unobserved
    );
    assert_eq!(
        PrometheusMetrics::parse("gauge -1\ngauge 0.5\n").sum("gauge"),
        Some(-0.5)
    );
}

#[test]
fn counter_selection_uses_exact_labels_and_optional_timestamp() {
    let metrics = PrometheusMetrics::parse(
        r#"fam{status="ran",shard="0",tier="llm"} 3 123456
fam{tier="llm-extra",status="ran"} -1
fam{note="tier=\"llm\",status=\"ran\"",status="other"} -1
fam{tier="llm",status="failed"} 5
reason{reason="quote\" slash\\ newline\n"} 2
"#,
    );
    assert_eq!(
        metrics.counter_where("fam", &[("tier", "llm"), ("status", "ran")]),
        CounterObservation::Measured(3)
    );
    assert_eq!(metrics.sum_where("fam", "shard=\"0\""), Some(3.0));
    assert_eq!(
        metrics
            .counter_by_label("reason", "reason")
            .get("quote\" slash\\ newline\n"),
        Some(&CounterObservation::Measured(2))
    );
    let metrics = PrometheusMetrics::parse(concat!(
        "\u{2003}",
        r#"wide{a="1",b="2",c="3",d="4",zone="東京",reason="café } \"group\""} 4"#,
        "\r\n",
    ));
    assert_eq!(
        metrics.counter_where("wide", &[("zone", "東京"), ("reason", "café } \"group\"")]),
        CounterObservation::Measured(4)
    );
    assert_eq!(
        metrics.counter_by_label("wide", "reason")["café } \"group\""],
        CounterObservation::Measured(4)
    );
    assert_eq!(
        metrics.sum_where("wide", r#"reason="café } \"group\""}"#),
        Some(4.0)
    );
    for raw in [
        r#"wide{reason="matched",b="2",c="3",d="4",e="5",b="6"} 4"#,
        r#"wide{reason="matched",b="2",c="3",d="4",e="5",f="bad\q"} 4"#,
    ] {
        let metrics = PrometheusMetrics::parse(&format!("{raw}\ncontrol{{reason=\"ok\"}} 2"));
        let invalid = CounterObservation::Invalid(CounterInvalid::Labels);
        assert_eq!(
            metrics.counter_where("wide", &[("reason", "matched")]),
            invalid
        );
        assert_eq!(
            metrics.counter_by_label("wide", "reason"),
            BTreeMap::from([(String::new(), invalid)])
        );
        assert_eq!(metrics.sum("wide"), Some(4.0));
        assert_eq!(
            metrics.counter_where("control", &[("reason", "ok")]),
            CounterObservation::Measured(2)
        );
    }
    for raw in [
        r#"fam{tier="llm",tier="other"} 0"#,
        r#"fam{tier="llm} 0"#,
        r#"fam{tier="llm"}0"#,
        r#"fam{tier="llm"} nope 123"#,
    ] {
        assert!(
            matches!(
                PrometheusMetrics::parse(raw).counter_where("fam", &[("tier", "llm")]),
                CounterObservation::Invalid(_)
            ),
            "{raw}"
        );
    }
}

#[test]
fn counter_reason_groups_preserve_invalid_members() {
    let metrics = PrometheusMetrics::parse("fam{reason=\"bad\",shard=\"0\"} -1\nfam{reason=\"bad\",shard=\"1\"} 1\nfam{reason=\"good\"} 4\nfam{reason=\"fraction\"} 0.5\nfam{reason=\"fraction\"} 0.5\n");
    let groups = metrics.counter_by_label("fam", "reason");
    assert!(matches!(groups["bad"], CounterObservation::Invalid(_)));
    assert!(matches!(groups["fraction"], CounterObservation::Invalid(_)));
    assert_eq!(groups["good"], CounterObservation::Measured(4));
}

const SAMPLE: &str = "\
# HELP brain_wal_size_bytes Total bytes across the shard's WAL segment files.
# TYPE brain_wal_size_bytes gauge
brain_wal_size_bytes{shard=\"0\"} 268435456
brain_wal_size_bytes{shard=\"1\"} 1024
# TYPE process_memory_resident_bytes gauge
process_memory_resident_bytes 524288000
brain_arena_slots_used{shard=\"0\"} 25
";

#[test]
fn sums_labeled_family_across_shards() {
    let m = PrometheusMetrics::parse(SAMPLE);
    assert_eq!(m.sum("brain_wal_size_bytes"), Some(268_435_456.0 + 1024.0));
    assert_eq!(m.sum("brain_arena_slots_used"), Some(25.0));
}

#[test]
fn reads_scalar_gauge() {
    let m = PrometheusMetrics::parse(SAMPLE);
    assert_eq!(m.get("process_memory_resident_bytes"), Some(524_288_000.0));
}

#[test]
fn absent_family_is_none() {
    let m = PrometheusMetrics::parse(SAMPLE);
    assert_eq!(m.sum("brain_nonexistent"), None);
    assert_eq!(m.get("brain_nonexistent"), None);
}

#[test]
fn ignores_comments_and_headers() {
    let m = PrometheusMetrics::parse("HTTP/1.1 200 OK\r\n# a comment\nfoo 1\n");
    assert_eq!(m.get("foo"), Some(1.0));
}

#[test]
fn has_prefix_matches_family_prefix() {
    let m = PrometheusMetrics::parse(SAMPLE);
    assert!(m.has_prefix("brain_wal_"));
    assert!(m.has_prefix("brain_arena_"));
    assert!(!m.has_prefix("brain_worker_"));
    let fams = m.families_with_prefix("brain_");
    assert!(fams.contains(&"brain_wal_size_bytes".to_string()));
    assert!(fams.contains(&"brain_arena_slots_used".to_string()));
}

#[test]
fn gauge_queries_and_family_presence_share_sample_validity() {
    let family = "brain_worker_pending_work";
    let prefix = "brain_worker_";
    let selector = r#"class="ingest""#;
    let invalid_sample = CounterObservation::Invalid(CounterInvalid::Sample);
    let invalid_labels = CounterObservation::Invalid(CounterInvalid::Labels);
    for (suffix, gauge, counter) in [
        ("", None, invalid_sample),
        (r#"{class="ingest"} broken"#, None, invalid_sample),
        (r#"{class="ingest"} 2 broken"#, None, invalid_sample),
        (
            r#"{class="ingest"} 2 1700000000000 trailing"#,
            None,
            invalid_sample,
        ),
        (r#" {class="ingest"}"#, None, invalid_sample),
        (r#" {class="ingest"} broken"#, None, invalid_sample),
        (r#" {class="ingest"} 4 broken"#, None, invalid_sample),
        (
            r#" {class="ingest"} 4"#,
            Some(4.0),
            CounterObservation::Measured(4),
        ),
        (
            "\t\u{2003}{class=\"ingest\"} 5",
            Some(5.0),
            CounterObservation::Measured(5),
        ),
        (r#"{class="ingest"}0"#, None, invalid_sample),
        (
            r#"{class="ingest"} 0"#,
            Some(0.0),
            CounterObservation::Measured(0),
        ),
        (
            r#"{class="ingest"} 2 1700000000000"#,
            Some(2.0),
            CounterObservation::Measured(2),
        ),
        (r#"{class="ingest"} -2.5"#, Some(-2.5), invalid_sample),
        (
            r#"{class="ingest",class="other"} 4"#,
            Some(4.0),
            invalid_labels,
        ),
    ] {
        let metrics = PrometheusMetrics::parse(&format!("{family}{suffix}"));
        let groups = gauge
            .map(|value| BTreeMap::from([("ingest".to_owned(), value)]))
            .unwrap_or_default();
        let families = if gauge.is_some() {
            vec![family.to_owned()]
        } else {
            Vec::new()
        };
        assert_eq!(metrics.get(family), gauge, "{suffix}");
        assert_eq!(metrics.sum(family), gauge, "{suffix}");
        assert_eq!(metrics.sum_where(family, selector), gauge, "{suffix}");
        assert_eq!(metrics.sum_by_label(family, "class"), groups, "{suffix}");
        assert_eq!(metrics.has_prefix(prefix), gauge.is_some(), "{suffix}");
        assert_eq!(metrics.families_with_prefix(prefix), families, "{suffix}");
        assert_eq!(metrics.counter(family), counter, "{suffix}");
        if let CounterObservation::Measured(_) = counter {
            assert_eq!(
                metrics.counter_where(family, &[("class", "ingest")]),
                counter,
                "{suffix}"
            );
            assert_eq!(
                metrics.counter_by_label(family, "class").get("ingest"),
                Some(&counter),
                "{suffix}"
            );
        }
    }
}

#[test]
fn metrics_addr_uses_env_port_default() {
    // No env set: default metrics port applies.
    let a = metrics_addr("127.0.0.1:9090".parse().unwrap(), &Environment::empty());
    assert_eq!(a.port(), DEFAULT_METRICS_PORT);
    assert_eq!(a.ip().to_string(), "127.0.0.1");
}

/// A label name must match at a boundary. `reason` and `drop_reason` share
/// a suffix, and keying a breakdown off whichever appears first in the
/// label text yields groups that look plausible and are wrong.
#[test]
fn a_label_name_does_not_match_inside_a_longer_name() {
    let m = PrometheusMetrics::parse(
        "fam{drop_reason=\"wrong\",reason=\"right\"} 3\nfam{drop_reason=\"only\"} 5\n",
    );
    let by = m.sum_by_label("fam", "reason");
    assert_eq!(by.get("right"), Some(&3.0), "{by:?}");
    assert_eq!(
        by.get("wrong"),
        None,
        "matched inside `drop_reason`: {by:?}"
    );
    // The second sample carries no `reason` at all, so it groups under the
    // empty string and a total over the map still reconciles with `sum`.
    assert_eq!(by.get(""), Some(&5.0), "{by:?}");
    assert_eq!(by.values().sum::<f64>(), m.sum("fam").unwrap());
}
