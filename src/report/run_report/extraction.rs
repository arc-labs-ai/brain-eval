//! Server-wide extraction observations and their metric availability.

use crate::client::metrics::PrometheusMetrics;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(tag = "availability", rename_all = "snake_case")]
enum DropObservation {
    #[default]
    Unobserved,
    Partial {
        known: u64,
        observed_families: usize,
    },
    Measured {
        value: u64,
    },
    Unrepresentable {
        families: [Option<u64>; 3],
    },
}

impl DropObservation {
    fn from_families(families: [Option<u64>; 3]) -> Self {
        let observed = families.iter().flatten().count();
        let Some(value) = families
            .iter()
            .flatten()
            .try_fold(0_u64, |sum, value| sum.checked_add(*value))
        else {
            return Self::Unrepresentable { families };
        };
        match observed {
            0 => Self::Unobserved,
            3 => Self::Measured { value },
            _ => Self::Partial {
                known: value,
                observed_families: observed,
            },
        }
    }

    fn is_measured(&self) -> bool {
        matches!(self, Self::Measured { .. })
    }

    fn is_observed(&self) -> bool {
        !matches!(self, Self::Unobserved)
    }

    fn is_unrepresentable(&self) -> bool {
        matches!(self, Self::Unrepresentable { .. })
    }

    fn positive(&self) -> bool {
        match self {
            Self::Unobserved => false,
            Self::Partial { known, .. } => *known > 0,
            Self::Measured { value } => *value > 0,
            Self::Unrepresentable { families } => families.iter().flatten().any(|value| *value > 0),
        }
    }

    fn description(&self) -> String {
        match self {
            Self::Unobserved => "unobserved".to_owned(),
            Self::Partial {
                known,
                observed_families,
            } => {
                format!("at least {known} (partial: {observed_families}/3 drop families observed)")
            }
            Self::Measured { value } => value.to_string(),
            Self::Unrepresentable { families } => format!(
                "unrepresentable (drop total overflow; apply={}, enqueue={}, schema={})",
                observed(families[0]),
                observed(families[1]),
                observed(families[2])
            ),
        }
    }
}

/// A single scrape's extraction counters, with missing observations retained.
///
/// Counters are cumulative and server-wide, not per-conversation deltas.
/// Missing series are unknown; a measured zero requires an explicit sample.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExtractionHealth {
    tier_ran_pattern: Option<u64>,
    tier_ran_classifier: Option<u64>,
    tier_ran_llm: Option<u64>,
    tier_failed: Option<u64>,
    #[serde(default)]
    dropped: DropObservation,
    #[serde(default)]
    dropped_by_reason: BTreeMap<String, Option<u64>>,
    entities: Option<u64>,
    statements: Option<u64>,
    relations: Option<u64>,
}

fn observed(value: Option<u64>) -> String {
    value.map_or_else(|| "unobserved".to_owned(), |value| value.to_string())
}

impl ExtractionHealth {
    const TIER_RUNS: &'static str = "brain_extractor_tier_runs_total";
    const ITEMS_WRITTEN: &'static str = "brain_extractor_items_written_total";

    /// Project one parsed scrape without replacing missing series with zero.
    #[must_use]
    pub fn from_metrics(metrics: &PrometheusMetrics) -> Self {
        let ran = |tier: &str| {
            metrics
                .counter_where(Self::TIER_RUNS, &[("tier", tier), ("status", "ran")])
                .value()
        };
        let item = |kind: &str| {
            metrics
                .counter_where(Self::ITEMS_WRITTEN, &[("item_kind", kind)])
                .value()
        };
        Self {
            tier_ran_pattern: ran("pattern"),
            tier_ran_classifier: ran("classifier"),
            tier_ran_llm: ran("llm"),
            tier_failed: metrics
                .counter_where(Self::TIER_RUNS, &[("status", "failed")])
                .value(),
            dropped: DropObservation::from_families([
                metrics
                    .counter("brain_extractor_apply_dropped_total")
                    .value(),
                metrics.counter("brain_extractor_drops_total").value(),
                metrics
                    .counter("brain_extractor_schema_filtered_total")
                    .value(),
            ]),
            dropped_by_reason: metrics
                .counter_by_label("brain_extractor_apply_dropped_total", "reason")
                .into_iter()
                .map(|(reason, value)| (reason, value.value()))
                .collect(),
            entities: item("entity"),
            statements: item("statement"),
            relations: item("relation"),
        }
    }

    /// Replace the snapshot when the scrape contains extraction evidence.
    pub fn record_observation(latest: &mut Option<Self>, metrics: &PrometheusMetrics) {
        let health = Self::from_metrics(metrics);
        if health.any_observed() {
            *latest = Some(health);
        }
    }

    fn leaves(&self) -> [Option<u64>; 7] {
        [
            self.tier_ran_pattern,
            self.tier_ran_classifier,
            self.tier_ran_llm,
            self.tier_failed,
            self.entities,
            self.statements,
            self.relations,
        ]
    }

    fn complete(&self) -> bool {
        self.leaves().iter().all(Option::is_some) && self.dropped.is_measured()
    }

    fn any_observed(&self) -> bool {
        self.leaves().iter().any(Option::is_some) || self.dropped.is_observed()
    }

    /// Shared summary caveat; complete healthy observations need no warning.
    #[must_use]
    pub fn caveat(&self) -> Option<String> {
        if !self.any_observed() {
            return Some(
                "extraction metrics were not observed; extraction health is unknown".to_owned(),
            );
        }
        if self.complete() && !self.dropped.positive() && self.tier_failed == Some(0) {
            return None;
        }
        let availability = if self.complete() {
            ""
        } else if self.dropped.is_unrepresentable() {
            "extraction metrics incomplete; "
        } else {
            "extraction metrics partially observed; "
        };
        Some(format!("{availability}{} item(s) dropped and {} tier failure(s) over {} LLM-tier run(s); \
            dropped input never became retrievable graph, which caps recall before the read path is reached",
            self.dropped.description(), observed(self.tier_failed), observed(self.tier_ran_llm)))
    }

    /// Labeled apply-pass reasons cover a subset of drops. A missing count is unobserved.
    pub fn apply_drop_reasons(&self) -> impl Iterator<Item = (&str, Option<u64>)> + '_ {
        self.dropped_by_reason
            .iter()
            .filter(|(reason, _)| !reason.is_empty())
            .map(|(reason, count)| (reason.as_str(), *count))
    }

    /// Apply-pass reasons remain a subset of the independently observed drops.
    #[must_use]
    pub fn drop_reason_note(&self) -> Option<String> {
        if self.dropped_by_reason.is_empty() {
            return None;
        }
        let reasons = self
            .dropped_by_reason
            .iter()
            .map(|(reason, count)| format!("{reason} {}", observed(*count)))
            .collect::<Vec<_>>()
            .join(", ");
        Some(format!("apply-pass drop reasons: {reasons} (a subset of the dropped total; enqueue and schema-filter drops carry no reason label)"))
    }

    /// The staged WRITE health tag, distinguishing unknown and measured zero.
    #[must_use]
    pub fn health_tag(&self) -> String {
        if !self.any_observed() {
            return " | extraction metrics unobserved".to_owned();
        }
        let availability = if self.complete() {
            ""
        } else if self.dropped.is_unrepresentable() {
            " | extraction metrics incomplete"
        } else {
            " | extraction metrics partial"
        };
        format!(
            " | tiers ran pattern={} classifier={} llm={}; failed={} | dropped={}{}",
            observed(self.tier_ran_pattern),
            observed(self.tier_ran_classifier),
            observed(self.tier_ran_llm),
            observed(self.tier_failed),
            self.dropped.description(),
            availability
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full_zero() -> &'static str {
        "brain_extractor_tier_runs_total{tier=\"pattern\",status=\"ran\"} 0\n\
brain_extractor_tier_runs_total{tier=\"classifier\",status=\"ran\"} 0\n\
brain_extractor_tier_runs_total{tier=\"llm\",status=\"ran\"} 0\n\
brain_extractor_tier_runs_total{tier=\"llm\",status=\"failed\"} 0\n\
brain_extractor_apply_dropped_total 0\nbrain_extractor_drops_total 0\nbrain_extractor_schema_filtered_total 0\n\
brain_extractor_items_written_total{item_kind=\"entity\"} 0\n\
brain_extractor_items_written_total{item_kind=\"statement\"} 0\n\
brain_extractor_items_written_total{item_kind=\"relation\"} 0\n"
    }

    #[test]
    fn multiseries_invalid_constituents_never_become_measured() {
        for selector in [
            "brain_extractor_tier_runs_total{tier=\"pattern\",status=\"ran\"}",
            "brain_extractor_tier_runs_total{tier=\"classifier\",status=\"ran\"}",
            "brain_extractor_tier_runs_total{tier=\"llm\",status=\"ran\"}",
            "brain_extractor_tier_runs_total{tier=\"llm\",status=\"failed\"}",
            "brain_extractor_apply_dropped_total{reason=\"invalid\"}",
            "brain_extractor_drops_total",
            "brain_extractor_schema_filtered_total",
            "brain_extractor_items_written_total{item_kind=\"entity\"}",
            "brain_extractor_items_written_total{item_kind=\"statement\"}",
            "brain_extractor_items_written_total{item_kind=\"relation\"}",
        ] {
            for (first, second) in [
                ("-1", "1"),
                ("0.5", "0.5"),
                ("18446744073709551615", "1"),
                ("not-a-number", "1"),
            ] {
                let health = ExtractionHealth::from_metrics(&PrometheusMetrics::parse(&format!(
                    "{}{selector} {first}\n{selector} {second}\n",
                    full_zero()
                )));
                assert!(!health.complete(), "{selector}: {first}/{second}");
                assert!(health.caveat().is_some());
                assert!(health.health_tag().contains("partial"));
                if selector.contains("apply_dropped") {
                    assert_eq!(health.apply_drop_reasons().next(), Some(("invalid", None)));
                    assert!(health
                        .drop_reason_note()
                        .unwrap()
                        .contains("invalid unobserved"));
                }
                let json = serde_json::to_value(&health).unwrap();
                let restored: ExtractionHealth = serde_json::from_value(json.clone()).unwrap();
                assert_eq!(serde_json::to_value(restored).unwrap(), json);
            }
        }
    }

    #[test]
    fn missing_and_unrelated_scrapes_remain_unobserved() {
        for scrape in ["", "process_memory_resident_bytes 42\n"] {
            let health = ExtractionHealth::from_metrics(&PrometheusMetrics::parse(scrape));
            assert!(!health.any_observed());
            assert!(health.caveat().unwrap().contains("unknown"));
            assert!(!health.health_tag().contains("=0"));
            let json = serde_json::to_value(&health).unwrap();
            assert!(json["tier_failed"].is_null());
            assert_eq!(json["dropped"]["availability"], "unobserved");
        }
    }

    #[test]
    fn partial_drop_total_is_an_explicit_lower_bound() {
        let health = ExtractionHealth::from_metrics(&PrometheusMetrics::parse(
            "brain_extractor_apply_dropped_total{reason=\"subject_unresolved\"} 2\n",
        ));
        assert!(matches!(
            health.dropped,
            DropObservation::Partial {
                known: 2,
                observed_families: 1
            }
        ));
        assert!(health.health_tag().contains("at least 2"));
        assert!(health.caveat().unwrap().contains("partially observed"));
        assert_eq!(
            health.apply_drop_reasons().next(),
            Some(("subject_unresolved", Some(2)))
        );
        assert!(health
            .drop_reason_note()
            .unwrap()
            .contains("subject_unresolved 2"));
        assert_eq!(
            serde_json::to_value(&health).unwrap()["dropped"]["availability"],
            "partial"
        );
    }

    #[test]
    fn apply_drop_reasons_preserve_measured_zero() {
        let health = ExtractionHealth::from_metrics(&PrometheusMetrics::parse(
            "brain_extractor_apply_dropped_total 0\n\
             brain_extractor_apply_dropped_total{reason=\"subject_unresolved\"} 0\n",
        ));
        let mut reasons = health.apply_drop_reasons();
        assert_eq!(reasons.next(), Some(("subject_unresolved", Some(0))));
        assert_eq!(reasons.next(), None);
    }

    #[test]
    fn measured_zero_is_clean_and_serializes_as_observed() {
        let health = ExtractionHealth::from_metrics(&PrometheusMetrics::parse(full_zero()));
        assert_eq!(health.apply_drop_reasons().next(), None);
        assert!(health.complete());
        assert!(health.caveat().is_none());
        assert!(health.health_tag().contains("failed=0 | dropped=0"));
        let json = serde_json::to_value(&health).unwrap();
        assert_eq!(json["tier_failed"], 0);
        assert_eq!(json["dropped"]["availability"], "measured");
        let restored: ExtractionHealth = serde_json::from_value(json).unwrap();
        assert!(restored.caveat().is_none());
    }

    #[test]
    fn unrepresentable_drop_totals_preserve_partial_and_full_components() {
        for (scrape, families) in [
            ("brain_extractor_apply_dropped_total 9223372036854775808\nbrain_extractor_drops_total 9223372036854775808\n",
             [Some(1_u64 << 63), Some(1_u64 << 63), None]),
            ("brain_extractor_apply_dropped_total 9223372036854775808\nbrain_extractor_drops_total 9223372036854775808\nbrain_extractor_schema_filtered_total 1\n",
             [Some(1_u64 << 63), Some(1_u64 << 63), Some(1)]),
        ] {
            let health = ExtractionHealth::from_metrics(&PrometheusMetrics::parse(scrape));
            assert!(matches!(health.dropped, DropObservation::Unrepresentable { families: actual } if actual == families));
            assert!(health.caveat().unwrap().contains("incomplete"));
            assert!(health.health_tag().contains("unrepresentable"));
            let json = serde_json::to_value(&health).unwrap();
            assert_eq!(json["dropped"]["availability"], "unrepresentable");
            assert_eq!(json["dropped"]["families"], serde_json::json!(families));
            let restored: ExtractionHealth = serde_json::from_value(json.clone()).unwrap();
            assert_eq!(serde_json::to_value(restored).unwrap(), json);
        }
        assert!(matches!(
            DropObservation::from_families([Some(u64::MAX), Some(1), None]),
            DropObservation::Unrepresentable {
                families: [Some(u64::MAX), Some(1), None]
            }
        ));
    }

    #[test]
    fn invalid_counter_values_are_unobserved_not_zero() {
        for invalid in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -1.0,
            0.5,
            u64::MAX as f64,
        ] {
            let scrape = format!("brain_extractor_tier_runs_total{{tier=\"pattern\",status=\"ran\"}} {invalid}\nbrain_extractor_apply_dropped_total {invalid}\n");
            let health = ExtractionHealth::from_metrics(&PrometheusMetrics::parse(&scrape));
            assert_eq!(health.tier_ran_pattern, None);
            assert!(matches!(health.dropped, DropObservation::Unobserved));
            assert!(!health.health_tag().contains("=0"));
        }
    }

    #[test]
    fn extraction_health_reads_labeled_counters() {
        let scrape = full_zero()
            .replace(
                "tier=\"pattern\",status=\"ran\"} 0",
                "tier=\"pattern\",status=\"ran\"} 4",
            )
            .replace(
                "tier=\"classifier\",status=\"ran\"} 0",
                "tier=\"classifier\",status=\"ran\"} 2",
            )
            .replace(
                "tier=\"llm\",status=\"ran\"} 0",
                "tier=\"llm\",status=\"ran\"} 3",
            )
            .replace("status=\"failed\"} 0", "status=\"failed\"} 1")
            .replace(
                "brain_extractor_apply_dropped_total 0",
                "brain_extractor_apply_dropped_total{reason=\"subject_unresolved\"} 2",
            );
        let health = ExtractionHealth::from_metrics(&PrometheusMetrics::parse(&scrape));
        assert_eq!(health.tier_ran_pattern, Some(4));
        assert_eq!(health.tier_ran_classifier, Some(2));
        assert_eq!(health.tier_ran_llm, Some(3));
        assert_eq!(health.tier_failed, Some(1));
        assert!(matches!(
            health.dropped,
            DropObservation::Measured { value: 2 }
        ));
        assert!(health.caveat().unwrap().contains("2 item(s) dropped"));
    }
}

#[cfg(test)]
mod resolved_metrics_tests {
    use std::time::Duration;

    use reqwest::{Client, Url};

    use super::ExtractionHealth;
    use crate::client::drain::{
        observe_write_path_with_limits, DrainLimits, DrainOutcome, DrainVerdict,
    };
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    const GAUGE: &str = "brain_worker_pending_work{worker=\"extractor\"} 0\n";
    const LLM: &str = "brain_extractor_tier_runs_total{tier=\"llm\",status=\"ran\"} 7\n";
    const EXACT: u64 = 9_007_199_254_740_993;

    async fn observe_responses<const N: usize>(
        responses: [(&str, &str); N],
    ) -> (DrainOutcome, Option<ExtractionHealth>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind metrics stub");
        let addr = listener.local_addr().expect("metrics stub address");
        let url = Url::parse(&format!("http://{addr}/eval-metrics")).expect("metrics URL");
        let serve = async {
            for (status, body) in responses {
                let (stream, _) = listener.accept().await.expect("accept scrape");
                let mut stream = BufReader::new(stream);
                let mut line = String::new();
                stream.read_line(&mut line).await.expect("request line");
                assert_eq!(line, "GET /eval-metrics HTTP/1.1\r\n");
                loop {
                    line.clear();
                    assert_ne!(stream.read_line(&mut line).await.expect("header"), 0);
                    if line == "\r\n" {
                        break;
                    }
                }
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len(),
                );
                stream
                    .get_mut()
                    .write_all(response.as_bytes())
                    .await
                    .expect("reply to scrape");
            }
        };
        let mut extraction = None;
        let observe = observe_write_path_with_limits(
            Client::builder()
                .no_proxy()
                .build()
                .expect("metrics client"),
            &url,
            "test",
            DrainLimits {
                interval: Duration::from_millis(1),
                stable_polls: 2,
                min_wait: Duration::ZERO,
                max_wait: Duration::from_secs(5),
                plateau_window: Duration::from_millis(20),
                hype_quiet_polls: 2,
            },
            None,
            |sample| ExtractionHealth::record_observation(&mut extraction, sample),
        );
        let ((), outcome) = tokio::time::timeout(Duration::from_secs(6), async {
            tokio::join!(serve, observe)
        })
        .await
        .expect("finish the finite metrics exchange");
        (outcome, extraction)
    }

    #[tokio::test]
    async fn settled_observation_keeps_exact_counts_from_the_terminal_scrape() {
        let body = format!(
            "{GAUGE}brain_extractor_items_written_total{{item_kind=\"entity\"}} {EXACT}\n\
             brain_statement_embed_rows_embedded_total 0\n"
        );
        let initial = format!("{GAUGE}{LLM}");
        let (outcome, health) = observe_responses([("200 OK", &initial), ("200 OK", &body)]).await;
        assert_eq!(outcome.verdict, DrainVerdict::QueuesEmpty);
        assert!(outcome.stats.flushed);
        assert_eq!(outcome.stats.extractor_items_written, Some(EXACT));
        assert_eq!(outcome.stats.statement_rows_embedded, Some(0));
        let health = health.expect("terminal extraction");
        let health = serde_json::to_value(health).expect("serialize extraction health");
        assert_eq!(health["entities"], EXACT);
        assert!(health["statements"].is_null());
        assert!(health["tier_ran_llm"].is_null());
    }

    #[tokio::test]
    async fn gauge_only_terminal_scrape_settles_and_preserves_extraction() {
        let initial =
            format!("{GAUGE}brain_extractor_items_written_total{{item_kind=\"entity\"}} 0\n");
        let (outcome, health) = observe_responses([("200 OK", &initial), ("200 OK", GAUGE)]).await;
        assert_eq!(outcome.verdict, DrainVerdict::QueuesEmpty);
        assert!(outcome.stats.flushed);
        let stats = serde_json::to_value(&outcome.stats).expect("serialize drain");
        assert!(stats["extractor_items_written"].is_null());
        assert!(stats["statement_rows_embedded"].is_null());
        let health = health.expect("earlier extraction");
        let health = serde_json::to_value(health).expect("serialize extraction health");
        assert_eq!(health["entities"], 0);
    }

    #[tokio::test]
    async fn failed_followup_leaves_settlement_unobserved_and_keeps_the_usable_sample() {
        let initial =
            format!("{GAUGE}brain_extractor_items_written_total{{item_kind=\"entity\"}} 2\n");
        let (outcome, health) =
            observe_responses([("200 OK", &initial), ("503 Service Unavailable", "")]).await;
        assert_eq!(outcome.verdict, DrainVerdict::Unobserved);
        assert!(!outcome.stats.flushed);
        assert_eq!(outcome.stats.extractor_items_written, None);
        let health = health.expect("earlier extraction");
        let health = serde_json::to_value(health).expect("serialize extraction health");
        assert_eq!(health["entities"], 2);
    }

    #[tokio::test]
    async fn extraction_only_response_preserves_health_without_settlement() {
        let (outcome, health) = observe_responses([("200 OK", LLM)]).await;
        assert_eq!(outcome.verdict, DrainVerdict::Unobserved);
        assert!(!outcome.stats.flushed);
        assert_eq!(outcome.stats.extractor_items_written, None);
        assert_eq!(outcome.stats.statement_rows_embedded, None);
        let health = serde_json::to_value(health.expect("LLM extraction observation"))
            .expect("serialize extraction health");
        assert_eq!(health["tier_ran_llm"], 7);
    }

    #[tokio::test]
    async fn irrelevant_followup_leaves_settlement_unobserved_and_preserves_extraction() {
        let initial = format!("{GAUGE}{LLM}");
        let (outcome, health) =
            observe_responses([("200 OK", &initial), ("200 OK", "unrelated_metric 1\n")]).await;
        assert_eq!(outcome.verdict, DrainVerdict::Unobserved);
        let health = serde_json::to_value(health.expect("earlier extraction"))
            .expect("serialize extraction health");
        assert_eq!(health["tier_ran_llm"], 7);
    }

    #[tokio::test]
    async fn successful_response_without_write_metrics_is_unobserved() {
        let (outcome, health) = observe_responses([("200 OK", "unrelated_metric 1\n")]).await;
        assert_eq!(outcome.verdict, DrainVerdict::Unobserved);
        assert!(!outcome.stats.flushed);
        assert_eq!(outcome.stats.extractor_items_written, None);
        assert_eq!(outcome.stats.statement_rows_embedded, None);
        assert!(health.is_none());
    }
}
