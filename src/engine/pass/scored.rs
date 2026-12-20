//! A read pass's scoring: rows restored to question order, each arm's
//! metrics, the measured arm bracketed by the floor and ceiling arms, the
//! summary report, the write-side evidence, and the exhaustive run report.
//! A recorded corpus is published last, carrying the drain the run observed.

use std::time::{SystemTime, UNIX_EPOCH};

use super::executed::Read;
use super::read::ReadLedger;
use super::{assembly_refused, CorpusLedger, RunPass, WriteLedger};
use crate::bench::config::EvalArm;
use crate::bench::core::benchmark::EvalError;
use crate::bench::core::outcome::QuestionResult;
use crate::bench::report::run_report::{
    ConversationWrite, ExtractionHealth, FailureAttribution, QuestionRecord, ReadReport,
    RunMetadata, RunMode, RunReport, WriteReport,
};
use crate::bench::report::shape::{
    measured_at_or_below_floor, ArmReport, BenchmarkReport, CapabilityBracket, ContractEvidence,
    DerivationObservations, IngestObservations, TaskCompleteness,
};
use crate::bench::score::metrics::compute_full_metrics;
use crate::bench::score::stats::{aggregate_stage_latency, StageLatencySample};
use crate::client::drain::{drain_write_path_declared, observe_write_path_with_scrapes};
use crate::client::metrics::PrometheusMetrics;
use crate::engine::access::RunAccess;
use crate::engine::assemble::{
    bracket_metric, bracket_value, incomplete_derivation_counts, metrics_for_arm,
    restore_instance_order,
};
use crate::run::Phase;

impl<'run> RunPass<'run, Read<'run>> {
    /// Score the pass and assemble its summary and run reports.
    ///
    /// # Errors
    /// Refuses report assembly the evidence does not support, a journal
    /// write failure and a corpus record that cannot be published.
    pub async fn score(self) -> Result<(BenchmarkReport, RunReport), EvalError> {
        let Self { run, state } = self;
        let runner = run.runner();
        let config = &runner.config;
        let Read {
            mut meta,
            mut ledger,
            written,
            read,
            serial_latency,
            read_concurrency,
            read_only,
            drain_metrics_addr,
        } = state;
        let WriteLedger {
            declared_stages,
            ingested_any,
            failed_conversations,
            failure_cause,
            lifecycle_observed,
            server_version,
            failed_records,
        } = written;
        let ReadLedger {
            mut conversation_writes,
            write_counts,
            latency_samples: _,
            measured,
            skipped_records,
            mut arm_results,
            grading,
        } = read;
        let instances = run.dataset().instances();
        let mut question_records: Vec<QuestionRecord> = Vec::with_capacity(instances.len());
        let mut question_results: Vec<QuestionResult> = Vec::with_capacity(instances.len());
        for record in failed_records {
            question_results.push(record.result.clone());
            question_records.push(record);
        }
        if meta.server_version.starts_with("unknown") {
            meta = meta
                .with_server_version(server_version)
                .map_err(assembly_refused)?;
        }
        runner.phase(Phase::Scoring).await?;
        conversation_writes.sort_by(|a, b| a.conversation_id.cmp(&b.conversation_id));
        let mut measured_metrics =
            (!measured.is_empty()).then(|| metrics_for_arm(measured.results(), &write_counts));
        let mut merged = measured
            .into_rows()
            .chain(skipped_records.into_iter().map(|(idx, record)| {
                let result = record.result.clone();
                (idx, record, result)
            }))
            .collect::<Vec<_>>();
        restore_instance_order(&mut merged, |(idx, _, _)| *idx);
        for (_, record, result) in merged {
            question_records.push(record);
            question_results.push(result);
        }

        // A run where the judge fell back to its heuristic can never look
        // fully LLM-judged, and grading spend is the per-question sum: a
        // repeated run shares one grader across every pass.
        meta.judge_heuristic_fallbacks = grading.heuristic_fallbacks();
        meta = meta
            .with_grading_tokens(grading.total())
            .map_err(assembly_refused)?;

        let mut arm_reports = Vec::new();
        for arm in &config.arms {
            let metrics = if *arm == EvalArm::Measured {
                measured_metrics.take()
            } else {
                arm_results
                    .remove(arm)
                    .map(|results| metrics_for_arm(&results, &write_counts))
            };
            if let Some(metrics) = metrics {
                arm_reports.push(ArmReport {
                    arm: *arm,
                    metrics,
                    brackets: Vec::new(),
                });
            }
        }
        let metrics = ArmReport::headline(&arm_reports).map_or_else(
            || compute_full_metrics(&question_results, &write_counts),
            |a| a.metrics.clone(),
        );
        let contract = ContractEvidence::from_results(&question_results, config.max_results);
        let expected_ids = instances
            .iter()
            .map(|instance| instance.question_id.clone())
            .collect::<Vec<_>>();
        let derivation = incomplete_derivation_counts(&conversation_writes);
        let completeness = TaskCompleteness::from_observations(
            &expected_ids,
            &question_results,
            IngestObservations::new(failed_conversations, failure_cause),
            DerivationObservations::new(
                derivation.failed(),
                derivation.timed_out(),
                derivation.unobserved(),
            )
            .map_err(|error| {
                EvalError::Pipeline(format!("derivation observations refused: {error}"))
            })?,
        );
        meta = meta
            .with_execution_evidence(contract, completeness)
            .map_err(assembly_refused)?;
        let brackets = capability_brackets(&arm_reports, config.retrieval_only);
        if let Some(measured) = arm_reports.iter_mut().find(|a| a.arm == EvalArm::Measured) {
            measured.record_capability_brackets(brackets);
        }
        let competitors = (runner.competitor_fn)();
        let mut report = BenchmarkReport::build(
            meta,
            metrics,
            competitors.clone(),
            question_results,
            arm_reports,
        )
        .map_err(assembly_refused)?;

        let mut delegated_extraction = None;
        let drain = match &runner.access {
            RunAccess::Delegated { metrics_url, .. } if !read_only && ingested_any => Some(
                observe_write_path_with_scrapes(
                    metrics_url.as_deref(),
                    "all-conversations",
                    declared_stages.as_ref(),
                    |sample| {
                        ExtractionHealth::record_observation(&mut delegated_extraction, sample);
                    },
                )
                .await,
            ),
            RunAccess::Direct if ingested_any => match drain_metrics_addr {
                Some(addr) => Some(
                    drain_write_path_declared(addr, "all-conversations", declared_stages.as_ref())
                        .await,
                ),
                None => None,
            },
            _ => None,
        };
        // Extraction health is a run-level snapshot of cumulative
        // server-wide counters; a delegated run keeps the latest scrape that
        // carried extraction evidence.
        let extraction = if runner.access.delegated() {
            delegated_extraction
        } else if !read_only {
            match drain_metrics_addr {
                Some(addr) => PrometheusMetrics::scrape(addr)
                    .await
                    .ok()
                    .map(|m| ExtractionHealth::from_metrics(&m)),
                None => None,
            }
        } else {
            None
        };
        let run_finished = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let run_meta = RunMetadata::from_parts(
            &report.meta,
            config,
            RunMode::from_config(config),
            run_finished,
        );
        let failure_attribution = FailureAttribution::from_records(&question_records);
        let write = WriteReport {
            summary: report.metrics.write_quality.clone(),
            stage_latency: aggregate_stage_latency(&stage_samples(&conversation_writes)),
            conversations: conversation_writes,
            extraction,
            drain: drain.map(|outcome| outcome.stats),
        };
        report = attach_write_evidence(report, &write, &mut ledger)?;
        let run_report = RunReport::new(
            run_meta,
            write,
            ReadReport {
                per_question: question_records,
                failure_attribution,
                ..ReadReport::default()
            },
            report.metrics.clone(),
            competitors,
        );
        let report = report
            .with_recall_measurement(read_concurrency, serial_latency)
            .with_lifecycle_attestation(lifecycle_observed);
        ledger.publish(&runner.manifest_publisher).await?;
        Ok((report, run_report))
    }
}

/// Where the measured arm falls, per capability, between the floor arm
/// (no memory) and the ceiling arm (the oracle context).
fn capability_brackets(arm_reports: &[ArmReport], retrieval_only: bool) -> Vec<CapabilityBracket> {
    let arm = |which| arm_reports.iter().find(|a| a.arm == which);
    let floor = arm(EvalArm::None);
    let ceiling = arm(EvalArm::Oracle);
    let value_in = |report: Option<&ArmReport>, capability| {
        report.and_then(|a| {
            a.metrics
                .per_capability
                .iter()
                .find(|c| c.capability == capability)
                .and_then(|c| bracket_value(c, retrieval_only))
        })
    };
    arm(EvalArm::Measured)
        .map(|a| &a.metrics)
        .into_iter()
        .flat_map(|m| m.per_capability.iter())
        .filter_map(|measured| {
            let ceiling_value = value_in(ceiling, measured.capability);
            let metric = bracket_metric(measured, retrieval_only)?;
            let measured_value = bracket_value(measured, retrieval_only);
            let floor_value = value_in(floor, measured.capability);
            let position = match (floor_value, ceiling_value) {
                (Some(lo), Some(hi)) if hi > lo => {
                    measured_value.map(|value| ((value - lo) / (hi - lo)).clamp(0.0, 1.0))
                }
                (Some(_), Some(_)) => measured_value.map(|_| 0.0),
                _ => None,
            };
            Some(CapabilityBracket {
                capability: measured.capability,
                metric: Some(metric),
                floor: floor_value,
                measured: measured_value,
                ceiling: ceiling_value,
                at_or_below_floor: measured_value
                    .zip(floor_value)
                    .is_some_and(|(value, lo)| measured_at_or_below_floor(value, lo)),
                position,
            })
        })
        .collect()
}

/// Every write stage's latency over the pass's conversations.
fn stage_samples(conversations: &[ConversationWrite]) -> Vec<StageLatencySample> {
    conversations
        .iter()
        .flat_map(|conversation| {
            conversation.memory_lifecycles.iter().flat_map(|memory| {
                memory.stages.iter().map(|stage| StageLatencySample {
                    stage: stage.name.clone(),
                    latency_us: stage.latency_us,
                    failed: stage.status == "failed",
                    timed_out: stage.status == "timeout",
                })
            })
        })
        .collect()
}

/// Attach the write-side evidence to the summary report and record the
/// drain on the corpus ledger, so both carry the same observation.
fn attach_write_evidence(
    report: BenchmarkReport,
    write: &WriteReport,
    ledger: &mut CorpusLedger,
) -> Result<BenchmarkReport, EvalError> {
    let report = report
        .with_write_stage_latency(write.stage_latency.clone())
        .and_then(|report| report.with_drain(write.drain.clone()))
        .and_then(|report| report.with_extraction(write.extraction.clone()))
        .map_err(assembly_refused)?;
    ledger.record_drain(write.drain.as_ref());
    Ok(report)
}

#[cfg(test)]
mod write_evidence_tests {
    use super::*;
    use crate::bench::config::RepeatScope;
    use crate::bench::report::shape::RepetitionBlockReason;
    use crate::bench::space_manifest::{CorpusFingerprint, SpaceManifest};
    use crate::client::drain::{DrainBarrierStats, DrainVerdict};
    use crate::client::metrics::PrometheusMetrics;

    #[test]
    fn summary_detailed_report_and_manifest_share_unobserved_drain_stats() {
        assert_shared_drain_stats(DrainBarrierStats {
            verdict: Some(DrainVerdict::Unobserved),
            ..DrainBarrierStats::default()
        });
    }

    #[test]
    fn unconfirmed_ack_blocks_fresh_publication_and_preserves_later_extraction_health() {
        assert_shared_drain_stats(DrainBarrierStats::declared_stages_unconfirmed_at_read());
    }

    fn assert_shared_drain_stats(drain: DrainBarrierStats) {
        let verdict = drain.verdict;
        let report = BenchmarkReport::measured_repetition_fixture();
        let manifest = SpaceManifest::new_delegated(
            "fixture",
            CorpusFingerprint {
                benchmark: "fixture".into(),
                namespace: "eval".into(),
                dataset_sha256: String::new(),
                dataset_paths: Vec::new(),
                selector: "all".into(),
                instance_count: 1,
                ingest_repetitions: 1,
            },
        )
        .expect("valid delegated namespace");
        let sample = PrometheusMetrics::parse(
            "brain_extractor_tier_runs_total{tier=\"llm\",status=\"ran\"} 7\n",
        );
        let mut extraction = None;
        ExtractionHealth::record_observation(&mut extraction, &sample);
        let write = WriteReport {
            extraction,
            drain: Some(drain),
            ..WriteReport::default()
        };

        let mut ledger = CorpusLedger::Direct {
            manifest: Box::new(manifest),
            path: std::path::PathBuf::from("unused-manifest.json"),
        };
        let summary =
            attach_write_evidence(report, &write, &mut ledger).expect("attach write evidence");
        let CorpusLedger::Direct { manifest, .. } = ledger else {
            unreachable!("the ledger stays a direct manifest");
        };
        assert!(!summary.meets_publication_bar());
        let repeated = BenchmarkReport::from_repetitions(
            vec![summary.clone(), summary.clone(), summary.clone()],
            0.0,
            RepeatScope::Full,
        )
        .expect("compatible fresh passes");
        let evidence = repeated
            .meta
            .task_completeness
            .repetition_evidence()
            .expect("repetition evidence");
        assert!(evidence.blockers().iter().any(|blocker| {
            matches!(blocker.reason(), RepetitionBlockReason::UnsettledDrain { verdict: recorded }
                if *recorded == verdict)
        }));
        let summary = serde_json::to_value(summary).expect("serialize summary");
        let detailed = serde_json::to_value(write).expect("serialize detailed write evidence");
        let manifest = serde_json::to_value(manifest).expect("serialize manifest");
        assert_eq!(summary["drain"], detailed["drain"]);
        assert_eq!(summary["drain"], manifest["ingest_drain"]);
        assert!(summary["drain"]["extractor_items_written"].is_null());
        assert_eq!(summary["drain"]["flushed"], false);
        assert_eq!(summary["extraction"], detailed["extraction"]);
        assert_eq!(summary["extraction"]["tier_ran_llm"], 7);
        assert!(summary["drain"]["statement_rows_embedded"].is_null());
    }
}
