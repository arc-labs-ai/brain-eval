//! Turning a run's per-question results into its reports: instance ordering,
//! per-arm metrics and capability brackets, the write lifecycle the report
//! publishes, derivation completeness, and the files a run leaves behind.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use tracing::warn;

use crate::bench::config::{ReporterKind, RunConfig};
use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::EvalInstance;
use crate::bench::core::outcome::QuestionResult;
use crate::bench::datasets::ContentDigest;
use crate::bench::report::format::{
    html::write_complete_page,
    text::{write_text_report, TextReporter},
};
use crate::bench::report::run_report::{
    ConversationWrite, MemoryLifecycle, MemoryLifecycleStage, RunReport,
};
use crate::bench::report::shape::{
    BenchmarkReport, CapabilityBracketMetric, DatasetBundle, QuestionCounts,
};
use crate::bench::score::metrics::{compute_full_metrics, ConversationWriteCounts};
use crate::config::{OutputEncoding, Redactor};
use crate::run::Journal;
use brain_db_sdk::wire::types::{StageKind, StageOutcome};

pub async fn publish_reports(
    config: &RunConfig,
    report: BenchmarkReport,
    run_report: RunReport,
    observed: Option<(&Journal, &[EvalInstance])>,
) -> Result<BenchmarkReport, EvalError> {
    let output_dir = config.output_dir.clone();
    let reporters = config.reporters.clone();
    let publication = observed.map(|(journal, instances)| {
        let spaces = instances
            .iter()
            .map(|instance| {
                let space = instance
                    .conversation_id
                    .as_ref()
                    .unwrap_or(&instance.question_id);
                (instance.question_id.clone(), space.clone())
            })
            .collect::<HashMap<_, _>>();
        (journal.clone(), spaces)
    });
    let redactor = publication
        .as_ref()
        .map(|(journal, _)| journal.redactor().clone())
        .unwrap_or_default();
    let report = Arc::new(report);
    let worker_report = Arc::clone(&report);
    let span = tracing::Span::current();
    let capability_block = tokio::task::spawn_blocking(move || {
        span.in_scope(|| {
            write_reports(
                &output_dir,
                &reporters,
                &worker_report,
                &run_report,
                &redactor,
            )?;
            if let Some((journal, spaces)) = &publication {
                journal.publish_items(run_report.read.per_question.iter().map(|record| {
                    let question = &record.result.question_id;
                    let space = spaces.get(question).unwrap_or(question);
                    (space.as_str(), record)
                }))?;
            }
            Ok::<_, std::io::Error>(redactor.text(&TextReporter::capability_block(&worker_report)))
        })
    })
    .await
    .map_err(std::io::Error::other)??;
    let report = Arc::into_inner(report).expect("publication job released its report");
    println!("{capability_block}");
    Ok(report)
}

fn write_reports(
    output_dir: &Path,
    reporters: &[ReporterKind],
    report: &BenchmarkReport,
    run_report: &RunReport,
    redactor: &Redactor,
) -> std::io::Result<()> {
    std::fs::create_dir_all(output_dir)?;
    let stem = format!(
        "{}-{}",
        report.meta.benchmark_id, report.meta.run_started_unix_nanos
    );
    let mut first_error = None;
    for kind in reporters {
        let extension = match kind {
            ReporterKind::Json => "json",
            ReporterKind::Text => "txt",
            ReporterKind::Html => "html",
        };
        let path = output_dir.join(format!("{stem}.{extension}"));
        let write = || -> std::io::Result<()> {
            let file = BufWriter::new(File::create(&path)?);
            let encoding = match kind {
                ReporterKind::Json => OutputEncoding::Json,
                ReporterKind::Text => OutputEncoding::Text,
                ReporterKind::Html => OutputEncoding::Html,
            };
            let mut output = redactor.writer(file, encoding);
            match kind {
                ReporterKind::Json => serde_json::to_writer_pretty(&mut output, report)?,
                ReporterKind::Text => write_text_report(&mut output, report)?,
                ReporterKind::Html => write_complete_page(report, run_report, &mut output)?,
            }
            output.flush()
        };
        let result = write();
        if let Err(error) = result {
            warn!(format = extension, %error, "summary report write failed");
            first_error.get_or_insert(error);
        }
    }

    // The exhaustive run report is always written (independent of the
    // configured summary reporters) — it is the lossless artifact.
    let run_path = output_dir.join(format!("{stem}.run.json"));
    let write_detailed = || -> std::io::Result<()> {
        let file = BufWriter::new(File::create(run_path)?);
        let mut output = redactor.writer(file, OutputEncoding::Json);
        serde_json::to_writer_pretty(&mut output, run_report)?;
        output.flush()
    };
    if let Err(error) = write_detailed() {
        warn!(%error, "run-report write failed");
        first_error.get_or_insert(error);
    }
    first_error.map_or(Ok(()), Err)
}

#[cfg(test)]
mod report_write_tests {
    use super::{publish_reports, BenchmarkReport, EvalError, ReporterKind, RunConfig, RunReport};
    use crate::bench::report::run_report::{
        PlanTrace, QuestionRecord, ReadReport, RunMetadata, RunMode, WriteReport,
    };

    #[tokio::test]
    async fn html_write_failure_is_returned_after_remaining_reports_are_written() {
        let output = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../.work/scratchpad/113-brain-eval-runtime-separation")
            .join(format!("eval-reporter-{}", uuid::Uuid::now_v7()));
        let config = RunConfig::default_for("127.0.0.1:9090".parse().expect("test endpoint"))
            .with_output_dir(output.clone())
            .with_reporters(vec![ReporterKind::Html, ReporterKind::Text]);
        let report = BenchmarkReport::measured_repetition_fixture();
        let run_report = RunReport::new(
            RunMetadata::from_parts(
                &report.meta,
                &config,
                RunMode::Ingest,
                report.meta.run_started_unix_nanos + 1,
            ),
            WriteReport {
                summary: report.metrics.write_quality.clone(),
                ..WriteReport::default()
            },
            ReadReport {
                per_question: vec![QuestionRecord {
                    result: report.per_question[0].clone(),
                    reader_context_tokens: 0,
                    retrieved: Vec::new(),
                    fail_stage: None,
                    recall_trace: None,
                    premise: None,
                    write_settlement: None,
                    plan_trace: Some(PlanTrace {
                        trace_text: "fixture query trace".to_owned(),
                        total_latency_ms: 1.0,
                    }),
                }],
                ..ReadReport::default()
            },
            report.metrics.clone(),
            report.competitors.clone(),
        );
        let stem = format!(
            "{}-{}",
            report.meta.benchmark_id, report.meta.run_started_unix_nanos
        );
        let blocked_destination = output.join(format!("{stem}.html"));
        std::fs::create_dir_all(&blocked_destination).expect("block the HTML file path");

        let expected =
            serde_json::to_value(&run_report).expect("serialize the expected run report");
        let result = publish_reports(&config, report, run_report, None).await;
        let sidecar = std::fs::read(output.join(format!("{stem}.run.json")));
        let text = std::fs::read(output.join(format!("{stem}.txt")));
        let html_is_blocked = blocked_destination.is_dir();
        std::fs::remove_dir_all(output).expect("remove test output");

        assert!(matches!(
            result,
            Err(EvalError::Io(error)) if error.kind() == std::io::ErrorKind::IsADirectory
        ));
        assert!(html_is_blocked);
        assert!(!text
            .expect("remaining summary must still be written")
            .is_empty());
        let written: serde_json::Value =
            serde_json::from_slice(&sidecar.expect("exhaustive sidecar must still be written"))
                .expect("parse the complete sidecar");
        assert_eq!(written, expected);
    }
}

pub fn memory_lifecycle_report(
    lifecycle: &crate::client::harness::MemoryWriteLifecycle,
) -> MemoryLifecycle {
    let synchronous_latency_us = lifecycle
        .stages
        .iter()
        .filter(|stage| MemoryLifecycleStage::is_synchronous(&stage.name))
        .map(|stage| stage.latency_us)
        .sum();
    let async_latency_us = lifecycle
        .stages
        .iter()
        .filter(|stage| !MemoryLifecycleStage::is_synchronous(&stage.name))
        .map(|stage| stage.latency_us)
        .sum();
    // The server reports durations, not stage clock times. These timestamps are
    // client-side composition from issue time plus synchronous stage duration.
    MemoryLifecycle {
        memory_id: lifecycle.memory_id.to_string(),
        lsn: lifecycle.lsn,
        text_sha256: lifecycle.text_sha256.clone(),
        issued_at_unix_nanos: lifecycle.issued_at_unix_nanos,
        returned_at_unix_nanos: lifecycle.returned_at_unix_nanos,
        pending_stages: lifecycle.pending_stages.clone(),
        observed_completions: lifecycle
            .observed_completions
            .iter()
            .map(
                |completion| crate::bench::report::run_report::ObservedStageCompletion {
                    stage_kind: completion.stage_kind,
                    outcome: completion.outcome,
                    observed_at_unix_nanos: completion.observed_at_unix_nanos,
                },
            )
            .collect(),
        journal: lifecycle.journal.clone(),
        fully_written_at_unix_nanos: if lifecycle.lsn == 0 {
            Some(lifecycle.returned_at_unix_nanos)
        } else {
            lifecycle
                .terminal()
                .filter(|entry| {
                    entry.event.state == brain_db_sdk::wire::types::LifecycleState::Settled
                })
                .map(|entry| entry.observed_at_unix_nanos)
        },
        total_latency_us: lifecycle.total_latency_us,
        synchronous_latency_us,
        async_latency_us,
        estimated_async_started_at_unix_nanos: lifecycle
            .issued_at_unix_nanos
            .saturating_add(u128::from(synchronous_latency_us) * 1_000),
        stages: lifecycle
            .stages
            .iter()
            .map(|stage| MemoryLifecycleStage {
                name: stage.name.clone(),
                status: stage.status.clone(),
                latency_us: stage.latency_us,
            })
            .collect(),
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct IncompleteDerivationCounts {
    failed: usize,
    timed_out: usize,
    unobserved: usize,
}

impl IncompleteDerivationCounts {
    /// Failed derivations, distinct from timeouts and missing observations.
    pub fn failed(&self) -> usize {
        self.failed
    }
    /// Derivations explicitly reported timed out.
    pub fn timed_out(&self) -> usize {
        self.timed_out
    }
    /// Pending derivations without their completion observation.
    pub fn unobserved(&self) -> usize {
        self.unobserved
    }

    fn observe(&mut self, lifecycle: &MemoryLifecycle, observation_incomplete: bool) {
        use brain_db_sdk::wire::types::LifecycleState;
        let terminal = lifecycle.journal.iter().rev().find(|entry| {
            matches!(
                entry.event.state,
                LifecycleState::Settled | LifecycleState::Failed { .. }
            )
        });
        if let Some(entry) = terminal {
            if matches!(entry.event.state, LifecycleState::Failed { .. }) {
                self.failed += 1;
            }
            return;
        }
        let failed = lifecycle.observed_completions.iter().any(|completion| {
            completion.stage_kind == StageKind::Extractor
                && completion.outcome == StageOutcome::Failed
        }) || lifecycle
            .stages
            .iter()
            .any(|stage| stage.name.eq_ignore_ascii_case("extractor") && stage.status == "failed");
        let timed_out = lifecycle
            .stages
            .iter()
            .any(|stage| stage.name.eq_ignore_ascii_case("extractor") && stage.status == "timeout");
        let unobserved = lifecycle.pending_stages.iter().any(|stage| {
            *stage == StageKind::Extractor
                && !lifecycle
                    .observed_completions
                    .iter()
                    .any(|completion| completion.stage_kind == StageKind::Extractor)
        });
        if failed {
            self.failed += 1;
        } else if timed_out {
            self.timed_out += 1;
        } else if unobserved || observation_incomplete {
            self.unobserved += 1;
        }
    }
}

pub fn incomplete_derivation_counts(
    conversations: &[ConversationWrite],
) -> IncompleteDerivationCounts {
    let mut counts = IncompleteDerivationCounts::default();
    for conversation in conversations {
        let refusals_before = counts.failed + counts.unobserved;
        for lifecycle in &conversation.memory_lifecycles {
            if lifecycle.lsn != 0
                && conversation
                    .stored_memory_ids
                    .contains(&lifecycle.memory_id)
            {
                counts.observe(lifecycle, conversation.completion_observation_incomplete);
            }
        }
        if conversation.completion_observation_incomplete
            && counts.failed + counts.unobserved == refusals_before
        {
            counts.unobserved += 1;
        }
    }
    counts
}

#[cfg(test)]
mod incomplete_derivation_tests {
    use super::{incomplete_derivation_counts, ConversationWrite, MemoryLifecycle};
    use brain_db_sdk::wire::types::StageKind;

    #[test]
    fn pending_unobserved_extractor_is_incomplete_and_distinguished() {
        let conversations = [ConversationWrite {
            conversation_id: "conversation".to_owned(),
            space_id: "space".to_owned(),
            write_latency_ms: 0,
            attempted: 1,
            stored: 1,
            deduplicated: 0,
            stored_memory_ids: vec!["memory".to_owned()],
            memory_extractions: Vec::new(),
            extraction_capture_complete: false,
            extraction_capture_error: None,
            memory_lifecycles: vec![MemoryLifecycle {
                memory_id: "memory".to_owned(),
                lsn: 1,
                text_sha256: String::new(),
                issued_at_unix_nanos: 0,
                returned_at_unix_nanos: 0,
                pending_stages: vec![StageKind::Extractor],
                observed_completions: Vec::new(),
                journal: Vec::new(),
                fully_written_at_unix_nanos: None,
                synchronous_latency_us: 0,
                async_latency_us: 0,
                estimated_async_started_at_unix_nanos: 0,
                total_latency_us: None,
                stages: Vec::new(),
            }],
            completion_observation_incomplete: true,
            pending_stage_count: 1,
            unobserved_pending_stage_count: 1,
            ingest_failed: false,
        }];
        assert_eq!(
            incomplete_derivation_counts(&conversations),
            super::IncompleteDerivationCounts {
                failed: 0,
                timed_out: 0,
                unobserved: 1,
            }
        );
    }

    #[test]
    fn timeout_only_extractor_is_reported_without_blocking_publication() {
        let conversations = [ConversationWrite {
            conversation_id: "conversation".to_owned(),
            space_id: "space".to_owned(),
            write_latency_ms: 0,
            attempted: 1,
            stored: 1,
            deduplicated: 0,
            stored_memory_ids: vec!["memory".to_owned()],
            memory_extractions: Vec::new(),
            extraction_capture_complete: false,
            extraction_capture_error: None,
            memory_lifecycles: vec![MemoryLifecycle {
                memory_id: "memory".to_owned(),
                lsn: 1,
                text_sha256: String::new(),
                issued_at_unix_nanos: 0,
                returned_at_unix_nanos: 0,
                pending_stages: Vec::new(),
                observed_completions: Vec::new(),
                journal: Vec::new(),
                fully_written_at_unix_nanos: None,
                synchronous_latency_us: 0,
                async_latency_us: 0,
                estimated_async_started_at_unix_nanos: 0,
                total_latency_us: None,
                stages: vec![super::MemoryLifecycleStage {
                    name: "extractor".to_owned(),
                    status: "timeout".to_owned(),
                    latency_us: 0,
                }],
            }],
            completion_observation_incomplete: false,
            pending_stage_count: 0,
            unobserved_pending_stage_count: 0,
            ingest_failed: false,
        }];
        let counts = incomplete_derivation_counts(&conversations);
        assert_eq!(counts.timed_out, 1);
    }

    #[test]
    fn counts_owner_preserves_failed_timeout_unobserved_precedence() {
        fn lifecycle(status: Option<&str>, pending: bool) -> MemoryLifecycle {
            MemoryLifecycle {
                memory_id: "memory".into(),
                lsn: 1,
                text_sha256: String::new(),
                issued_at_unix_nanos: 0,
                returned_at_unix_nanos: 0,
                pending_stages: if pending {
                    vec![StageKind::Extractor]
                } else {
                    Vec::new()
                },
                observed_completions: Vec::new(),
                journal: Vec::new(),
                fully_written_at_unix_nanos: None,
                synchronous_latency_us: 0,
                async_latency_us: 0,
                estimated_async_started_at_unix_nanos: 0,
                total_latency_us: None,
                stages: status
                    .map(|status| super::MemoryLifecycleStage {
                        name: "extractor".into(),
                        status: status.into(),
                        latency_us: 0,
                    })
                    .into_iter()
                    .collect(),
            }
        }
        let mut counts = super::IncompleteDerivationCounts::default();
        counts.observe(&lifecycle(None, true), false);
        assert_eq!(
            (counts.failed(), counts.timed_out(), counts.unobserved(),),
            (0, 0, 1)
        );
        counts.observe(&lifecycle(Some("timeout"), true), false);
        assert_eq!(
            (counts.failed(), counts.timed_out(), counts.unobserved(),),
            (0, 1, 1)
        );
        counts.observe(&lifecycle(Some("failed"), true), false);
        assert_eq!(
            (counts.failed(), counts.timed_out(), counts.unobserved(),),
            (1, 1, 1)
        );
    }
}

fn bracket_retrieval_value(
    metrics: &crate::bench::score::metrics::CapabilityMetrics,
) -> Option<f64> {
    metrics
        .retrieval
        .as_ref()
        .map(|retrieval| retrieval.recall_at_1)
}

pub fn metrics_for_arm(
    arm_results: &[QuestionResult],
    conversation_writes: &[ConversationWriteCounts],
) -> crate::bench::score::metrics::EvalMetrics {
    compute_full_metrics(arm_results, conversation_writes)
}

pub fn bracket_value(
    metrics: &crate::bench::score::metrics::CapabilityMetrics,
    retrieval_only: bool,
) -> Option<f64> {
    if retrieval_only {
        bracket_retrieval_value(metrics)
    } else if metrics.graded_count > 0 {
        metrics.accuracy
    } else {
        None
    }
}

pub fn bracket_metric(
    metrics: &crate::bench::score::metrics::CapabilityMetrics,
    retrieval_only: bool,
) -> Option<CapabilityBracketMetric> {
    if retrieval_only {
        bracket_retrieval_value(metrics).map(|_| CapabilityBracketMetric::RetrievalRecallAt1)
    } else if metrics.graded_count > 0 {
        Some(CapabilityBracketMetric::Accuracy)
    } else {
        None
    }
}

/// Put concurrently-produced results back into instance order.
///
/// `buffer_unordered` yields groups as they finish, so without this the
/// report's question order would depend on which recall happened to return
/// first — two runs of the same benchmark would produce different files and
/// stop being diffable. The instance index is captured before the work is
/// dispatched, so ordering is restored exactly, independent of scheduling.
///
/// Sorting is stable, so questions within one group keep their emitted
/// order even if two shared an index (they cannot, but the guarantee costs
/// nothing and makes the function total).
pub fn restore_instance_order<T>(merged: &mut [T], index_of: impl Fn(&T) -> usize) {
    merged.sort_by_key(index_of);
}

pub fn question_counts(instances: &[EvalInstance], benchmark: &dyn Benchmark) -> QuestionCounts {
    let mut by_question_type = BTreeMap::new();
    for instance in instances {
        *by_question_type
            .entry(instance.question_type.tag().to_owned())
            .or_insert(0) += 1;
    }
    QuestionCounts {
        total_instances: instances.len(),
        by_question_type,
        by_dataset_category: benchmark.category_counts(instances),
    }
}

pub fn generated_bundle(benchmark_id: &str, instances: &[EvalInstance]) -> DatasetBundle {
    let bytes = serde_json::to_vec(instances).unwrap_or_default();
    DatasetBundle {
        path: format!("generated:{benchmark_id}"),
        size_bytes: bytes.len() as u64,
        sha256: ContentDigest::from_bytes(&bytes).into_hex(),
    }
}

pub fn file_bundles(files: Vec<PathBuf>) -> Result<Vec<DatasetBundle>, EvalError> {
    files
        .into_iter()
        .map(|path| {
            let (digest, size_bytes) = File::open(&path)
                .and_then(ContentDigest::from_reader)
                .map_err(|error| EvalError::ParseError {
                    path: path.display().to_string(),
                    reason: format!("could not fingerprint dataset: {error}"),
                })?;
            Ok(DatasetBundle {
                path: path.display().to_string(),
                size_bytes,
                sha256: digest.into_hex(),
            })
        })
        .collect()
}

#[cfg(test)]
mod arm_tests {
    use super::{bracket_metric, bracket_retrieval_value, metrics_for_arm};
    use crate::bench::capability::Capability;
    use crate::bench::core::instance::QuestionType;
    use crate::bench::core::outcome::{AnswerKind, QuestionResult, Verdict};
    use crate::bench::report::shape::{measured_at_or_below_floor, CapabilityBracketMetric};
    use crate::bench::runner::read::shuffled_index;
    use crate::bench::score::metrics::{CapabilityCoverage, CapabilityMetrics};
    use crate::bench::score::retrieval::RetrievalStats;

    fn retrieval_question() -> QuestionResult {
        QuestionResult {
            question_id: "q".into(),
            question_type: QuestionType::SingleHop,
            dataset_category: None,
            question: "Where?".into(),
            ground_truth: "Berlin".into(),
            system_answer: String::new(),
            answer_kind: AnswerKind::Single,
            verdict: Verdict::NotJudged,
            score: 0.0,
            write_latency_ms: 0,
            read_latency_ms: 0,
            tokens_write: 0,
            tokens_read: 0,
            synth_tokens: None,
            memories_retrieved: 1,
            retrieved_memory_contents: vec!["Berlin".into()],
            judge_reasoning: String::new(),
            context_supported: None,
            context_support_reasoning: String::new(),
            ingestion_failed: false,
            retrieval_failed: false,
            write_attempted: 0,
            write_stored: 0,
            write_deduplicated: 0,
        }
    }

    #[test]
    fn shuffled_pairing_is_deterministic_and_non_self() {
        assert_eq!(
            (0..4).map(|i| shuffled_index(i, 4)).collect::<Vec<_>>(),
            vec![Some(1), Some(2), Some(3), Some(0)]
        );
        assert_eq!(shuffled_index(0, 1), None);
    }

    #[test]
    fn retrieval_only_brackets_do_not_warn_on_unjudged_accuracy() {
        let metrics = CapabilityMetrics {
            capability: Capability::FactRecall,
            coverage: CapabilityCoverage::Covered,
            count: 1,
            graded_count: 0,
            accuracy: None,
            context_recall: None,
            retrieval: Some(RetrievalStats {
                recall_at_1: 1.0,
                ..RetrievalStats::default()
            }),
            low_confidence: true,
        };
        assert_eq!(
            bracket_metric(&metrics, true),
            Some(CapabilityBracketMetric::RetrievalRecallAt1)
        );
        assert_eq!(bracket_retrieval_value(&metrics), Some(1.0));
        assert!(!measured_at_or_below_floor(1.0, 0.0));
    }

    #[test]
    fn unavailable_retrieval_metric_produces_no_bracket_or_floor_warning() {
        let metrics = CapabilityMetrics {
            capability: Capability::TemporalReasoning,
            coverage: CapabilityCoverage::Covered,
            count: 1,
            graded_count: 0,
            accuracy: None,
            context_recall: None,
            retrieval: None,
            low_confidence: true,
        };
        assert_eq!(bracket_metric(&metrics, true), None);
        assert_eq!(bracket_retrieval_value(&metrics), None);
        assert!(!bracket_retrieval_value(&metrics)
            .zip(Some(0.0))
            .is_some_and(|(value, floor)| measured_at_or_below_floor(value, floor)));
    }

    #[test]
    fn measured_arm_retrieval_survives_other_arm_aggregation() {
        let measured = retrieval_question();
        let none = QuestionResult {
            retrieved_memory_contents: Vec::new(),
            memories_retrieved: 0,
            ..retrieval_question()
        };
        let one_arm = metrics_for_arm(std::slice::from_ref(&measured), &[]);
        let four_arms = metrics_for_arm(&[measured.clone(), none.clone(), none.clone()], &[]);
        let one_retrieval = one_arm.per_capability[0].retrieval.as_ref();
        let four_retrieval = four_arms.per_capability[0].retrieval.as_ref();
        assert_eq!(
            four_retrieval.map(|r| r.recall_at_1),
            one_retrieval.map(|r| r.recall_at_1)
        );
        assert_eq!(
            four_retrieval.map(|r| r.recall_at_5),
            one_retrieval.map(|r| r.recall_at_5)
        );
        assert_eq!(
            four_retrieval.map(|r| r.ndcg_at_5),
            one_retrieval.map(|r| r.ndcg_at_5)
        );
        assert_eq!(four_retrieval.map(|r| r.mrr), one_retrieval.map(|r| r.mrr));
    }
}

#[cfg(test)]
mod ordering_tests {
    use super::restore_instance_order;

    /// The determinism guarantee behind running conversations concurrently.
    ///
    /// `buffer_unordered` yields whichever group finishes first, so results
    /// arrive shuffled. If the report simply appended them, two runs of the
    /// same benchmark would order their questions differently and stop
    /// being diffable — the comparison a benchmark exists for.
    #[test]
    fn completion_order_does_not_survive_into_the_report() {
        // Groups finished 3rd, 1st, 2nd.
        let mut merged = vec![(7usize, "h"), (0, "a"), (3, "d")];
        restore_instance_order(&mut merged, |(i, _)| *i);
        assert_eq!(merged, vec![(0, "a"), (3, "d"), (7, "h")]);
    }

    #[test]
    fn any_completion_permutation_yields_the_same_order() {
        let canonical: Vec<(usize, u32)> = (0..8).map(|i| (i, i as u32 * 10)).collect();
        // Every rotation stands in for a different scheduling outcome.
        for rot in 0..canonical.len() {
            let mut shuffled = canonical.clone();
            shuffled.rotate_left(rot);
            restore_instance_order(&mut shuffled, |(i, _)| *i);
            assert_eq!(shuffled, canonical, "rotation {rot} must normalise");
        }
    }

    #[test]
    fn an_empty_run_is_not_a_special_case() {
        let mut merged: Vec<(usize, ())> = Vec::new();
        restore_instance_order(&mut merged, |(i, _)| *i);
        assert!(merged.is_empty());
    }

    #[test]
    fn ordering_is_by_instance_index_not_by_group() {
        // Two conversations interleave in instance order: a report grouped
        // by conversation would read 0,2,4,1,3,5 and silently reorder the
        // benchmark's own question sequence.
        let mut merged = vec![
            (1usize, "convB-q0"),
            (3, "convB-q1"),
            (5, "convB-q2"),
            (0, "convA-q0"),
            (2, "convA-q1"),
            (4, "convA-q2"),
        ];
        restore_instance_order(&mut merged, |(i, _)| *i);
        assert_eq!(
            merged.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4, 5]
        );
    }
}
