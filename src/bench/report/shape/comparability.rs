//! The protocol block two runs are compared through, and the verdict that
//! names the conditions a run failed.

use serde::{Deserialize, Serialize};

use crate::bench::config::{IngestWaitMode, RepeatScope};
use crate::bench::score::metrics::SignalMetric;

use super::meta::{default_signal_metric, BenchmarkMeta};

/// The protocol and execution fields required to compare two runs.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Comparability {
    /// Dataset / benchmark identifier.
    pub dataset_id: String,
    /// Number of evaluated instances.
    pub instance_count: usize,
    /// Full loaded benchmark size, when the loader supplied it.
    pub full_instance_count: Option<usize>,
    /// Evaluated fraction of the full benchmark, when known.
    pub coverage_fraction: Option<f64>,
    /// Judge protocol and model.
    pub judge_type: String,
    /// Whether answer judging was skipped.
    pub retrieval_only: bool,
    /// Judge model, or the heuristic label.
    pub judge_model: String,
    /// `debug` or `release`.
    pub build_profile: String,
    /// ENCODE completion policy.
    pub ingest_wait: IngestWaitMode,
    /// Concurrent conversations in flight.
    pub concurrency: usize,
    /// RECALL cap used as top-k.
    pub top_k: u32,
    /// Retrieval metric declared as the benchmark's primary signal.
    #[serde(default = "default_signal_metric")]
    pub signal_metric: SignalMetric,
    /// Repeat scope.
    pub repeat_scope: RepeatScope,
    /// Number of times the run was repeated under this scope.
    pub repetitions: usize,
    /// Plain-language comparability verdict.
    pub verdict: String,
    /// Plain-language limit on what can be compared with the public leaderboard.
    pub leaderboard_limit: String,
    /// Known protocol mismatches with external leaderboard runs.
    #[serde(default)]
    pub compliance_notes: Vec<String>,
}

impl Comparability {
    /// Build the comparable-run block from the stable metadata.
    #[must_use]
    pub fn from_meta(meta: &BenchmarkMeta) -> Self {
        let coverage_fraction = meta
            .full_instance_count
            .filter(|full| *full > 0)
            .map(|full| meta.instance_count as f64 / full as f64);
        let verdict = verdict_from_meta(meta);
        Self {
            dataset_id: meta.benchmark_id.clone(),
            instance_count: meta.instance_count,
            full_instance_count: meta.full_instance_count,
            coverage_fraction,
            judge_type: meta.judge_type.clone(),
            retrieval_only: meta.retrieval_only,
            judge_model: meta.judge_model.clone(),
            build_profile: meta.build_profile.clone(),
            ingest_wait: meta.ingest_wait,
            concurrency: meta.concurrency,
            top_k: meta.top_k,
            signal_metric: meta.signal_metric,
            repeat_scope: meta.repeat_scope,
            repetitions: meta.repetitions,
            verdict,
            leaderboard_limit: "The leaderboard's Overall weighting, denominator rules, judge settings, rubric, and capability derivation are undisclosed. Per-dataset metrics can be compared only under a stated protocol; overall and per-capability figures here are our aggregation, not a leaderboard-comparable score.".to_owned(),
            compliance_notes: Vec::new(),
        }
    }
}

/// Refresh the protocol narrative from the finalized owner's metadata.
pub fn finalize_repetitions(mut comparison: Comparability, meta: &BenchmarkMeta) -> Comparability {
    comparison.repetitions = meta.repetitions;
    comparison.verdict = verdict_from_meta(meta);
    comparison
}

#[derive(Clone, Copy)]
pub struct ComparabilityInputs<'a> {
    judge_type: &'a str,
    judge_heuristic_fallbacks: usize,
    retrieval_only: bool,
    build_profile: &'a str,
    ingest_wait: IngestWaitMode,
    max_questions: Option<usize>,
    repeat_scope: RepeatScope,
    repetitions: usize,
    series_protocol_clear: bool,
    preexisting_memories: bool,
}

impl<'a> ComparabilityInputs<'a> {
    /// The protocol conditions of a run, read off its metadata. Every
    /// condition the comparability gate weighs is recorded there.
    pub fn from_meta(meta: &'a BenchmarkMeta) -> Self {
        Self {
            judge_type: &meta.judge_type,
            judge_heuristic_fallbacks: meta.judge_heuristic_fallbacks,
            retrieval_only: meta.retrieval_only,
            build_profile: &meta.build_profile,
            ingest_wait: meta.ingest_wait,
            max_questions: meta.max_questions,
            repeat_scope: meta.repeat_scope,
            repetitions: meta.repetitions,
            series_protocol_clear: meta
                .task_completeness
                .repetition_evidence()
                .is_none_or(|evidence| evidence.protocol_permits_comparison()),
            preexisting_memories: meta.preexisting_memories.is_some_and(|held| held > 0),
        }
    }
}

/// A protocol condition that prevents comparing measurements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProtocolBlockReason {
    /// Answer grading was disabled.
    RetrievalOnly,
    /// At least one answer used heuristic grading.
    HeuristicJudge,
    /// The recorded judge is not an LLM protocol.
    NonLlmJudge,
    /// Only a capped subset of questions was evaluated.
    QuestionCapped,
    /// The measured run used a non-release evaluator.
    DebugBuild,
    /// Ingest did not wait for derived memories.
    UnderivedIngest,
    /// Only read variance was repeated.
    ReadScope,
    /// Fewer than two full observations were recorded.
    Unrepeated,
    /// The scored space held memories this run did not write.
    PreexistingMemories,
}

impl ProtocolBlockReason {
    /// Plain-language condition named in every comparability verdict.
    pub const fn description(self) -> &'static str {
        match self {
            Self::RetrievalOnly => "retrieval-only",
            Self::HeuristicJudge => "heuristic judge",
            Self::NonLlmJudge => "non-LLM judge",
            Self::QuestionCapped => "question-capped",
            Self::DebugBuild => "debug build",
            Self::UnderivedIngest => "ack ingest",
            Self::ReadScope => "read-scope",
            Self::Unrepeated => "unrepeated",
            Self::PreexistingMemories => "space held memories before ingest",
        }
    }
}

/// Read the same protocol with the number and scope actually observed.
pub fn repeated_protocol_inputs(
    meta: &BenchmarkMeta,
    repetitions: usize,
    scope: RepeatScope,
) -> ComparabilityInputs<'_> {
    ComparabilityInputs {
        repetitions,
        repeat_scope: scope,
        ..ComparabilityInputs::from_meta(meta)
    }
}

pub fn protocol_blockers(
    input: ComparabilityInputs<'_>,
) -> impl Iterator<Item = ProtocolBlockReason> {
    [
        input
            .retrieval_only
            .then_some(ProtocolBlockReason::RetrievalOnly),
        (input.judge_type == "heuristic" || input.judge_heuristic_fallbacks > 0)
            .then_some(ProtocolBlockReason::HeuristicJudge),
        (!input.judge_type.starts_with("llm:") && input.judge_type != "heuristic")
            .then_some(ProtocolBlockReason::NonLlmJudge),
        input
            .max_questions
            .is_some()
            .then_some(ProtocolBlockReason::QuestionCapped),
        (input.build_profile != "release").then_some(ProtocolBlockReason::DebugBuild),
        (input.ingest_wait != IngestWaitMode::Derived)
            .then_some(ProtocolBlockReason::UnderivedIngest),
        (input.repeat_scope != RepeatScope::Full).then_some(ProtocolBlockReason::ReadScope),
        (input.repeat_scope == RepeatScope::Full && input.repetitions < 2)
            .then_some(ProtocolBlockReason::Unrepeated),
        input
            .preexisting_memories
            .then_some(ProtocolBlockReason::PreexistingMemories),
    ]
    .into_iter()
    .flatten()
}

pub fn is_cross_comparable(input: ComparabilityInputs<'_>) -> bool {
    input.series_protocol_clear && protocol_blockers(input).next().is_none()
}

fn verdict_from_meta(meta: &BenchmarkMeta) -> String {
    let inputs = ComparabilityInputs::from_meta(meta);
    let mut verdict = comparability_verdict(is_cross_comparable(inputs), inputs);
    if let Some(held) = meta.preexisting_memories.filter(|held| *held > 0) {
        verdict = format!(
            "not comparable to a fresh-corpus run: the space held {held} memories before ingest; {verdict}"
        );
    }
    if meta.task_completeness.ingest_failed_conversations > 0 {
        verdict = format!(
            "{}; not publishable: {} conversation(s) failed ingest",
            verdict, meta.task_completeness.ingest_failed_conversations
        );
    }
    if meta.task_completeness.incomplete_derivation > 0 {
        verdict = format!(
            "{}; not clean: {} fresh memor{} lack successful extraction",
            verdict,
            meta.task_completeness.incomplete_derivation,
            if meta.task_completeness.incomplete_derivation == 1 {
                "y"
            } else {
                "ies"
            }
        );
    }
    if let Some(refusal) = meta
        .task_completeness
        .repetition_evidence()
        .and_then(|e| e.refusal())
    {
        verdict.push_str("; ");
        verdict.push_str(&refusal);
    }
    verdict
}

fn comparability_verdict(comparable: bool, input: ComparabilityInputs<'_>) -> String {
    if comparable {
        return "cross-comparable: LLM judge, release build, derived ingest, uncapped benchmark, and full repeat scope".to_owned();
    }

    if !input.series_protocol_clear && protocol_blockers(input).next().is_none() {
        return "not cross-comparable: a contributing run fails the protocol".to_owned();
    }
    let reasons: Vec<_> = protocol_blockers(input)
        .map(ProtocolBlockReason::description)
        .collect();
    format!(
        "canary: {}; not cross-comparable and must not be quoted against published numbers",
        reasons.join(", ")
    )
}

#[cfg(test)]
mod comparability_tests {
    use super::{
        comparability_verdict, is_cross_comparable, BenchmarkMeta, Comparability,
        ComparabilityInputs,
    };
    use crate::bench::config::{IngestWaitMode, RepeatScope};
    use crate::bench::report::shape::BenchmarkReport;
    use crate::bench::score::metrics::compute_full_metrics;

    fn comparable() -> ComparabilityInputs<'static> {
        ComparabilityInputs {
            judge_type: "llm:openai:model@v1",
            judge_heuristic_fallbacks: 0,
            retrieval_only: false,
            build_profile: "release",
            ingest_wait: IngestWaitMode::Derived,
            max_questions: None,
            repeat_scope: RepeatScope::Full,
            repetitions: 3,
            series_protocol_clear: true,
            preexisting_memories: false,
        }
    }

    /// A run that scored a space already holding memories it did not write
    /// is marked not comparable to a fresh-corpus run and names the count;
    /// an existing space that was empty carries no such mark.
    #[test]
    fn a_space_holding_memories_before_ingest_is_not_comparable() {
        let held = |count| {
            BenchmarkMeta::new("test", "Test", "", "llm:openai:model@v1", 1)
                .with_preexisting_memories(count)
                .expect("raw fixture assembly")
        };
        let verdict = Comparability::from_meta(&held(7)).verdict;
        assert!(verdict.starts_with(
            "not comparable to a fresh-corpus run: the space held 7 memories before ingest"
        ));
        assert!(verdict.contains("space held memories before ingest"));
        assert!(!is_cross_comparable(ComparabilityInputs {
            preexisting_memories: true,
            ..comparable()
        }));
        let empty = Comparability::from_meta(&held(0)).verdict;
        assert!(!empty.contains("held"));
    }

    #[test]
    fn comparable_baseline_passes() {
        assert!(is_cross_comparable(comparable()));
    }

    /// Full scope is a request, not evidence. One repetition under it bounds
    /// nothing, and the run carries no stability block to check.
    #[test]
    fn full_scope_with_one_repetition_is_a_canary() {
        let mut input = comparable();
        input.repetitions = 1;
        assert!(!is_cross_comparable(input));
        let verdict = comparability_verdict(false, {
            let mut input = comparable();
            input.repetitions = 1;
            input
        });
        assert!(verdict.contains("unrepeated"), "{verdict}");
        assert!(!verdict.contains("read-scope"), "{verdict}");
    }

    #[test]
    fn heuristic_judge_is_a_canary() {
        let mut input = comparable();
        input.judge_type = "heuristic";
        assert!(!is_cross_comparable(input));
    }

    #[test]
    fn retrieval_only_is_a_canary() {
        let mut input = comparable();
        input.retrieval_only = true;
        assert!(!is_cross_comparable(input));
    }

    #[test]
    fn capped_questions_are_a_canary() {
        let mut input = comparable();
        input.max_questions = Some(10);
        assert!(!is_cross_comparable(input));
    }

    #[test]
    fn read_scope_is_a_canary() {
        let mut input = comparable();
        input.repeat_scope = RepeatScope::Read;
        assert!(!is_cross_comparable(input));
    }

    #[test]
    fn debug_build_is_a_canary() {
        let mut input = comparable();
        input.build_profile = "debug";
        assert!(!is_cross_comparable(input));
    }

    #[test]
    fn ack_ingest_is_a_canary() {
        let mut input = comparable();
        input.ingest_wait = IngestWaitMode::Ack;
        assert!(!is_cross_comparable(input));
    }

    /// The report-level gate has to read the metadata: the question cap is
    /// recorded only there, so a comparability block alone cannot reach the
    /// verdict it carries.
    #[test]
    fn report_level_gate_sees_a_question_cap() {
        let meta = BenchmarkMeta::new("test", "Test", "", "llm:openai:model@v1", 1)
            .repetition_fixture(RepeatScope::Full, 3);
        let report = BenchmarkReport::build(
            meta.clone(),
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly");
        assert!(report.is_cross_comparable());
        assert!(report.comparability.verdict.starts_with("cross-comparable"));

        let meta = meta
            .with_max_questions(Some(10))
            .expect("raw fixture assembly");
        let capped = BenchmarkReport::build(
            meta,
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("raw fixture assembly");
        assert!(!capped.is_cross_comparable());
        assert!(
            capped.comparability.verdict.contains("question-capped"),
            "{}",
            capped.comparability.verdict
        );
    }

    #[test]
    fn canary_verdict_names_only_the_conditions_present() {
        let mut input = comparable();
        input.retrieval_only = true;
        input.max_questions = Some(10);
        input.build_profile = "debug";

        let verdict = comparability_verdict(false, input);

        assert_eq!(
            verdict,
            "canary: retrieval-only, question-capped, debug build; not cross-comparable and must not be quoted against published numbers"
        );
        assert!(!verdict.contains("heuristic"));
        assert!(!verdict.contains("ack ingest"));
        assert!(!verdict.contains("read-scope"));
    }

    #[test]
    fn unobserved_embedding_backend_has_no_claim() {
        let meta = BenchmarkMeta::new("test", "Test", "", "heuristic", 0);
        let comparison = Comparability::from_meta(&meta);
        assert!(comparison.compliance_notes.is_empty());
    }

    #[test]
    fn comparability_records_the_applied_top_k() {
        let meta = BenchmarkMeta::new("test", "Test", "", "heuristic", 0)
            .with_repeat_and_top_k(1, 100)
            .expect("raw fixture assembly");
        assert_eq!(Comparability::from_meta(&meta).top_k, 100);
    }
}
