//! Judging and answer synthesis: heuristic, or live behind `live-llm`.

use super::scheduler::PoolLimits;
use crate::bench::core::instance::EvalInstance;
use crate::bench::core::outcome::{JudgeResult, SupportGrade};
use crate::bench::synthesize::{read_answer, ReaderAnswer, ReaderInput, SynthOutput};
use crate::bench::Judge;
use crate::client::harness::RecallOutcome;
use crate::llm::{LlmClientConfigError, ProviderBinding};
use crate::report::shape::BenchmarkMeta;
use crate::run::Journal;

/// Wraps the optional `live-llm` answer synthesizer — the synthesis-side
/// sibling of [`Judge`] (runner-local; only this module synthesizes).
#[derive(Default)]
struct SynthSlot {
    #[cfg(feature = "live-llm")]
    synth: Option<crate::bench::synthesize::LlmSynthesizer>,
}

impl SynthSlot {
    fn for_pass(&self) -> Self {
        Self {
            #[cfg(feature = "live-llm")]
            synth: self.synth.as_ref().map(|synth| synth.for_pass()),
        }
    }

    async fn synthesize(
        &self,
        instance: &EvalInstance,
        input: ReaderInput<'_>,
        episodic_cap: usize,
    ) -> ReaderAnswer {
        read_answer(
            input,
            &instance.question,
            instance.question_type,
            episodic_cap,
            #[cfg(feature = "live-llm")]
            self.synth.as_ref(),
        )
        .await
    }
}

/// The run's judge and answer synthesiser.
pub struct Scoring {
    judge: Judge,
    synth: SynthSlot,
}

impl Scoring {
    /// Record provider retries in the run journal.
    pub fn observe_retries(&mut self, _journal: &Journal) {
        #[cfg(feature = "live-llm")]
        {
            if let Judge::Llm(judge) = &mut self.judge {
                judge.observe_retries(_journal.clone());
            }
            if let Some(synth) = &mut self.synth.synth {
                synth.observe_retries(_journal.clone());
            }
        }
    }

    /// Share one provider admission limit between judge and synthesiser.
    pub fn limit_provider(&mut self, _pools: &PoolLimits) {
        #[cfg(feature = "live-llm")]
        {
            let limiter = crate::llm::ProviderLimiter::new(_pools.provider());
            if let Judge::Llm(judge) = &mut self.judge {
                judge.limit_provider(limiter.clone());
            }
            if let Some(synth) = &mut self.synth.synth {
                synth.limit_provider(limiter);
            }
        }
    }

    /// Compose an answer from a RECALL outcome, citing at most `cap` episodic snippets.
    pub async fn synth_answer(
        &self,
        instance: &EvalInstance,
        outcome: &RecallOutcome,
        cap: usize,
    ) -> SynthOutput {
        let input = outcome
            .denial
            .as_ref()
            .map_or(ReaderInput::Passages(outcome), |denial| {
                ReaderInput::Typed(Ok(crate::bench::synthesize::TypedAnswer::from_denial(
                    denial.clone(),
                )))
            });
        match self.synthesize_read(instance, input, cap).await {
            ReaderAnswer::Discovery(output) => output,
            typed => SynthOutput {
                answer: typed.answer().unwrap_or_default().to_owned(),
                tokens: None,
                reader_context_tokens: 0,
            },
        }
    }

    /// Send an evaluator input through the selected reader.
    pub async fn synthesize_read(
        &self,
        instance: &EvalInstance,
        input: ReaderInput<'_>,
        cap: usize,
    ) -> ReaderAnswer {
        self.synth.synthesize(instance, input, cap).await
    }

    /// Score an admitted answer while its typed evidence remains attached.
    #[cfg(test)]
    pub async fn judge_read_answer(
        &self,
        instance: &EvalInstance,
        answer: &ReaderAnswer,
    ) -> Option<((JudgeResult, bool), SupportGrade)> {
        let text = answer.answer()?;
        let ReaderAnswer::Typed(Ok(typed)) = answer else {
            return None;
        };
        let evidence: Vec<_> = typed.evidence().collect();
        Some(tokio::join!(
            self.judge_answer(instance, text),
            self.judge_support(instance, &evidence),
        ))
    }

    /// Score one answer.
    pub async fn judge_answer(
        &self,
        instance: &EvalInstance,
        system_answer: &str,
    ) -> (JudgeResult, bool) {
        self.judge
            .grade_with_fallback(
                &instance.question_id,
                instance.question_type,
                &instance.question,
                &instance.answer,
                system_answer,
            )
            .await
    }

    /// Answer-supporting context recall — see [`Judge::grade_support`].
    pub async fn judge_support(
        &self,
        instance: &EvalInstance,
        retrieved: &[String],
    ) -> SupportGrade {
        self.judge
            .grade_support(&instance.question, &instance.answer, retrieved)
            .await
    }

    /// The report metadata this scoring describes.
    pub fn benchmark_meta(
        &self,
        benchmark_id: &str,
        benchmark_name: &str,
        benchmark_url: &str,
        instance_count: usize,
    ) -> BenchmarkMeta {
        BenchmarkMeta::new_with_judge_temperature(
            benchmark_id,
            benchmark_name,
            benchmark_url,
            &self.judge.describe(),
            instance_count,
            self.judge.request_temperature(),
        )
    }

    /// The judge and synthesiser `judge` and `synth` bind; a role with no
    /// binding is heuristic.
    ///
    /// # Errors
    /// Refuses a binding the build cannot score with.
    pub fn from_bindings(
        _judge: Option<&ProviderBinding>,
        _synth: Option<&ProviderBinding>,
    ) -> Result<Self, LlmClientConfigError> {
        #[cfg(not(feature = "live-llm"))]
        if _judge.is_some() || _synth.is_some() {
            return Err(LlmClientConfigError::LiveScoringUnavailable);
        }
        let judge = Judge::Heuristic;
        #[cfg(feature = "live-llm")]
        let judge = crate::bench::score::llm_judge::LlmJudge::from_binding(_judge)?
            .map_or(judge, Judge::Llm);
        Ok(Self {
            judge,
            synth: SynthSlot {
                #[cfg(feature = "live-llm")]
                synth: crate::bench::synthesize::LlmSynthesizer::from_binding(_synth)?,
            },
        })
    }

    /// The same scoring with fresh per-pass state.
    pub fn for_pass(&self) -> Self {
        Self {
            judge: self.judge.for_pass(),
            synth: self.synth.for_pass(),
        }
    }
}

#[cfg(test)]
mod judge_temperature_tests {
    use super::*;
    use crate::bench::score::metrics::compute_full_metrics;
    #[cfg(feature = "live-llm")]
    use crate::llm::{ValidatedModel, DEFAULT_OPENAI_MODEL};
    use crate::report::format::{
        html::HtmlReporter, json::JsonReporter, run_json::JsonRunReporter, text::TextReporter,
        Reporter,
    };
    use crate::report::run_report::{
        ReadReport, RunMetadata, RunMode, RunReport, RunScope, WriteReport,
    };
    use crate::report::shape::BenchmarkReport;

    #[test]
    fn report_temperature_follows_the_configured_judge() {
        assert_report_temperature(None, "heuristic", None, "not set");

        #[cfg(feature = "live-llm")]
        for (model, judge_model, expected, display) in [
            (DEFAULT_OPENAI_MODEL, "openai:gpt-6.2-sol", None, "not set"),
            ("gpt-6-fixture", "openai:gpt-6-fixture", Some(0.0), "0"),
            (
                "claude-sonnet-4-6",
                "anthropic:claude-sonnet-4-6",
                Some(0.0),
                "0",
            ),
        ] {
            let binding = ProviderBinding::new(
                ValidatedModel::parse(model).unwrap(),
                "http://127.0.0.1:1/v1",
                "synthetic-provider-key",
            )
            .unwrap();
            assert_report_temperature(Some(&binding), judge_model, expected, display);
        }
    }

    fn assert_report_temperature(
        binding: Option<&ProviderBinding>,
        judge_model: &str,
        expected: Option<f64>,
        display: &str,
    ) {
        let scoring = Scoring::from_bindings(binding, None).unwrap();
        let meta = scoring.benchmark_meta("synthetic", "Synthetic", "", 0);
        assert_eq!(meta.judge_model, judge_model);
        let summary = BenchmarkReport::build(
            meta,
            compute_full_metrics(&[], &[]),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        let scope = RunScope {
            endpoint: "127.0.0.1:1".to_owned(),
            namespace: "synthetic".to_owned(),
            max_results: 100,
            max_questions: None,
            question_types: None,
            mode: RunMode::Ingest,
        };
        let run = RunReport::new(
            RunMetadata::from_parts(&summary.meta, scope, 0),
            WriteReport::default(),
            ReadReport::default(),
            summary.metrics.clone(),
            Vec::new(),
        );
        let path = std::env::temp_dir().join(format!(
            "brain-eval-judge-temperature-{}",
            std::process::id()
        ));
        JsonReporter.write(&summary, &path).unwrap();
        let summary_bytes = std::fs::read(&path).unwrap();
        let loaded_summary: BenchmarkReport = serde_json::from_slice(&summary_bytes).unwrap();
        assert_eq!(loaded_summary.meta.judge_temperature, expected);

        JsonRunReporter.write(&run, &path).unwrap();
        let run_bytes = std::fs::read(&path).unwrap();
        let loaded_run: RunReport = serde_json::from_slice(&run_bytes).unwrap();
        assert_eq!(loaded_run.run.judge_temperature, expected);

        let mut summary_json: serde_json::Value = serde_json::from_slice(&summary_bytes).unwrap();
        let mut run_json: serde_json::Value = serde_json::from_slice(&run_bytes).unwrap();
        let expected_json = serde_json::json!(expected);
        assert_eq!(run_json["schema_version"], 3);
        assert_eq!(
            summary_json["meta"]
                .as_object_mut()
                .unwrap()
                .remove("judge_temperature"),
            Some(expected_json.clone())
        );
        assert_eq!(
            run_json["run"]
                .as_object_mut()
                .unwrap()
                .remove("judge_temperature"),
            Some(expected_json)
        );
        let summary_without_temperature: BenchmarkReport =
            serde_json::from_value(summary_json).unwrap();
        let run_without_temperature: RunReport = serde_json::from_value(run_json).unwrap();
        assert_eq!(summary_without_temperature.meta.judge_temperature, None);
        assert_eq!(run_without_temperature.run.judge_temperature, None);

        TextReporter.write(&summary, &path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        HtmlReporter.write(&summary, &path).unwrap();
        let html = std::fs::read_to_string(&path).unwrap();
        HtmlReporter.write_complete(&summary, &run, &path).unwrap();
        let complete = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(path).unwrap();

        let text_temperature = format!(", temp {display})");
        assert!(text
            .lines()
            .any(|line| line.starts_with("judge prompt:") && line.ends_with(&text_temperature)));
        let html_temperature = format!(", temp {display})</span>");
        assert!(html.contains(&html_temperature));
        assert!(complete.contains(&html_temperature));
        assert!(complete.contains(&format!("<dt>Judge temperature</dt><dd>{display}</dd>")));
    }
}

#[cfg(all(test, not(feature = "live-llm")))]
mod delegated_scoring_tests {
    use super::*;
    use crate::llm::{ValidatedModel, DEFAULT_OPENAI_MODEL};

    #[test]
    fn refuses_either_live_binding_and_accepts_heuristic_scoring() {
        let binding = ProviderBinding::new(
            ValidatedModel::parse(DEFAULT_OPENAI_MODEL).unwrap(),
            "http://127.0.0.1:1/v1",
            "synthetic-provider-key",
        )
        .unwrap();
        for (judge, synth) in [(Some(&binding), None), (None, Some(&binding))] {
            let error = Scoring::from_bindings(judge, synth).err().unwrap();
            assert!(matches!(
                error,
                LlmClientConfigError::LiveScoringUnavailable
            ));
            assert_eq!(
                error.to_string(),
                "configured scoring requires the live-llm build feature"
            );
        }
        let scoring = Scoring::from_bindings(None, None).unwrap();
        assert!(matches!(scoring.judge, Judge::Heuristic));
    }
}

#[cfg(test)]
mod typed_tests;
