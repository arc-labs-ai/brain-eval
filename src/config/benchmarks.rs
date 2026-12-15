use crate::bench::core::benchmark::Benchmark;
use crate::bench::datasets::{
    beam::BeamBenchmark, dmr::DmrBenchmark, lexical_stress::LexicalStressBenchmark,
    locomo::LocomoBenchmark, longmemeval::LongMemEvalS,
    paraphrase_stress::ParaphraseStressBenchmark, rule_execution::RuleExecutionBenchmark,
    smoke::SmokeBenchmark, supersession_stress::SupersessionStressBenchmark,
};
use crate::bench::report::{
    beam_competitor_baselines, dmr_competitor_baselines, lexical_stress_competitor_baselines,
    locomo_competitor_baselines, longmemeval_s_competitor_baselines,
    paraphrase_stress_competitor_baselines, rule_execution_competitor_baselines,
    smoke_competitor_baselines, supersession_stress_competitor_baselines, CompetitorBaselines,
};

/// Find a benchmark and its competitor table by CLI name.
pub fn resolve_benchmark(name: &str) -> Option<(Box<dyn Benchmark>, CompetitorBaselines)> {
    Some(match name {
        "smoke" => (Box::new(SmokeBenchmark), smoke_competitor_baselines),
        "lexical-stress" => (
            Box::new(LexicalStressBenchmark),
            lexical_stress_competitor_baselines,
        ),
        "paraphrase-stress" => (
            Box::new(ParaphraseStressBenchmark),
            paraphrase_stress_competitor_baselines,
        ),
        "supersession-stress" => (
            Box::new(SupersessionStressBenchmark),
            supersession_stress_competitor_baselines,
        ),
        "rule-execution" => (
            Box::new(RuleExecutionBenchmark),
            rule_execution_competitor_baselines,
        ),
        "dmr" => (Box::new(DmrBenchmark), dmr_competitor_baselines),
        "longmemeval-s" | "longmemeval" | "lme" => {
            (Box::new(LongMemEvalS), longmemeval_s_competitor_baselines)
        }
        "locomo" => (Box::new(LocomoBenchmark), locomo_competitor_baselines),
        // `beam/beam-100K.jsonl` is produced by `scripts/convert-beam.py` and
        // not by `scripts/fetch-datasets.sh`, so `load` fails naming that
        // path wherever nobody has run the converter.
        "beam" => (Box::new(BeamBenchmark), beam_competitor_baselines),
        _ => return None,
    })
}
