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

/// Find a benchmark and its competitor table by its name.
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
        "longmemeval-s" => (Box::new(LongMemEvalS), longmemeval_s_competitor_baselines),
        "locomo" => (Box::new(LocomoBenchmark), locomo_competitor_baselines),
        // `beam/beam-100K.jsonl` is produced by `scripts/convert-beam.py` and
        // not by `scripts/fetch-datasets.sh`, so `load` fails naming that
        // path wherever nobody has run the converter.
        "beam" => (Box::new(BeamBenchmark), beam_competitor_baselines),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::report::{
        beam_competitor_baselines, rule_execution_competitor_baselines, smoke_competitor_baselines,
        CompetitorBaselines,
    };

    /// `beam` was dispatched with `smoke_competitor_baselines`. Both tables
    /// are empty, so nothing in a report moved — but the two are empty for
    /// unrelated reasons, and the one the dispatch cited was the wrong one:
    /// the smoke corpus is Brain's own synthetic canary, while BEAM is a
    /// published benchmark whose published figures are simply not traceable.
    /// Every other file-backed dataset names its own table, and that name is
    /// where the reason lives.
    #[test]
    fn beam_dispatches_its_own_competitor_table() {
        let (_, beam) = resolve_benchmark("beam").expect("beam resolves");
        assert!(
            std::ptr::fn_addr_eq(beam, beam_competitor_baselines as CompetitorBaselines),
            "`beam` must dispatch beam_competitor_baselines"
        );
        assert!(
            !std::ptr::fn_addr_eq(beam, smoke_competitor_baselines as CompetitorBaselines),
            "`beam` is borrowing the smoke corpus's competitor table, and with it the \
             rationale that the corpus is Brain's own fixture"
        );
        assert!(beam().is_empty(), "no BEAM figure here is traceable");
    }

    /// `rule-execution` was dispatched with `smoke_competitor_baselines` too.
    /// Both tables are empty, so nothing in a report moved — but the smoke
    /// table's doc names the smoke corpus, and rule-execution is a different
    /// fixture with a different reason for having no published number.
    #[test]
    fn rule_execution_dispatches_its_own_competitor_table() {
        let (_, rules) = resolve_benchmark("rule-execution").expect("rule-execution resolves");
        assert!(
            std::ptr::fn_addr_eq(
                rules,
                rule_execution_competitor_baselines as CompetitorBaselines
            ),
            "`rule-execution` must dispatch rule_execution_competitor_baselines"
        );
        assert!(
            !std::ptr::fn_addr_eq(rules, smoke_competitor_baselines as CompetitorBaselines),
            "`rule-execution` is borrowing the smoke corpus's competitor table, and with it \
             the rationale that the corpus is Brain's own smoke fixture"
        );
        assert!(
            rules().is_empty(),
            "a compiled-in fixture has no published number"
        );
    }
}
