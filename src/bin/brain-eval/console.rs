//! Everything this binary writes to the terminal: the preflight cost
//! estimate, the metric summary, and the usage text.

use brain_eval::bench::config::{
    estimate_ingest_minutes, MEASURED_INGEST_THROUGHPUT_MEMORIES_PER_MINUTE,
};
use brain_eval::bench::core::instance::EvalInstance;
use brain_eval::bench::runner::PreparedDataset;
use brain_eval::bench::RunConfig;

fn ingest_estimate_population(instances: &[EvalInstance]) -> (usize, Option<usize>) {
    use std::collections::BTreeMap;

    let mut conversations = BTreeMap::new();
    for instance in instances {
        let key = instance
            .conversation_id
            .as_deref()
            .unwrap_or(&instance.question_id);
        conversations.entry(key).or_insert(instance);
    }
    let has_turn_information = conversations
        .values()
        .all(|instance| !instance.sessions.is_empty());
    let memories = has_turn_information.then(|| {
        conversations
            .values()
            .flat_map(|instance| instance.sessions.iter())
            .flat_map(|session| &session.turns)
            .filter(|turn| turn.is_encode_eligible())
            .count()
    });
    (conversations.len(), memories)
}

/// Print a compact, non-interactive estimate before the runner starts work.
pub fn print_cost_preface(dataset: &PreparedDataset, config: &RunConfig) {
    const VISIBLE_IDS: usize = 10;
    let instances = dataset.instances();
    let full_instance_count = dataset.full_count();
    let effective = dataset.concurrency(config.concurrency);
    println!(
        "  selection  {} matched, offset {}, {} selected",
        dataset.matched_count(),
        config.question_offset(),
        instances.len()
    );
    let ids: Vec<&str> = instances
        .iter()
        .take(VISIBLE_IDS)
        .map(|instance| instance.question_id.as_str())
        .collect();
    let remaining = instances.len() - ids.len();
    let ids = serde_json::json!(ids);
    if remaining == 0 {
        println!("  questions  {ids}");
    } else {
        println!("  questions  {ids} and {remaining} more");
    }
    println!(
        "  concurrency  {effective} conversation(s) in flight (requested {})",
        config.concurrency
    );
    let (conversations, memories) = ingest_estimate_population(instances);
    let fraction = if full_instance_count == 0 {
        0.0
    } else {
        instances.len() as f64 / full_instance_count as f64 * 100.0
    };

    println!("  cost estimate:");
    println!(
        "    instances : {} / {} ({fraction:.1}% of benchmark)",
        instances.len(),
        full_instance_count
    );
    match memories {
        Some(count) => {
            let estimate = estimate_ingest_minutes(count, conversations, effective);
            match estimate {
                Some(minutes) => println!(
                    "    ingest    : {count} memories, {} conversations, wait={} — estimated {minutes:.1} min (estimate; measured ceiling {MEASURED_INGEST_THROUGHPUT_MEMORIES_PER_MINUTE:.0} memories/min)",
                    conversations,
                    config.ingest_wait.id()
                ),
                None => println!(
                    "    ingest    : {count} memories, {} conversations, wait={} — duration unavailable",
                    conversations,
                    config.ingest_wait.id()
                ),
            }
        }
        None => println!(
            "    ingest    : turn information unavailable, {} conversations, wait={} — duration omitted",
            conversations,
            config.ingest_wait.id()
        ),
    }

    let (read_calls, read_mode) = if config.verify_memory_list {
        (0, " (memory-list verification)")
    } else if config.retrieval_only {
        (0, " (retrieval-only)")
    } else if !cfg!(feature = "live-llm") {
        (0, " (heuristic build)")
    } else {
        (
            instances
                .len()
                .saturating_mul(config.repetitions)
                .saturating_mul(config.arms.len()),
            "",
        )
    };
    println!(
        "    read LLM  : synthesis {read_calls}, answer judge {read_calls}, support judge {read_calls}{read_mode}",
    );
    let full_trace = std::env::var("BRAIN_EVAL_FULL_TRACE")
        .ok()
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false);
    println!(
        "    full trace: {}{}",
        if full_trace { "on" } else { "off" },
        if full_trace {
            " (adds server round-trips)"
        } else {
            ""
        }
    );
}

pub fn print_summary(report: &brain_eval::bench::report::BenchmarkReport) {
    println!("=== {} ===", report.meta.benchmark_name);
    print_metrics(&report.metrics);
}

/// Render the headline metrics, the answer-shape breakdown (one memory
/// vs a set vs honest abstention — how the router actually behaves), and
/// the committed-answer precision (the hard invariant: never confidently
/// wrong).
pub fn print_metrics(m: &brain_eval::bench::score::metrics::EvalMetrics) {
    let format_accuracy = |value: Option<f64>, precision: usize| {
        value.map_or_else(
            || "unavailable".to_owned(),
            |value| format!("{value:.precision$}"),
        )
    };
    println!("questions : {}", m.total_questions);
    println!(
        "accuracy  : {}   ({}/{}/{} correct/partial/incorrect)",
        format_accuracy(m.accuracy, 4),
        m.correct,
        m.partial,
        m.incorrect
    );
    let s = &m.answer_shape;
    println!(
        "shape     : single {} (acc {}) | many {} (acc {}) | abstained {} (acc {}) | errored {}",
        s.single,
        format_accuracy(s.single_accuracy, 3),
        s.many,
        format_accuracy(s.many_accuracy, 3),
        s.abstained,
        format_accuracy(s.abstained_accuracy, 3),
        s.errored,
    );
    println!(
        "precision : {}   ({} committed answers; fraction never scored incorrect)",
        s.committed_precision
            .map_or_else(|| "unavailable".to_owned(), |value| format!("{value:.4}")),
        s.committed
    );
    // Headline retrieval metric: did Brain surface the supporting context?
    // (LLM-judged, semantic — see Kamalloo 2023 / NoLiMa.)
    if let Some(c) = &m.context_recall {
        println!(
            "ctx-recall: {:.4}   ({}/{} answer-supporting; LLM-judged headline)",
            c.supported_rate, c.n_supported, c.n_judged
        );
    } else {
        println!("ctx-recall: n/a    (no LLM judge configured — run with --features live-llm)");
    }
    if let Some(r) = &m.retrieval {
        println!("{}", recall_line(r));
        // MRR is rank-based rather than lexical, so it stays informative
        // where the recall@k line above has already saturated.
        println!("mrr       : {:.4}", r.mrr);
    }
    println!(
        "latency   : write p50/p95 {}/{}    read p50/p95 {}/{}",
        m.latency
            .write_p50_ms
            .map_or_else(|| "unavailable".to_owned(), |v| format!("{v} ms")),
        m.latency
            .write_p95_ms
            .map_or_else(|| "unavailable".to_owned(), |v| format!("{v} ms")),
        m.latency
            .read_p50_ms
            .map_or_else(|| "unavailable".to_owned(), |v| format!("{v} ms")),
        m.latency
            .read_p95_ms
            .map_or_else(|| "unavailable".to_owned(), |v| format!("{v} ms")),
    );
}

/// Summary line for recall@k, labelled with the relevance rule that scored it.
fn recall_line(r: &brain_eval::bench::score::RetrievalStats) -> String {
    format!(
        "recall@k  : @1 {:.4}   @5 {:.4}   @10 {:.4}   ({})",
        r.recall_at_1,
        r.recall_at_5,
        r.recall_at_10,
        r.scoring.heading()
    )
}

pub fn print_usage() {
    eprintln!("{USAGE}");
}

/// The usage text, as a constant so the advertised benchmark names can be
/// checked against the dispatch that has to resolve them. A name printed here
/// and missing there exits 2 with "unknown benchmark" — the state `beam` was
/// in.
pub const USAGE: &str =
    "usage: brain-eval run [BENCHMARK] [OPTIONS]\n\
         \x20      brain-eval --version\n\
         \x20      brain-eval run --help\n\
         \n\
         benchmarks:\n\
         \x20 smoke           compiled-in Aurora corpus (zero config; Recall@1 canary)\n\
         \x20 lexical-stress  compiled-in no-overlap set (proves semantic, not substring, retrieval)\n\
         \x20 paraphrase-stress    compiled-in generated no-overlap triples + distractors (anti-overfit)\n\
         \x20 supersession-stress  compiled-in generated OLD->NEW updates (current-vs-prior direction)\n\
         \x20 rule-execution     compiled-in seeded rules + distractors (context execution)\n\
         \x20 dmr             DMR / MemGPT (file-backed)\n\
         \x20 longmemeval-s   LongMemEval-S (file-backed)\n\
         \x20 locomo          LoCoMo (file-backed)\n\
         \x20 beam            BEAM-100K (file-backed)\n\
         \n\
         file-backed benchmarks read their dataset from BRAIN_EVAL_DATASETS_DIR,\n\
         or from ~/brain-eval-datasets when it is unset. Every command resolves it\n\
         the same way and prints the directory it used.\n\
         --verify-memory-list (or BRAIN_EVAL_VERIFY_MEMORY_LIST=1) enables a list-only\n\
         diagnostic that skips per-question retrieval and grading.\n\
         \n\
         system commands:\n\
         \x20 probe [bench]   stage-by-stage want-vs-got; connects to an existing server by default\n\
         \x20                 (no bench = one controlled write+read; bench = smoke|locomo|beam|longmemeval-s|dmr)\n\
         \x20                 --endpoint selects the external server; --self-boot or BRAIN_EVAL_SELF_BOOT=1\n\
         \x20                 explicitly boots a throwaway brain:latest container\n\
         \x20                 self-boot requires BRAIN_EMBED_OPENAI_KEY for embeddings and\n\
         \x20                 BRAIN__LLM__API_KEY for mandatory namespace credential registration\n\
         \x20                 external namespaces also need registered LLM credentials\n\
         \x20                 file datasets resolve as above; BRAIN_EVAL_MAX_QUESTIONS caps the run\n\
         \x20 reclaim-latency open-loop recall and encode latency during reclaim (see --help)\n\
         \x20 acceptance      v1.0 acceptance suite (latency/throughput/recall/scenarios)\n\
         \x20                 --full (alias --scale) runs the reference-scale config\n\
         \x20                 (1M memories with restart-recovery, storage-footprint, and chaos gates)\n\
         \x20                 BRAIN_EVAL_RESTART_RECOVERY=1 adds restart-recovery to the smoke config\n\
         \x20                 the container gates need Docker, brain:latest, the brain-models volume,\n\
         \x20                 BRAIN_EMBED_OPENAI_KEY, and BRAIN__LLM__API_KEY\n\
         \x20 soak            sustained workload + drift sampling (BRAIN_EVAL_SOAK_SECS)\n\
         \x20                 default is the few-second dev-box smoke; --full (alias\n\
         \x20                 --reference) selects the 48h reference config — committed\n\
         \x20                 recall@1 floor, <=10%/48h RSS, 5-minute samples\n\
         \x20                 BRAIN_EVAL_SOAK_SECS overrides the duration of either, and a\n\
         \x20                 shortened reference run reports how few samples the drift\n\
         \x20                 and leak guards got\n\
         \x20 matrix          offline dataset availability, counts, types, and capabilities\n\
         \x20 namespace-wide  cross-space RECALL scope check (namespace-wide hits > space-scoped)\n\
         \x20 summary <file>  recompute metrics from a streamed .partial.jsonl\n\
         \x20                 (recover results from an interrupted run)\n\
         \x20 meta-judge <gold.jsonl>\n\
         \x20                 measure the JUDGE against human labels: agreement, lenient\n\
         \x20                 agreement, Cohen's kappa, signed bias, 3x3 confusion\n\
         \x20                 --heuristic grades with the heuristic judge (offline, no key);\n\
         \x20                 the default needs --features live-llm + BRAIN__LLM__API_KEY\n\
         \x20                 --json emits the report; --min-agreement/--min-kappa/--max-bias\n\
         \x20                 (all three) gate the exit code. No server, no dataset.\n\
         \x20 lanes --space <uuid>\n\
         \x20                 retrieval-only per-lane recall@k and MRR over an already\n\
         \x20                 ingested space: no synthesiser, no judge, no LLM key. Ground\n\
         \x20                 truth comes from LoCoMo's own evidence arrays. --repeat N\n\
         \x20                 reports the spread over repetitions on fixed inputs, which is\n\
         \x20                 the instrument's noise floor; --label names the engine config\n\
         \n\
         env: BRAIN_EVAL_ENDPOINT, BRAIN_EVAL_MAX_QUESTIONS, BRAIN_EVAL_TOP_K,\n\
         \x20    BRAIN_EVAL_OUTPUT_DIR, BRAIN_EVAL_FORMATS, BRAIN_EVAL_QUESTION_TYPES,\n\
         \x20    BRAIN_EVAL_NO_DRAIN, BRAIN_EVAL_DRAIN_ADMIN_PORT, BRAIN_EVAL_INGEST_WAIT\n\
         \n\
         auth (external server only; the docker-boot harness sets these itself):\n\
         \x20    BRAIN_EVAL_ADMIN_SECRET   required to mint data-plane keys via the admin plane\n\
         \x20    BRAIN_EVAL_ADMIN_PORT     admin listener port (default 9092)\n\
         \x20    BRAIN_EVAL_NAMESPACE      tenant the run writes under (default eval)";

/// The benchmark names [`USAGE`] advertises, read out of its `benchmarks:`
/// block. The block ends at the first blank line, so the system commands
/// below it are not benchmarks and are not returned.
#[cfg(test)]
pub fn advertised_benchmarks(usage: &str) -> Vec<&str> {
    usage
        .lines()
        .skip_while(|line| line.trim() != "benchmarks:")
        .skip(1)
        .take_while(|line| !line.trim().is_empty())
        .filter_map(|line| line.split_whitespace().next())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_eval::bench::core::instance::{QuestionType, Session};
    use brain_eval::client::turn::TurnRecord;

    #[test]
    fn ingest_estimate_counts_eligible_turns_once_per_conversation() {
        let turn = |role: &str, content: &str| TurnRecord {
            role: role.to_owned(),
            content: content.to_owned(),
            occurred_at_unix_nanos: None,
        };
        let first = EvalInstance {
            question_id: "q1".to_owned(),
            question: "What did the user say?".to_owned(),
            answer: "first".to_owned(),
            question_type: QuestionType::SingleHop,
            dataset_category: None,
            conversation_id: Some("c1".to_owned()),
            sessions: vec![
                Session {
                    session_id: "s1".to_owned(),
                    turns: vec![
                        turn("user", "first"),
                        turn("assistant", "assistant reply"),
                        turn("user", " \t\n\u{2003}"),
                    ],
                },
                Session {
                    session_id: "s2".to_owned(),
                    turns: vec![turn("system", "system message"), turn("user", "second")],
                },
            ]
            .into(),
        };
        let second = EvalInstance {
            question_id: "q2".to_owned(),
            ..first.clone()
        };
        assert_eq!(ingest_estimate_population(&[first, second]), (1, Some(2)));
    }

    #[test]
    fn recall_line_is_labelled_by_its_scoring() {
        use brain_eval::bench::score::retrieval::RetrievalScoring;
        use brain_eval::bench::score::RetrievalStats;

        for scoring in [
            RetrievalScoring::AnswerSubstring,
            RetrievalScoring::EvidenceTurns,
        ] {
            let line = recall_line(&RetrievalStats {
                scoring,
                ..RetrievalStats::default()
            });
            assert!(line.contains(scoring.heading()), "{line}");
        }
        let evidence = recall_line(&RetrievalStats {
            scoring: RetrievalScoring::EvidenceTurns,
            ..RetrievalStats::default()
        });
        assert!(!evidence.contains("DEPRECATED"), "{evidence}");
    }

    #[test]
    fn the_benchmarks_block_parses_to_the_advertised_names() {
        // Guards the parser itself: a selector that matched nothing would let
        // the dispatch cross-check below pass vacuously.
        let names = advertised_benchmarks(USAGE);
        assert!(
            names.len() >= 8,
            "expected the whole benchmarks block, got {names:?}"
        );
        assert!(names.contains(&"smoke"), "{names:?}");
        assert!(names.contains(&"locomo"), "{names:?}");
        assert!(names.contains(&"beam"), "{names:?}");
        // The block stops before the system commands.
        assert!(!names.contains(&"probe"), "{names:?}");
        assert!(!names.contains(&"meta-judge"), "{names:?}");
    }

    #[test]
    fn help_contract_requires_explicit_self_boot_and_both_credentials() {
        assert!(USAGE.contains("connects to an existing server by default"));
        assert!(USAGE.contains("--self-boot or BRAIN_EVAL_SELF_BOOT=1"));
        assert!(USAGE.contains("self-boot requires BRAIN_EMBED_OPENAI_KEY for embeddings"));
        assert!(
            USAGE.contains("BRAIN__LLM__API_KEY for mandatory namespace credential registration")
        );
        assert!(USAGE.contains("external namespaces also need registered LLM credentials"));
        assert!(USAGE.contains("--verify-memory-list (or BRAIN_EVAL_VERIFY_MEMORY_LIST=1)"));
        assert!(USAGE.contains("diagnostic that skips per-question retrieval and grading"));
        assert!(USAGE.contains("reclaim-latency"));
        assert!(advertised_benchmarks(USAGE).contains(&"beam"));
    }
}
