//! `meta-judge` — measure the judge against human labels. No server, no
//! dataset: a gold file and the judge under test.

use std::process::ExitCode;

#[cfg(feature = "live-llm")]
use brain_eval::bench::score::llm_judge::LlmJudge;

use crate::not_a_result_exit;

/// How many judge calls `meta-judge` keeps in flight. Gold sets are small
/// (tens to a few hundred items), so this exists to stop a 500-item set taking
/// twenty minutes — not to push throughput. Kept modest because a meta-eval is
/// a credibility check: tripping a provider rate limit would convert real
/// disagreement data into heuristic fallbacks.
///
/// Only the LLM path is concurrent, so this is dead code without the feature
/// that builds that path — and CI denies warnings.
#[cfg(feature = "live-llm")]
const META_JUDGE_CONCURRENCY: usize = 4;

const META_JUDGE_USAGE: &str = "usage: brain-eval meta-judge <gold.jsonl> [--heuristic] [--json]\n\
     \x20            [--min-agreement F --min-kappa F --max-bias F]";

/// Which judge a `meta-judge` run measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MetaJudgeTarget {
    /// The configured LLM judge — the one whose verdicts headline the reports,
    /// and therefore the one whose agreement with humans is unmeasured until
    /// this command is run. Needs `--features live-llm` and a provider key.
    Llm,
    /// The heuristic judge. Offline, free, always available — so this is the
    /// path that exercises the command without spending anything.
    Heuristic,
}

enum PreparedJudge {
    Heuristic,
    #[cfg(feature = "live-llm")]
    Llm(LlmJudge),
}

impl PreparedJudge {
    fn prepare(target: MetaJudgeTarget) -> Result<Self, String> {
        match target {
            MetaJudgeTarget::Heuristic => Ok(Self::Heuristic),
            #[cfg(feature = "live-llm")]
            MetaJudgeTarget::Llm => LlmJudge::from_env()
                .map_err(|error| error.to_string())?
                .map(Self::Llm)
                .ok_or_else(|| {
                    "no LLM judge is configured: set BRAIN__LLM__API_KEY (and optionally \
                     BRAIN_EVAL_JUDGE_MODEL), or pass --heuristic to meta-evaluate the heuristic judge \
                     offline"
                        .to_owned()
                }),
            #[cfg(not(feature = "live-llm"))]
            MetaJudgeTarget::Llm => {
                brain_eval::llm::model_from_env("BRAIN_EVAL_JUDGE_MODEL")
                    .map_err(|error| error.to_string())?;
                Err(
                    "this binary was built without the `live-llm` feature, so it contains no LLM judge to \
                     measure. Rebuild with `cargo build --bin brain-eval --features live-llm`, or pass \
                     --heuristic to meta-evaluate the heuristic judge offline."
                        .to_owned(),
                )
            }
        }
    }
}

impl MetaJudgeTarget {
    /// Can this judge emit `Verdict::Partial` at all?
    ///
    /// Neither can: the `v3` LLM verdict prompt returns correct or incorrect,
    /// and the heuristic judge's half-credit bucket was removed once it was
    /// measured (landing in it moved the odds ~9 points against a 67% base
    /// rate, while 0.5 asserts 50%). So a gold `partial` label caps exact
    /// agreement against *either* target.
    ///
    /// A predicate rather than an unconditional branch, because the thing the
    /// ceiling depends on is the judge's verdict range, not which judge it is —
    /// a three-way judge would have to flip this, not find the branch.
    const fn is_binary(self) -> bool {
        match self {
            Self::Llm | Self::Heuristic => true,
        }
    }
}

/// Pass/fail thresholds for a run. All three or none: `JudgeMetaReport::passes`
/// takes all three and there is no defensible default for any of them, so
/// filling in the two a caller omitted would be inventing a bar.
#[derive(Debug, Clone, Copy, PartialEq)]
struct MetaJudgeGate {
    min_agreement: f64,
    min_kappa: f64,
    max_bias: f64,
}

/// Parsed `meta-judge` arguments.
#[derive(Debug, Clone, PartialEq)]
struct MetaJudgeArgs {
    gold_path: String,
    target: MetaJudgeTarget,
    json: bool,
    gate: Option<MetaJudgeGate>,
}

/// Parse `meta-judge`'s arguments. Pure, so the flag handling is testable
/// without a gold file or a key.
///
/// Stricter than the other subcommands' flag parsing: an unknown flag is an
/// error rather than being ignored. `meta-judge` has one positional argument,
/// and silently ignoring `--min-kappa=0.6` (say, misspelled) would report an
/// ungated run as a passing one.
fn parse_meta_judge_args(rest: &[String]) -> Result<MetaJudgeArgs, String> {
    const THRESHOLD_FLAGS: [&str; 3] = ["--min-agreement", "--min-kappa", "--max-bias"];

    let mut gold_path: Option<String> = None;
    let mut target = MetaJudgeTarget::Llm;
    let mut json = false;
    let mut thresholds: [Option<f64>; 3] = [None; 3];

    let mut index = 0;
    while index < rest.len() {
        let arg = rest[index].as_str();
        index += 1;
        match arg {
            "--heuristic" => target = MetaJudgeTarget::Heuristic,
            "--llm" => target = MetaJudgeTarget::Llm,
            "--json" => json = true,
            _ => {
                let (name, inline) = match arg.split_once('=') {
                    Some((name, value)) => (name, Some(value.to_owned())),
                    None => (arg, None),
                };
                if let Some(slot) = THRESHOLD_FLAGS.iter().position(|flag| *flag == name) {
                    let raw = match inline {
                        Some(value) => value,
                        None => {
                            let next = rest
                                .get(index)
                                .ok_or_else(|| format!("{name} needs a value"))?;
                            index += 1;
                            next.clone()
                        }
                    };
                    let value: f64 = raw
                        .parse()
                        .map_err(|_| format!("{name}: `{raw}` is not a number"))?;
                    thresholds[slot] = Some(value);
                } else if arg.starts_with("--") {
                    return Err(format!(
                        "unknown flag `{arg}` (meta-judge grades a file; it needs no server)"
                    ));
                } else if gold_path.is_some() {
                    return Err(format!(
                        "unexpected argument `{arg}`: one gold file at a time"
                    ));
                } else {
                    gold_path = Some(arg.to_owned());
                }
            }
        }
    }

    let gold_path = gold_path.ok_or_else(|| "a gold label file is required".to_owned())?;
    let gate = match thresholds {
        [Some(min_agreement), Some(min_kappa), Some(max_bias)] => Some(MetaJudgeGate {
            min_agreement,
            min_kappa,
            max_bias,
        }),
        [None, None, None] => None,
        _ => {
            return Err(
                "the gate needs all three of --min-agreement, --min-kappa and --max-bias; \
                 there is no defensible default for the ones left out"
                    .to_owned(),
            )
        }
    };

    Ok(MetaJudgeArgs {
        gold_path,
        target,
        json,
        gate,
    })
}

/// `brain-eval meta-judge <gold.jsonl>` — run the judge over a human-labeled
/// set and report how far it agrees.
///
/// This measures the judge, not the system: no server, no dataset, no ingest.
/// Every accuracy figure this rig publishes is the judge's opinion, and until
/// this command has been run over real human labels there is no evidence that
/// opinion tracks a human's.
pub async fn meta_judge_cmd(rest: &[String]) -> ExitCode {
    use brain_eval::bench::score::meta_judge::{meta_evaluate, GoldItem, LabeledVerdict};

    let args = match parse_meta_judge_args(rest) {
        Ok(args) => args,
        Err(error) => {
            eprintln!("error: meta-judge: {error}");
            eprintln!("{META_JUDGE_USAGE}");
            return ExitCode::from(2);
        }
    };

    let judge = match PreparedJudge::prepare(args.target) {
        Ok(judge) => judge,
        Err(error) => {
            eprintln!("error: meta-judge: {error}");
            return ExitCode::from(1);
        }
    };

    let text = match std::fs::read_to_string(&args.gold_path) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("error: meta-judge: cannot read {}: {error}", args.gold_path);
            return ExitCode::from(1);
        }
    };
    let items: Vec<GoldItem> = match brain_eval::bench::score::meta_judge::parse_gold_set(&text) {
        Ok(items) => items,
        Err(error) => {
            eprintln!("error: meta-judge: {}: {error}", args.gold_path);
            return ExitCode::from(1);
        }
    };

    println!("brain-eval :: judge meta-evaluation");
    println!("  gold file : {} ({} items)", args.gold_path, items.len());
    println!();

    let (judge_id, judge_verdicts, heuristic_fallbacks) = match judge {
        PreparedJudge::Heuristic => heuristic_verdicts(&items),
        #[cfg(feature = "live-llm")]
        PreparedJudge::Llm(judge) => llm_verdicts(&judge, &items).await,
    };

    let labels: Vec<LabeledVerdict> = items
        .iter()
        .zip(judge_verdicts.iter())
        .map(|(item, judge)| LabeledVerdict::new(item.gold, *judge))
        .collect();
    let Some(report) = meta_evaluate(&labels) else {
        eprintln!(
            "error: meta-judge: no gradable pairs — the judge returned no verdict for any item"
        );
        return ExitCode::from(1);
    };

    if args.json {
        // The interval travels with the rate in JSON too: a consumer that gets
        // only `exact_agreement` has no way to tell a 3-item run from a
        // 300-item one, which is the misuse the text output guards against.
        let payload = serde_json::json!({
            "gold_file": args.gold_path,
            "judge": judge_id,
            "heuristic_fallbacks": heuristic_fallbacks,
            "report": report,
            "agreement_interval": report.agreement_interval(),
        });
        match serde_json::to_string_pretty(&payload) {
            Ok(json) => println!("{json}"),
            Err(error) => {
                eprintln!("error: meta-judge: cannot serialize the report: {error}");
                return ExitCode::from(1);
            }
        }
    } else {
        print!("{}", report.to_text(&judge_id));
        print!("{}", meta_judge_caveats(&report, args.target));
    }

    // A fallback means some verdicts came from the heuristic judge, not the
    // judge named in the header — so the agreement figure is not that judge's
    // and must not be quoted as it.
    if heuristic_fallbacks > 0 {
        return not_a_result_exit(&format!(
            "{heuristic_fallbacks} of {} verdicts fell back to the heuristic judge (failed or \
             unparseable LLM reply), so the measured agreement is not {judge_id}'s",
            items.len()
        ));
    }

    match args.gate {
        None => ExitCode::SUCCESS,
        Some(gate) => {
            if report.passes(gate.min_agreement, gate.min_kappa, gate.max_bias) {
                println!("gate      : PASS");
                ExitCode::SUCCESS
            } else {
                eprintln!(
                    "meta-judge: FAIL — agreement {:.4} (>= {:.4}), kappa {:.4} (>= {:.4}), \
                     |bias| {:.4} (<= {:.4})",
                    report.exact_agreement,
                    gate.min_agreement,
                    report.cohens_kappa,
                    gate.min_kappa,
                    report.score_bias.abs(),
                    gate.max_bias
                );
                ExitCode::from(1)
            }
        }
    }
}

/// Render the two things a reader must know before quoting the numbers above:
/// how wide the interval on this sample size is, and whether the judge could
/// even have produced the gold labels it was scored against.
///
/// Every figure here is derived from `report`, never from the caller's item
/// list: the report counts graded pairs only, and a ceiling or an interval
/// computed over a different denominator than the rate it qualifies is wrong
/// by exactly the pairs the report dropped.
///
/// Returns the lines rather than printing them, so the claims they make are
/// assertable — these are the two lines most likely to be quoted out of
/// context.
fn meta_judge_caveats(
    report: &brain_eval::bench::score::meta_judge::JudgeMetaReport,
    target: MetaJudgeTarget,
) -> String {
    use brain_eval::bench::core::outcome::Verdict;

    let mut out = String::new();

    // Agreement is `k` matches out of `n` items, i.e. a binomial proportion,
    // and the interval is Wilson's. It is NOT a bootstrap: a gold set the
    // judge agrees with throughout — the first thing anyone runs — gives every
    // resample the same mean, and the collapsed `±0.0000` that printed claims
    // infinite precision from three items. See `meta_judge::wilson_interval`
    // for why Wilson rather than Clopper-Pearson, and for the independence
    // assumption a stratified or single-conversation gold set breaks.
    //
    // Printed as explicit bounds, not `point ± h`: the Wilson interval is
    // asymmetric about the observed rate, and `±` is the notation that made
    // the old output readable as a precision claim.
    if let Some(ci) = report.agreement_interval() {
        out.push_str(&format!(
            "interval  : agreement {:.4}   95% CI [{:.4}, {:.4}] \
             (Wilson score interval on a binomial proportion, {}/{} graded items)\n",
            ci.point, ci.lower, ci.upper, ci.successes, ci.n
        ));
    }

    // Both judges are binary — correct or incorrect, never partial — so a gold
    // `partial` cannot be matched exactly however good the judge is. Reported
    // as a ceiling rather than left to be mistaken for judge error.
    if target.is_binary() {
        let partials = report.gold_label_count(Verdict::Partial);
        if partials > 0 {
            #[allow(clippy::cast_precision_loss)]
            let ceiling = 1.0 - partials as f64 / report.n as f64;
            out.push_str(&format!(
                "ceiling   : {partials} of {} graded gold labels are `partial`, and this judge \
                 is binary (correct/incorrect only) — exact agreement cannot exceed \
                 {ceiling:.4}. Read the lenient rate for these, or label them \
                 correct/incorrect.\n",
                report.n
            ));
        }
    }
    out
}

/// Grade every gold item with the heuristic judge. Offline and free, so this
/// is the path that exercises `meta-judge` end to end with no key — and the
/// heuristic judge's own agreement is worth knowing, since it is what every
/// LLM judge failure silently falls back to.
fn heuristic_verdicts(
    items: &[brain_eval::bench::score::meta_judge::GoldItem],
) -> (
    String,
    Vec<brain_eval::bench::core::outcome::Verdict>,
    usize,
) {
    let verdicts = items
        .iter()
        .map(|item| {
            brain_eval::bench::score::judge_answer_heuristic(
                &item.id,
                item.question_type,
                &item.reference_answer,
                &item.system_answer,
            )
            .verdict
        })
        .collect();
    ("heuristic".to_owned(), verdicts, 0)
}

/// Grade every gold item with the prepared LLM judge.
#[cfg(feature = "live-llm")]
async fn llm_verdicts(
    judge: &LlmJudge,
    items: &[brain_eval::bench::score::meta_judge::GoldItem],
) -> (
    String,
    Vec<brain_eval::bench::core::outcome::Verdict>,
    usize,
) {
    use futures::StreamExt;

    // `buffered`, not `buffer_unordered`: the verdicts are zipped back onto
    // the gold items positionally, so the order is load-bearing.
    let verdicts = futures::stream::iter(items.iter().map(|item| async move {
        judge
            .judge(
                &item.id,
                item.question_type,
                &item.question,
                &item.reference_answer,
                &item.system_answer,
            )
            .await
            .verdict
    }))
    .buffered(META_JUDGE_CONCURRENCY)
    .collect::<Vec<_>>()
    .await;

    (judge.describe(), verdicts, judge.heuristic_fallback_count())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(args: &[&str]) -> Vec<String> {
        args.iter().map(|a| (*a).to_owned()).collect()
    }

    #[cfg(unix)]
    #[test]
    fn explicit_heuristic_ignores_invalid_model() {
        use std::io::Write;
        use std::process::{Command, Stdio};

        const CHILD: &str = "BRAIN_EVAL_META_JUDGE_HEURISTIC_TEST";
        const TEST: &str = "meta_judge::tests::explicit_heuristic_ignores_invalid_model";
        if std::env::var_os(CHILD).is_some() {
            assert_eq!(
                crate::dispatch(&argv(&[
                    "meta-judge",
                    "/dev/stdin",
                    "--heuristic",
                    "--json"
                ])),
                ExitCode::SUCCESS
            );
            return;
        }

        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TEST, "--nocapture"])
            .env(CHILD, "1")
            .env("BRAIN_EVAL_JUDGE_MODEL", "gpt-5")
            .env("BRAIN__LLM__MODEL", "gpt-4")
            .env_remove("BRAIN__LLM__API_KEY")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        writeln!(
            child.stdin.take().unwrap(),
            "{}",
            r#"{"id":"q1","question_type":"single_hop","question":"Which planet?","system_answer":"Mars","reference_answer":"Mars","gold":"correct"}"#
        )
        .unwrap();
        let output = child.wait_with_output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success(), "{output:?}");
        assert!(
            stdout.contains("1 passed") && stdout.contains("\"judge\": \"heuristic\""),
            "{stdout}"
        );
    }

    #[test]
    fn meta_judge_usage_is_reachable_from_the_help_text() {
        // The usage block is the only discovery path for a subcommand.
        assert!(META_JUDGE_USAGE.contains("meta-judge"));
    }

    #[test]
    fn meta_judge_args_defaults_to_the_llm_judge() {
        let args = parse_meta_judge_args(&argv(&["gold/labels.jsonl"])).expect("one path");
        assert_eq!(args.gold_path, "gold/labels.jsonl");
        assert_eq!(args.target, MetaJudgeTarget::Llm);
        assert!(!args.json);
        assert!(args.gate.is_none(), "no gate unless asked for");
    }

    #[test]
    fn meta_judge_args_parse_flags_in_either_form() {
        let args = parse_meta_judge_args(&argv(&[
            "--heuristic",
            "g.jsonl",
            "--json",
            "--min-agreement=0.8",
            "--min-kappa",
            "0.6",
            "--max-bias=0.05",
        ]))
        .expect("well-formed");
        assert_eq!(args.gold_path, "g.jsonl");
        assert_eq!(args.target, MetaJudgeTarget::Heuristic);
        assert!(args.json);
        let gate = args.gate.expect("all three thresholds given");
        assert!((gate.min_agreement - 0.8).abs() < 1e-9);
        assert!((gate.min_kappa - 0.6).abs() < 1e-9);
        assert!((gate.max_bias - 0.05).abs() < 1e-9);
    }

    #[test]
    fn meta_judge_args_reject_a_partial_gate() {
        // Filling in the two thresholds a caller omitted would invent a bar
        // and report an ungated run as a pass.
        let error = parse_meta_judge_args(&argv(&["g.jsonl", "--min-agreement", "0.8"]))
            .expect_err("partial gate");
        assert!(error.contains("all three"), "{error}");
    }

    #[test]
    fn meta_judge_args_reject_bad_input() {
        assert!(parse_meta_judge_args(&[])
            .expect_err("no path")
            .contains("gold label file"));
        assert!(parse_meta_judge_args(&argv(&["a.jsonl", "b.jsonl"]))
            .expect_err("two paths")
            .contains("one gold file"));
        // An unknown flag must not be silently ignored.
        assert!(
            parse_meta_judge_args(&argv(&["g.jsonl", "--endpoint=1.2.3.4:9090"]))
                .expect_err("no endpoint for meta-judge")
                .contains("unknown flag")
        );
        assert!(parse_meta_judge_args(&argv(&["g.jsonl", "--min-kappa"]))
            .expect_err("flag without value")
            .contains("needs a value"));
        assert!(
            parse_meta_judge_args(&argv(&["g.jsonl", "--max-bias", "soon"]))
                .expect_err("not a number")
                .contains("not a number")
        );
    }

    #[test]
    fn meta_judge_threshold_value_is_not_mistaken_for_the_path() {
        // `0.8` is a bare token that follows a flag — taking the first
        // non-`--` argument as the path would read the gold file as "0.8".
        let args = parse_meta_judge_args(&argv(&[
            "--min-agreement",
            "0.8",
            "--min-kappa",
            "0.6",
            "--max-bias",
            "0.05",
            "gold.jsonl",
        ]))
        .expect("well-formed");
        assert_eq!(args.gold_path, "gold.jsonl");
    }

    /// Build a report from gold/judge verdict pairs.
    fn meta_report(
        pairs: &[(
            brain_eval::bench::core::outcome::Verdict,
            brain_eval::bench::core::outcome::Verdict,
        )],
    ) -> brain_eval::bench::score::meta_judge::JudgeMetaReport {
        use brain_eval::bench::score::meta_judge::{meta_evaluate, LabeledVerdict};
        let labels: Vec<LabeledVerdict> = pairs
            .iter()
            .map(|&(gold, judge)| LabeledVerdict::new(gold, judge))
            .collect();
        meta_evaluate(&labels).expect("non-empty")
    }

    #[test]
    fn a_small_perfect_gold_set_does_not_claim_infinite_precision() {
        // The regression: the bootstrap over three identical 0/1 indicators
        // reported `agreement 1.0000 ±0.0000`, which claims a judge validated
        // to the fourth decimal from three items. Three agreeing items cannot
        // rule out a judge that agrees two times in three.
        use brain_eval::bench::core::outcome::Verdict::{Correct, Incorrect, Partial};

        let report = meta_report(&[
            (Correct, Correct),
            (Partial, Partial),
            (Incorrect, Incorrect),
        ]);
        let text = meta_judge_caveats(&report, MetaJudgeTarget::Heuristic);
        assert!(!text.contains("±"), "no symmetric half-width: {text}");
        assert!(
            !text.contains("0.0000]"),
            "the lower bound is not 0: {text}"
        );
        assert!(text.contains("[0.4385, 1.0000]"), "{text}");
        // Named in the output, not left for the reader to assume.
        assert!(text.contains("Wilson"), "{text}");
        assert!(text.contains("binomial"), "{text}");
        assert!(text.contains("3/3 graded items"), "{text}");
    }

    #[test]
    fn a_single_disagreeing_item_does_not_claim_zero_agreement() {
        use brain_eval::bench::core::outcome::Verdict::{Correct, Incorrect};

        let report = meta_report(&[(Correct, Incorrect)]);
        let text = meta_judge_caveats(&report, MetaJudgeTarget::Llm);
        assert!(text.contains("agreement 0.0000"), "{text}");
        assert!(
            !text.contains("[0.0000, 0.0000]") && !text.contains("±"),
            "one miss is not proof of 0% agreement: {text}"
        );
    }

    #[test]
    fn the_partial_ceiling_applies_to_the_heuristic_judge_too() {
        // The heuristic judge's half-credit bucket was removed, so it is as
        // binary as the LLM prompt and a gold `partial` caps exact agreement
        // against it as well. Gating the note on `Llm` hid that.
        use brain_eval::bench::core::outcome::Verdict::{Correct, Incorrect, Partial};

        let report = meta_report(&[(Correct, Correct), (Partial, Correct), (Partial, Incorrect)]);
        for target in [MetaJudgeTarget::Heuristic, MetaJudgeTarget::Llm] {
            let text = meta_judge_caveats(&report, target);
            // 2 of 3 gold labels are `partial`, so exact agreement <= 1/3.
            assert!(
                text.contains("2 of 3 graded gold labels are `partial`"),
                "{target:?}: {text}"
            );
            assert!(text.contains("cannot exceed 0.3333"), "{target:?}: {text}");
        }
    }

    #[test]
    fn the_ceiling_denominator_is_the_graded_pairs_not_the_input_items() {
        // An ungraded judge verdict leaves the report's `n` below the caller's
        // item count. A ceiling over the larger denominator would understate
        // the cap — here 1 - 1/2 = 0.5000 rather than the true 1 - 1/1.
        use brain_eval::bench::core::outcome::Verdict::{NotJudged, Partial};

        let report = meta_report(&[(Partial, Partial), (Partial, NotJudged)]);
        assert_eq!(report.n, 1);
        let text = meta_judge_caveats(&report, MetaJudgeTarget::Llm);
        assert!(
            text.contains("1 of 1 graded gold labels are `partial`"),
            "{text}"
        );
        assert!(text.contains("cannot exceed 0.0000"), "{text}");
    }
}
