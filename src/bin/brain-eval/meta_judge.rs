//! `meta-judge` — measure the judge against human labels. No server, no
//! dataset: a gold file and the judge under test.

use std::process::ExitCode;

#[cfg(feature = "live-llm")]
use brain_eval::bench::score::llm_judge::LlmJudge;
use brain_eval::cli::{JudgeArgs, JudgeTarget};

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

enum PreparedJudge {
    Heuristic,
    #[cfg(feature = "live-llm")]
    Llm(LlmJudge),
}

impl PreparedJudge {
    fn prepare(target: JudgeTarget) -> Result<Self, String> {
        match target {
            JudgeTarget::Heuristic => Ok(Self::Heuristic),
            #[cfg(feature = "live-llm")]
            JudgeTarget::Llm => LlmJudge::from_environment(&brain_eval::config::process_environment())
                .map_err(|error| error.to_string())?
                .map(Self::Llm)
                .ok_or_else(|| {
                    "no LLM judge is configured: set BRAIN__LLM__API_KEY (and optionally \
                     BRAIN_EVAL_JUDGE_MODEL), or pass --judge heuristic to meta-evaluate the heuristic judge \
                     offline"
                        .to_owned()
                }),
            #[cfg(not(feature = "live-llm"))]
            JudgeTarget::Llm => {
                brain_eval::llm::model_from_environment(
                    "BRAIN_EVAL_JUDGE_MODEL",
                    &brain_eval::config::process_environment(),
                )
                    .map_err(|error| error.to_string())?;
                Err(
                    "this binary was built without the `live-llm` feature, so it contains no LLM judge to \
                     measure. Rebuild with `cargo build --bin brain-eval --features live-llm`, or pass \
                     --judge heuristic to meta-evaluate the heuristic judge offline."
                        .to_owned(),
                )
            }
        }
    }
}

/// Whether `target` can emit only correct or incorrect, never partial.
///
/// Neither judge can: the `v3` LLM verdict prompt returns correct or
/// incorrect, and the heuristic judge has no half-credit bucket. So a gold
/// `partial` label caps exact agreement against either target. The ceiling
/// depends on the judge's verdict range, not on which judge it is.
const fn is_binary(target: JudgeTarget) -> bool {
    match target {
        JudgeTarget::Llm | JudgeTarget::Heuristic => true,
    }
}

/// `brain-eval diag judge <gold.jsonl>` — run the judge over a human-labeled
/// set and report how far it agrees.
///
/// This measures the judge, not the system: no server, no dataset, no ingest.
/// Every accuracy figure this rig publishes is the judge's opinion, and until
/// this command has been run over real human labels there is no evidence that
/// opinion tracks a human's.
pub async fn meta_judge_cmd(args: &JudgeArgs) -> ExitCode {
    use brain_eval::bench::score::meta_judge::{meta_evaluate, GoldItem, LabeledVerdict};

    let gold_path = args.gold().display().to_string();
    let judge = match PreparedJudge::prepare(args.target()) {
        Ok(judge) => judge,
        Err(error) => {
            eprintln!("error: diag judge: {error}");
            return ExitCode::from(1);
        }
    };

    let text = match std::fs::read_to_string(args.gold()) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("error: diag judge: cannot read {}: {error}", gold_path);
            return ExitCode::from(1);
        }
    };
    let items: Vec<GoldItem> = match brain_eval::bench::score::meta_judge::parse_gold_set(&text) {
        Ok(items) => items,
        Err(error) => {
            eprintln!("error: diag judge: {}: {error}", gold_path);
            return ExitCode::from(1);
        }
    };

    println!("brain-eval :: judge meta-evaluation");
    println!("  gold file : {} ({} items)", gold_path, items.len());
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
            "error: diag judge: no gradable pairs — the judge returned no verdict for any item"
        );
        return ExitCode::from(1);
    };

    if args.json() {
        // The interval travels with the rate in JSON too: a consumer that gets
        // only `exact_agreement` has no way to tell a 3-item run from a
        // 300-item one, which is the misuse the text output guards against.
        let payload = serde_json::json!({
            "gold_file": gold_path,
            "judge": judge_id,
            "heuristic_fallbacks": heuristic_fallbacks,
            "report": report,
            "agreement_interval": report.agreement_interval(),
        });
        match serde_json::to_string_pretty(&payload) {
            Ok(json) => println!("{json}"),
            Err(error) => {
                eprintln!("error: diag judge: cannot serialize the report: {error}");
                return ExitCode::from(1);
            }
        }
    } else {
        print!("{}", report.to_text(&judge_id));
        print!("{}", meta_judge_caveats(&report, args.target()));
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

    match args.gate() {
        None => ExitCode::SUCCESS,
        Some(gate) => {
            if report.passes(gate.min_agreement, gate.min_kappa, gate.max_bias) {
                println!("gate      : PASS");
                ExitCode::SUCCESS
            } else {
                eprintln!(
                    "diag judge: FAIL — agreement {:.4} (>= {:.4}), kappa {:.4} (>= {:.4}), \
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
    target: JudgeTarget,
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
    if is_binary(target) {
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

    #[cfg(unix)]
    #[test]
    fn explicit_heuristic_ignores_invalid_model() {
        use std::io::Write;
        use std::process::{Command, Stdio};

        const CHILD: &str = "BRAIN_EVAL_META_JUDGE_HEURISTIC_TEST";
        const TEST: &str = "meta_judge::tests::explicit_heuristic_ignores_invalid_model";
        if std::env::var_os(CHILD).is_some() {
            assert_eq!(
                crate::dispatch_args(&[
                    "diag",
                    "judge",
                    "/dev/stdin",
                    "--judge",
                    "heuristic",
                    "--json"
                ]),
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
        let fixture = r#"{"id":"q1","question_type":"single_hop","question":"Which planet?","system_answer":"Mars","reference_answer":"Mars","gold":"correct"}"#;
        writeln!(child.stdin.take().unwrap(), "{fixture}").unwrap();
        let output = child.wait_with_output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success(), "{output:?}");
        assert!(
            stdout.contains("1 passed") && stdout.contains("\"judge\": \"heuristic\""),
            "{stdout}"
        );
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
        let text = meta_judge_caveats(&report, JudgeTarget::Heuristic);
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
        let text = meta_judge_caveats(&report, JudgeTarget::Llm);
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
        for target in [JudgeTarget::Heuristic, JudgeTarget::Llm] {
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
        let text = meta_judge_caveats(&report, JudgeTarget::Llm);
        assert!(
            text.contains("1 of 1 graded gold labels are `partial`"),
            "{text}"
        );
        assert!(text.contains("cannot exceed 0.0000"), "{text}");
    }
}
