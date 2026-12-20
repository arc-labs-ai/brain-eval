# brain-eval

Evaluation, benchmarking, and report generation for [Brain](https://github.com/arc-labs-ai/brain-db) — the cognitive substrate for AI agents.

A client-side rig that talks to a running `brain-server` over the wire (via `brain-db-sdk`), drives a benchmark dataset through the cognitive ops loop (ENCODE → RECALL), judges answers against ground truth, and produces a `BenchmarkReport` in JSON + plain-text form.

## Comparability limit

Reports record dataset-byte hashes, question counts, pipeline commit and dirty-tree state, top-k contract evidence, context-budget behavior, and task completeness. The public leaderboard does not disclose its Overall weighting, denominator rules, judge model settings, rubric, or capability-score derivation. Our per-dataset metrics can be compared with published per-dataset numbers only under a stated protocol; our overall and per-capability figures are our aggregation and must not be presented as leaderboard-comparable scores.

Each benchmark declares its retrieval signal metric. Smoke and DMR use substring recall; lexical-stress and paraphrase-stress are deliberate no-overlap sets, so their substring recall is not meaningful and context recall carries the signal; LoCoMo and LongMemEval are free-form and use context recall. Reports name this metric beside the retrieval figures while retaining the other diagnostics.

Two further limits bound every figure this crate publishes, and both are
measured — from this repo's own artifacts under [`reports/`](reports/README.md),
not asserted.

**Partial credit.** `accuracy` is `mean(score)` over a 1.0 / 0.5 / 0.0 scale, so
a figure carrying partials is not the binary `correct / graded` rate a published
number usually is. The heuristic-judge run of LoCoMo `conv-26` scored **0.4925**
from 35 correct, 126 partial and 38 incorrect over 199 questions — 98 scored
points, **63 of them half credits**, so about 64% of the figure came from
answers nobody called right, printed beside baselines that were scored binary.

**That regime is gone, and with it any figure like 0.4925.** The heuristic
judge's half-credit bucket was measured and removed, so **both judges are binary
now** — the `v3` verdict prompt returns correct or incorrect, and
`judge_answer_heuristic` has no `Partial` path at all. Re-scored binary, with a
partial counting wrong, that run's same verdicts give **0.1759** (35/0/164); the
LLM judge over the same corpus returned 125/0/74, 129/0/70 and 134/0/65, which
were binary already. What separates the two judges is no longer the scoring
regime but **quality**: the heuristic accepts only a verbatim, case-insensitive
containment of the reference (plus a "don't know" on an abstention item), so its
number is a floor, not a publishable result — use the LLM judge for anything
quoted. The 1.0 / 0.5 / 0.0 scale and the report's regime machinery stay in
place for a `Verdict::Partial` arriving from anywhere else (gold labels, the
staged probe) — see [What the numbers mean](#what-the-numbers-mean) and
[`reports/README.md`](reports/README.md), which carries the re-score beside the
two published heuristic rows.

**Read nondeterminism.** A read against an unchanged corpus is not repeatable,
so a small delta between two runs is not a result. Three read-only runs over one
persisted LoCoMo `conv-26` corpus — the same 199 questions, the same judge, the
same pinned prompt (`v3`) at temperature 0, no ingest between them — scored
**0.6281, 0.6482 and 0.6734**. Diffing the per-question records of the last two:
23 of 199 questions retrieved an identical sequence and 35 an identical set,
mean Jaccard overlap of the retrieved sets 0.914 — yet 88 of 199 produced a
different synthesized answer, 17 verdicts flipped, and only 1 of those 17 had
identical retrieval. So roughly four of every fifty retrieved memories churn
between runs, and that is enough to move the headline by points: **a 1–2 point
difference between two runs is inside the noise** and cannot be attributed to a
code change without repetitions (`BRAIN_EVAL_REPETITIONS` /
`BRAIN_EVAL_REPEAT_SCOPE`, and `BRAIN_EVAL_STABILITY_TOLERANCE` to fail the run
rather than publish a figure that moved). The variance is in retrieval, not in
the judge. [`reports/README.md`](reports/README.md) carries the full diff.

**And the judge itself is unvalidated.** Every accuracy figure in this repo is
one judge's opinion; its agreement with labels a human wrote has never been
measured. `brain-eval diag judge` is that measurement, and no gold set exists in
this repo to run it against — read
[Judge meta-evaluation](#judge-meta-evaluation) before quoting any number here.

## What this crate is

| Layer | Purpose |
|---|---|
| `Benchmark` trait | One impl per dataset: `SmokeBenchmark`, `DmrBenchmark`, `LongMemEvalS`, `LocomoBenchmark`, plus the compiled-in `LexicalStressBenchmark` / `ParaphraseStressBenchmark` / `SupersessionStressBenchmark` / `RuleExecutionBenchmark` (no-download anti-overfit sets). `BeamBenchmark` (BEAM-100K, `beam/beam-100K.jsonl`) loads, and a converted file in the local dataset cache holds 20 conversations and 320 graded questions, 16 each — the release carries 400 at 40 per ability, and `scripts/convert-beam.py` drops the 80 `instruction_following` / `preference_following` questions, which ship a rubric instead of a gold string that this harness has no grader for — but its **category mapping is unverified against the release**: BEAM ships as parquet, `scripts/convert-beam.py` has to be pointed at a source by hand, and the eight loaded ability labels are mapped on the strength of their names rather than against per-category evidence counts, which is the check that caught LoCoMo's reversed multi-hop / single-hop pairing. That check is undone here rather than unavailable: the release ships `source_chat_ids` on 360 of its 400 entries and a reference list on 240 more, and the converter now preserves both. Verify the mapping before publishing a per-dimension BEAM figure. |
| `BrainEvalHarness` | Wraps `brain_db_sdk::BrainClient` with `ingest()` + `recall()` helpers. One harness = one `SpaceId` = full data-level isolation from other questions. The `run` command uses the operator-provisioned service token and delegates to a distinct space per conversation. See [Authentication](#authentication-mandatory). |
| `EvalRunner` | Loops over instances, drives the harness, calls the judge, aggregates metrics, writes reports. |
| Heuristic judge | Substring + token-overlap scoring against ground truth. Honest for fact benchmarks; a directional signal for multi-hop. Always available, feature-independent. |
| `live-llm` feature | A real LLM-as-judge + answer-synthesis path (`src/llm/`, `src/bench/score/llm_judge.rs`, `src/bench/score/judge_prompt.rs`) — not a stub. Off by default (real API calls cost money); uses the heuristic judge when the feature is disabled or no live scoring is configured. See [Judges](#judges). |
| `scale` / `system` / `acceptance` / `soak` (under `blackbox/`) | The black-box suites beyond per-question benchmarking: load/latency probes, behavioural scenarios (isolation, durability, chaos, typed-graph), the v1.0 acceptance gate that composes them, and a sustained-workload soak harness. See [Architecture](#architecture). |

## Repo layout expected

brain-eval is a black-box client: it depends only on `brain-db-sdk` wire APIs,
never the server's internal crates. This checkout requires the matching
`feat/rearchitecture` SDK through the committed `[patch.crates-io]` entry:

```toml
[patch.crates-io]
brain-db-sdk = { path = "../brain-sdk/rust" }
```

```text
arc-labs-ai/
├── brain-db/                      # matching server, for Linux live runs
├── brain-sdk/
│   └── rust/                      # brain-db-sdk 0.4.5
└── brain-eval/                    # brain-eval 0.1.3
```

The SDK package version must satisfy `brain-db-sdk = "0.4"`. Keep the patch
and lockfile: the published SDK does not supply this checkout's complete
namespace-credential contract. CI checks out the SDK’s `feat/rearchitecture` branch. A standalone Eval
clone needs that branch at the sibling SDK path before Cargo can build it.


## Authentication (mandatory)

The Brain operator starts a compatible server independently and supplies its
SDK data endpoint, a dedicated Eval namespace, and a service token bound to
that namespace and a known service principal space UUID. Provision the token
with `ACT_AS` restricted to that **exact namespace**, grant only the data
permissions the benchmark requires (`ENCODE` and `RECALL`), and omit
`ADMIN`. Set `service_space_id` to the service principal's UUID. Each
conversation has its own delegated space. Eval sends native requests through
the SDK envelope and creates each fresh space before subscribing or writing.
Read-only runs reuse the exact namespace and space selectors saved in the
manifest.
[Connection and identity checks](src/client/harness/connect.rs#L63).

Normal startup verifies the authenticated namespace, service space, and
permission flags, then probes delegated capabilities for the requested
namespace before loading the dataset. A refused probe stops the run. The
SDK exposes the accepted delegation and permission flags. The complete
`may_act` allowlist and the absence of wildcard delegation or extra grants
remain the operator's responsibility.
[Delegation preflight](src/client/harness/connect.rs#L76).

The operator owns server lifecycle, embedding and extraction settings, the
namespace LLM credential, and any schema the dataset needs. Set
`require_namespace_schema = true` to check for an operator-provisioned schema
during connectivity preflight. Provider credential presence is a deployment
prerequisite. If Brain refuses ENCODE with its typed missing-credential error,
Eval stops and directs you to the operator. The no-write preflight cannot
establish provider credential presence.
[Schema check](src/client/harness/connect.rs#L89),
[credential refusal](src/bench/runner/provision.rs#L188).

The benchmark uses the SDK data plane for benchmark operations and writes
report artifacts locally. Admin key minting (`BRAIN_EVAL_ADMIN_SECRET`,
`BRAIN_EVAL_ADMIN_PORT`), image tags, model volumes, and container lifecycle
settings belong to the direct-auth diagnostics and live test harnesses.
[Direct connection](src/client/harness/connect.rs#L171).

## Judges

The heuristic judge uses case-insensitive reference containment for a binary
verdict. For live answer judging and synthesis, install with
`--features live-llm` and configure the Eval provider bindings below. The
default model when live scoring is configured is `gpt-6.2-sol`. Set
`--judge` and `--synth` (`[scoring] judge` and `synth`) independently. Eval's model policy accepts
GPT-6 OpenAI model IDs and Claude IDs, and the model determines the protocol.
[Model policy](src/llm/provider.rs#L8),
[scoring bindings](src/domain/scoring.rs),
[runner scoring](src/bench/runner/mod.rs#L211).

| Model | Request relative to a `/v1` base | Authentication |
|---|---|---|
| OpenAI GPT-6 | `POST /v1/chat/completions` | `Authorization: Bearer …` |
| Anthropic Claude | `POST /v1/messages` | `x-api-key` and `anthropic-version` |

Each client sends and parses its protocol's payload.
[Route and credential construction](src/llm/mod.rs#L56),
[OpenAI requests](src/llm/openai.rs#L10),
[Anthropic requests](src/llm/anthropic.rs#L14).

Bind the shared API base with `--provider proxy=https://proxy.example.com/v1,key_env=VAR`
(`[providers.proxy] base_url` and `key_env`), naming the credential's
environment variable. `--provider openai=…` or `--provider anthropic=…`
overrides the shared binding for one protocol. The client uses the provider's
public base when no URL is set. Use an HTTP(S) base URL without an operation
suffix, embedded credentials, query, or fragment.
[URL validation](src/domain/url.rs),
[provider resolution](src/domain/provider.rs).

## Judge meta-evaluation

Every accuracy figure in this repo is a judge's opinion. "The LLM judge
agrees with itself" is not validation — a judge is only trustworthy once it
has been measured against labels a human wrote. Until that has been done,
a historical score like LoCoMo `0.6734` on `conv-26` records what
`llm:openai:gpt-4o-mini@v3` thought, and nothing is known about how far
that tracks a human.

`brain-eval diag judge` is the measurement.
[`bench::score::meta_judge`](src/bench/score/meta_judge/mod.rs) computes the
statistics; this command supplies the labels and the judge run.

**There is no gold label set in this repo.** The machinery, the format and
the procedure are here; the labels are not, because labels have to come
from a person. A gold set whose verdicts came from a model cannot validate
a model judge — it only launders the judge's own opinion into evidence for
itself.

### Running it

```bash
# The judge that produces headline numbers (needs the feature + a key).
cargo run --features live-llm --bin brain-eval -- diag judge gold/locomo-conv26-human.jsonl

# The heuristic judge: offline, free, no key — and worth knowing, because it
# is what every failed LLM judge call silently falls back to.
cargo run --bin brain-eval -- diag judge gold/locomo-conv26-human.jsonl --judge heuristic

# Machine-readable, and gated for CI (all three thresholds or none).
cargo run --features live-llm --bin brain-eval -- diag judge gold/set.jsonl \
  --json --min-agreement 0.80 --min-kappa 0.60 --max-bias 0.05
```

No server, no dataset, no ingest: the command reads a file and calls a
judge. Preconditions are reported, not panicked on — a binary built without
`live-llm` says so and points at `--judge heuristic`; a missing
`BRAIN__LLM__API_KEY` says that instead. Exit codes: `0` success (gate
passed, or no gate asked for), `1` a precondition or a failed gate, `2` bad
arguments. LLM judging runs 4 calls in flight; a 50-item set is one judge
call per item, i.e. the cost of 50 graded questions.

If any LLM judge call fails or returns an unparseable reply, `LlmJudge`
substitutes a heuristic grade for that item. `diag judge` reports the count
and **exits non-zero**: some verdicts then came from a different judge than
the one in the header, so the agreement figure is not that judge's and must
not be quoted as it.

### The gold file format

One JSON object per line (JSONL). Blank lines and `#` comment lines are
ignored. A copy-and-edit template lives at
[`gold/TEMPLATE.placeholder-not-real-labels.jsonl`](gold/TEMPLATE.placeholder-not-real-labels.jsonl)
— it contains **no labels**, and the parser refuses it on purpose (see
below).

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Stable, unique within the file. A disagreement traces back to one line. |
| `question_type` | yes | `single_hop`, `multi_hop`, `temporal`, `knowledge_update`, `abstention`, `preference`, `context_execution`, `adversarial`, `other`. Not defaulted: the judge's rubric is category-aware, so an item that does not name its category is graded under a rubric nobody chose — and the resulting disagreement would be blamed on the judge. |
| `question` | yes | The question as it was asked. |
| `system_answer` | yes (may be `""`) | The answer the system under test produced. An empty answer is a real outcome, and how a judge grades it is worth measuring. |
| `reference_answer` | yes | The dataset's reference answer, the thing `system_answer` is graded against. |
| `gold` | yes | Your verdict: `correct`, `partial` or `incorrect`. `not_judged` is rejected — it records that nobody graded the item. |
| `note` | no | Why you graded it that way. When the judge disagrees, this is the only thing that lets anyone decide who was right. |

```json
{"id":"conv26-q14","question_type":"temporal","question":"How long after the move did Ana start the new job?","system_answer":"About two weeks later, in early March.","reference_answer":"14 days","gold":"correct","note":"\"two weeks\" and \"14 days\" are the same duration"}
```

Parsing is **strict and all-or-nothing**. A malformed line, an unknown field
(a misspelled `refrence_answer` would otherwise leave the real field empty
and blame the judge for grading against nothing), a missing field, an empty
`question` or `reference_answer`, a duplicate `id`, or a `gold` of
`not_judged` fails the whole file with its line number. Nothing is skipped
silently: a dropped item moves the denominator of every rate in the report
without leaving a trace.

The template is refused by that same parser, because the parser rejects any
line carrying the token `PLACEHOLDER` in **any** field — `id` and `note`
included, anywhere in the value, regardless of case. A template that parses
is a template someone eventually runs and quotes a number from.

The check used to cover only `question`, `system_answer` and
`reference_answer` — the three fields the template tells you to replace — so
replacing exactly those and skipping the grading produced a file that parsed,
kept the template's filler verdicts in `gold`, and reported 1.0000 agreement
with κ 1.0000 against labels nobody wrote. The guard is therefore over the
item's whole serialized form rather than a list of field names: a field added
to the format later is covered without anyone remembering to extend the list.
The price is that a genuine gold item whose text must contain the word
"placeholder" has to be reworded. That is the cheap error; the other one
publishes a judge validation that never happened.

### Producing a gold set

1. **Run the benchmark** and keep the per-question record from the final
   report or the `.partial.jsonl` path printed for the desired repetition.
2. **Sample the items**, without looking at the verdicts you are about to
   check:

   ```bash
   partial='path printed by Eval ending in .partial.jsonl'
   jq -c 'select(.verdict != "not_judged")
          | {id: .question_id, question_type, question, system_answer,
             reference_answer: .ground_truth, note: ""}' \
      "$partial" \
   | shuf -n 50 > gold/locomo-conv26-human.jsonl
   ```

   The skeleton has no `gold` field, so the file fails to parse with
   ``missing field `gold` `` until a human has graded every line. That is the
   intended state — it cannot be run half-labeled.
3. **Grade each item yourself.** Read the question, the reference and the
   system answer, and write `correct` / `partial` / `incorrect` in `gold`,
   with your reasoning in `note`. Do not ask a model to fill this in, and do
   not copy the judge's verdict across: either turns the exercise into the
   judge grading itself.
4. **Run `meta-judge`** and read the output below.

Keep the sample **random**. Grading only the items the judge called correct
measures nothing. If you stratify instead (deliberately taking some of each
verdict class, which is the efficient way to get signal on a rare class),
the base rate is no longer the population's — the per-class rates still
mean what they say, but the aggregate agreement and κ do not transfer to
the full run.

### Reading the output

This historical meta-evaluation output retains the judge identity recorded for that run.

```text
=== judge meta-evaluation ===
judge     : llm:openai:gpt-4o-mini@v3
items     : 50 graded gold labels
agreement : 0.7600 exact   0.9400 lenient (adjacent only; correct<->incorrect never counts)
kappa     : 0.6050 (Cohen's, chance-corrected)
bias      : +0.0500 signed (judge - gold; >0 over-credits)   0.1500 mean absolute
confusion : rows = gold, cols = judge
                  correct    partial  incorrect
  correct              20          2          1
  partial               5          3          1
  incorrect             2          1         15
per-class : (gold class, how often the judge matched it)
  correct      n=23    agreed 20    rate 0.8696
  partial      n=9     agreed 3     rate 0.3333
  incorrect    n=18    agreed 15    rate 0.8333
interval  : agreement 0.7600   95% CI [0.6259, 0.8570] (Wilson score interval on a binomial proportion, 38/50 graded items)
ceiling   : 9 of 50 graded gold labels are `partial`, and this judge is binary (correct/incorrect only) — exact agreement cannot exceed 0.8200. Read the lenient rate for these, or label them correct/incorrect.
```

(An illustration, not a result — those counts are made up. No real
meta-evaluation has been run.)

- **agreement** — exact-match rate against your labels, then the lenient
  rate, which forgives one-step confusions (correct↔partial,
  partial↔incorrect) but never a correct↔incorrect flip.
- **kappa** — agreement corrected for chance. The number that catches a
  judge scoring well only because the labels are skewed: if 90% of gold
  items are `correct`, a judge that answers `correct` every time scores
  0.90 agreement and κ ≈ 0. Quote κ beside agreement, never agreement
  alone.
- **bias** — mean signed score error (judge − gold). Positive means the
  judge systematically over-credits, so the benchmark's accuracy is
  inflated by roughly that much; negative means the opposite. This is the
  number that tells you which way a headline figure is wrong.
- **confusion / per-class** — printed in full because the aggregate hides
  the failure that matters most: a minority class the judge never gets
  right. In the sample above the judge is fine on the two decisive classes
  and wrong two times in three on `partial`.
- **interval** — a 95% [Wilson score
  interval](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Wilson_score_interval)
  on the agreement rate, which is the antidote to the main way these numbers
  get misused. Agreement is *k* matches out of *n* graded items — a binomial
  proportion — so the interval is a binomial one. It is **not** a bootstrap:
  a small gold set the judge agrees with throughout gives every resample the
  same mean, and the resulting `±0.0000` claims infinite precision from three
  items. Wilson is used rather than Clopper-Pearson because it is closed-form
  and stays non-degenerate at 0 and *n* successes, which is the case that
  broke the bootstrap; it is also asymmetric about the observed rate, which is
  why the output prints explicit bounds rather than a `±`. It assumes the *n*
  items are independent draws from one population and that the judge's chance
  of matching gold is the same for each — assumptions a stratified gold set,
  or one drawn from a single conversation, breaks. Three agreeing items give
  `[0.4385, 1.0000]`: enough to say nothing is grossly wrong, not enough to
  quote a rate.

**What an agreement figure does and does not license.** 0.76 on 50 items
and 0.76 on 500 items are not the same claim. At n=50 the 95% interval runs
[0.63, 0.86] — consistent with anything from "the judge disagrees with
humans on a third of items" to "it disagrees on one in seven" — so 50 items
supports *"we checked, and there is no evidence of a gross problem"* and no
statement of the form "the judge agrees with humans 76% of the time". At
n=500 it narrows to [0.72, 0.80], which does support a stated rate. A
per-class rate is weaker still: `partial`'s 0.3333 above rests on 9 items
and is a flag to investigate, not a measurement. And none of it transfers —
an agreement figure is for *this* judge, *this* prompt version, *this*
dataset and *this* answer distribution. Change the judge model or bump
`JUDGE_PROMPT_VERSION` and the measurement is stale.

**The binary-judge ceiling.** Both judges are binary — the `v3` verdict
prompt returns correct or incorrect and never partial, and the heuristic
judge's half-credit bucket was removed once it was measured — so a gold
`partial` can never be matched exactly, however good the judge is. The
command reports the resulting upper bound on exact agreement when it sees
gold partials, against either judge; read the lenient rate for those items,
or label them correct/incorrect only.

### On oracle-derived labels

[`meta_judge`](src/bench/score/meta_judge/mod.rs)'s doc allows a gold set
graded by "a human (or a task-grounded oracle)", and LoCoMo's unambiguous
single-hop answers are a plausible oracle seed: where the reference is a
single unambiguous fact, whether the system answer contains it can be
decided by a rule rather than by a judgement. An oracle set like that would
be cheap, large, and auditable.

It is also not neutral. Restricting to items a rule can decide selects away
exactly the hard cases — multi-hop, temporal, abstention, anything where
"correct" is a judgement — which are the cases the judge is most likely to
get wrong. An oracle set would measure judge agreement on the easy tail and
should be reported as that, never as the judge's agreement overall. **No
oracle set is built here**; whether to build one is a deliberate call, not
a default.

## Retrieval-only runs

End-to-end noise can be wider than the thing you are measuring. Three runs over
identically ingested data scored **0.628 / 0.648 / 0.673** — a 4.5-point spread
with the inputs held constant, which is wider than most retrieval changes worth
making. Tuning retrieval against a number that moves that much on its own tells
you very little. Most of that spread comes from retrieval rather than from the
judge — 17 verdicts flipped between the last two of those runs and only 1 of
them on identical retrieval, see [Comparability limit](#comparability-limit) —
so taking the LLM out of the loop removes the synthesis and judging layers
stacked on top of it, not the churn itself.

`--scoring retrieval` (or `BRAIN_EVAL_SCORING_MODE=retrieval`) takes the LLM out of the loop: no answer
synthesis, no answer judge, no support judge. Three LLM calls per question
become zero, so a run is free and fast, and no part of the figure is a model's
opinion. **Retrieval itself is untouched** — same RECALL, same ranking, same
`top_k` — which is also why a retrieval-only run is not repeatable to the last
digit: the churn measured above is in that untouched path, so repetitions still
earn their place here.

```bash
brain-eval run dmr --config eval.toml --scoring retrieval
```

What changes in the report:

- Every verdict is `NotJudged`, and **accuracy is scored over graded questions
  only**. A retrieval-only run therefore reports accuracy over zero questions
  rather than 0.0-out-of-N — counting ungraded questions in the denominator
  would make a flawless retrieval run read as total failure.
- The retrieval metrics carry the signal: **recall@k**, **nDCG@k**, and
  **MRR** (mean reciprocal rank).

MRR earns its place alongside recall@k because it is sensitive to *where* in
the ranking the first relevant memory lands, not merely whether it appeared in
the top k. Two runs with identical recall@5 can differ sharply in MRR — one
putting the right memory first, the other fifth — and that difference is
exactly what reranking and beam-width changes move.

MRR is reported everywhere the other retrieval stats are: the JSON report
(`RetrievalStats.mrr`), the text and HTML reports, and the CLI summary line. A
test reads the fields out of `RetrievalStats` and fails if either file reporter
stops showing one, which is how MRR came to be missing from all three in the
first place.

## Quick start

### Run against an operator-managed Brain server

Make sure your operator has completed the [server and token prerequisites](#authentication-mandatory).
From the `brain-eval` checkout with the matching sibling SDK, install the
binary and see the supported flags.

```bash
cargo install --locked --path .
brain-eval run --help
```

Save this as `eval.toml`. Substitute the endpoint, namespace, and service
principal space UUID supplied by the operator. Supply the token to the Eval
process through `EVAL_DATA_TOKEN` using your secret manager or shell
environment.

```toml
bench = "smoke"

[brain]
endpoint = "127.0.0.1:9090"
namespace = "eval"
service_space = "12345678-1234-4abc-8def-123456789abc"
data_token_env = "EVAL_DATA_TOKEN"
metrics_url = "http://127.0.0.1:9091/metrics"

[select]
limit = "3"

[read]
top_k = 10

[output]
dir = "./eval-reports"
```

```bash
brain-eval plan run --config eval.toml
brain-eval plan run --config eval.toml --limit 1 --json
brain-eval run --config eval.toml
```

Settings resolve once in **CLI > environment > TOML > profile > defaults** order.
Use `--config` or `BRAIN_EVAL_CONFIG` to pick the file; `./brain-eval.toml` is
read when present. For example, `--top-k 5` takes precedence over
`BRAIN_EVAL_READ_TOP_K=8` and `[read] top_k = 10`. Every setting's environment
variable is `BRAIN_EVAL_` followed by its key in upper case with dots as
underscores; `brain-eval run --help` lists each flag with its variable and
default. Unknown TOML keys, unknown options and a setting given twice on the
command line are refused. Ingest uses durable ACK, with background completion
observed separately. Put only environment variable **names** in token and key
bindings. Keep secret values in the process environment and out of TOML,
command arguments, URLs, logs, and reports.
[Settings table](src/config/settings.rs), [resolver](src/config/resolver.rs).

`--target` says where questions are asked: `fresh` (the default) ingests a new
corpus through the delegated service path, `fresh:dashboard` provisions it
through the product gateway, `replay:<manifest>` re-reads the spaces a fresh
run recorded with `--record <manifest>`, and `recorded:<namespace>` reads the
spaces already recorded for the run namespace. `existing:<ns>/<space>`,
`--ingest turns:<N>` and `--answerable` are part of the grammar and are
refused by `run` until the runner supports them.

Dashboard provisioning (`--target fresh:dashboard`) uses the key in the
variable named by `--namespace-key-env`, with `space:create` and
provider-credential permissions. Set `--gateway-url` if the product gateway is
away from loopback port 8080. Eval uses that key to create a dashboard space
per conversation. It registers the namespace provider through the gateway if
the namespace has no credential, using the `proxy` provider
(`--provider proxy=URL,key_env=VAR`). Native ingestion, lifecycle
subscriptions, and reads still require the configured data-plane token.

Configure independent worker limits under `[scheduler]` using
`spaces_writing`, `settle`, `brain_reads`, and `llm`. Brain-facing defaults
use the lower of the available machine and advertised Brain bounds. The
per-space write window uses `[ingest].window`. Supply `provider_rpm` and
`provider_tpm` under `[scheduler]` when your account has explicit rate
limits. Synthesis and both judges share these limits. Token admission reserves
the prompt byte count plus the requested output token limit for each attempt.

Accuracy work overlaps across settled spaces. A separate serial recall
sample runs after the accuracy pass and records its concurrency and raw
samples in the report. Set `--latency-samples 0` to omit that pass.

Use `brain-eval status RUN-ID` or `brain-eval watch RUN-ID` to inspect work
in progress. `brain-eval cancel RUN-ID` requests a stop and terminal
checkpoint. `brain-eval resume RUN-ID` verifies the saved config and dataset
digests and reuses durable write and question evidence. Supply the original
credential environment variables and retain the run directory and spaces.

`brain-eval plan run …` validates the endpoint, model selections, URLs,
active credential bindings, run bounds, and dataset selection syntax, then
prints the redacted plan: every setting with its source, and the profile hash
(`--json` for machine-readable output). Invalid config exits 2 naming the
setting. It needs the referenced token and any active provider keys in the
environment, and returns before network access and dataset loading. A normal
run connects and checks delegation first, then loads the dataset and checks
question membership before any benchmark writes or report publication.
[Plan](src/app/plan.rs), [run ordering](src/app/run/mod.rs).

To use a shared proxy for live scoring, install with
`cargo install --locked --path . --features live-llm`, supply the key in
`EVAL_PROXY_KEY`, and add these fields to `eval.toml`. Choose model IDs
served by your proxy.

```toml
[scoring]
judge = "gpt-6.2-sol"
synth = "claude-sonnet-4-6"

[providers.proxy]
base_url = "https://proxy.example.com/v1"
key_env = "EVAL_PROXY_KEY"
```

The command-line form is `--provider proxy=https://proxy.example.com/v1,key_env=EVAL_PROXY_KEY`,
repeatable for `proxy`, `openai` and `anthropic`. Run the same plan and run commands. See [Judges](#judges) for
per-provider overrides. These settings configure Eval's calls only.

Before issuing the first question for a conversation, Eval waits for Brain's
`SPACE_STATUS` settlement frontier in that conversation's exact namespace and
space. For a fresh ingest, the target is the greatest successful write LSN.
For read-only replay, Eval captures the accepted watermark from the first
status response. A refusal, terminal write failure through the target, or
deadline ends the run before questions for that conversation.
[Runner](src/bench/runner/mod.rs). [SDK wait](../brain-sdk/rust/src/client.rs#L2371).

Set `metrics_url` to Brain's read-only metrics URL to include write-path and
extraction diagnostics in the report. The standalone drain observes shared
worker activity and recorded stage completions. Its gauges can include
unrelated traffic and omit work still in the durable statement-vector queue.
[Drain](src/client/drain/mod.rs).
[Durable queue](../brain-db/crates/brain-server/src/shard/space_operations/derivation.rs#L977).

### Run LoCoMo or LongMemEval-S

Fetch the datasets from the Eval checkout, then run either benchmark with the
operator-provisioned identity and metrics URL from `eval.toml`.

```bash
export BRAIN_EVAL_DATASETS_DIR="$HOME/brain-eval-datasets"
./scripts/fetch-datasets.sh
brain-eval run locomo --config eval.toml --datasets-dir "$BRAIN_EVAL_DATASETS_DIR" \
  --limit 10 --output-dir ./eval-reports/locomo
brain-eval run longmemeval-s --config eval.toml --datasets-dir "$BRAIN_EVAL_DATASETS_DIR" \
  --limit 10 --output-dir ./eval-reports/longmemeval
```

[`scripts/README.md`](scripts/README.md) covers what the fetch script does and
does not download, and the BEAM conversion.

For a full pass, replace `--limit 10` with `--limit all`.
Add `full` to the trace (`--trace write,stages,full`) to save the measured RECALL’s structured trace in the
`*.run.json` sidecar. It includes retriever lanes and statement-sourced
promotions. Returned memories carry matched statement text, subject, and event
time when Brain supplies them.
[Read report](src/bench/report/run_report/read.rs).

### Follow a run and inspect a question

Use the `events_path` ending in `.progress.jsonl` printed at the start of the
repetition.

```sh
events='path printed by Eval ending in .progress.jsonl'
tail -n +1 -f "$events" | jq --unbuffered -c '{seq, event, progress_arm, index, state, arm, counts}'
```

The `selected` event at `seq: 0` lists the inventory in `question_ids`. An
event's `index` is its zero-based position in that list. `seq` gives the order
in which Eval accepted updates. Questions can finish out of selected order.
Each repetition has its own `run_id`, inventory, and files. The selected
header's `progress_arm` follows the report headline rule and identifies
the measured arm when configured or the first configured arm otherwise. Each
arm-backed terminal row labels its evidence with `arm`. Measured evidence
appears when the measured arm finishes. For control-only runs the tracked
arm's record appears once the question finishes all configured arms. Failures
before an arm produces evidence have no `arm` field.
[Event schema](src/bench/runner/progress.rs#L28),
[path announcement](src/bench/runner/progress.rs#L262),
[headline rule](src/bench/report/shape/arms.rs#L24).

```sh
while IFS= read -r line; do printf '%s\n' "$line"; done < "$events" |
  jq -c 'select(.event == "terminal" and .index == 4) | .record'
```

This filter shows the full terminal record for index 4, including the answer,
verdict, retrieved memories and their scores, and any per-read trace captured
by the run.
[Question record](src/bench/report/run_report/read.rs#L24).

`counts.selected` is the size of the inventory. `pending` includes questions
waiting to start or awaiting a read after preparation. `active` covers access
checks, ingestion, and reads in progress. `done` is `completed + failed`.
The `ingest_failed` and `retrieval_failed` counters count their respective
flags, so a question with both flags appears in both counters and contributes
once to `done`. Running accuracy averages the scores of graded verdicts,
including any graded failures, and is `null` when no graded result exists.
[Progress counts](src/bench/runner/progress/model.rs#L19),
[terminal accounting](src/bench/runner/progress/model.rs#L135).

Retrieval-only results use `not_judged` when retrieval produces a result
without grading. List-only runs skip per-question retrieval and grading for
conversations that pass preparation, so those questions can remain pending.
[Retrieval-only verdict](src/bench/runner/read.rs#L123),
[list-only mode](src/bench/runner/mod.rs#L1163).

After an interruption, read the newline-terminated prefix of the event file
starting at sequence zero. Stop at the first invalid row or sequence gap.
A question whose last state was active has an unknown outcome.
[Event publication](src/bench/runner/progress.rs#L96).

To recompute metrics from the available summary rows, use the `partial_path`
ending in `.partial.jsonl` printed for that repetition.
[Report reader](src/bin/brain-eval/commands.rs).

```sh
partial='path printed by Eval ending in .partial.jsonl'
brain-eval report "$partial"
```

The event and partial-summary files describe progress within one repetition.
Control-arm records are available in the progress event file. The partial
summary and final per-question ledgers contain measured rows and arm-free
failure rows. A control-only run without pre-arm failures leaves those
ledgers empty. The final report still includes metrics for each configured
arm.
For completed runs, share the self-contained HTML. Use the compact `.json`
for benchmark metrics and `.run.json` for exhaustive machine-readable report
evidence. Eval writes those final artifacts to the configured output directory.
[Report writer](src/bench/runner/assemble.rs#L29).

### Select a dataset section

```bash
brain-eval run locomo --config eval.toml \
  --datasets-dir "$HOME/brain-eval-datasets" --conversation conv-30 \
  --offset 5 --limit 3
```

The conversation, exact question IDs, and normalized question types are
intersected. Pass comma-separated IDs to `--ids` and types to `--types`.
Each requested ID must match within those filters. Matching questions retain
dataset order. `--offset` skips matches, and `--limit` keeps at most that many
of the remainder (`all` keeps every match). `--concurrency` limits active
conversations.
[Selection](src/bench/runner/selection.rs#L1),
[CLI options](src/cli/run_args.rs).

### Offline dataset matrix

Use the dataset matrix as a cheap health check before any evaluation. It loads
each benchmark without contacting a server or ingesting data, reports available
instance counts and question types, marks missing optional datasets as
`UNAVAILABLE` with their expected path, and shows which capability axes are
reachable:

```bash
cargo run --bin brain-eval -- datasets --datasets-dir "$HOME/brain-eval-datasets"
```

The command covers smoke, lexical-stress, paraphrase-stress,
supersession-stress, rule-execution, DMR, LongMemEval-S, LoCoMo and BEAM-100K.
A malformed dataset still fails the check so corrupt input is not mistaken for
an unavailable dataset. The command prints the datasets directory it resolved
above the table, so an `UNAVAILABLE` row can be read against the directory it
was looked up in.

### Build

```bash
cd brain-eval
cargo build --locked -p brain-eval
cargo test --locked -p brain-eval --lib -- bench::datasets::locomo::
cargo clippy --locked -p brain-eval --all-targets -- -D warnings
```

### Direct-auth live integration test against an external server

`brain-server` is Linux-only (Glommio + `io_uring`); run it on a Linux host
or inside the sibling `brain-db` repo's dev container (`just docker-up`).

```bash
# 1. Start a brain-server. The admin token is mandatory — brain-server
#    refuses to start without one (see "Authentication" above).
BRAIN__ADMIN__TOKEN=eval-admin-secret \
  cargo run --bin brain-server --manifest-path ../brain-db/Cargo.toml

# 2. Point the eval at your datasets directory and the matching admin secret:
export BRAIN_EVAL_DATASETS_DIR=/path/to/your/datasets
export BRAIN_EVAL_ADMIN_SECRET=eval-admin-secret   # must match BRAIN__ADMIN__TOKEN

# 3. Drive the integration test (one ingest + recall round-trip):
BRAIN_EVAL_ENDPOINT=127.0.0.1:9090 \
  cargo test --test all suites::basic_e2e -- --ignored --nocapture
```

---

### What the numbers mean

- `metrics.accuracy` is `mean(score)` over the **graded** questions, where a `Verdict::Correct` scores 1.0, a `Verdict::Partial` 0.5 and a `Verdict::Incorrect` 0.0. It is therefore not the `correct / graded` fraction unless no answer took half credit, and the same value means two different things depending on which case produced it. The text report says which: a `scoring regime` line sits directly under the accuracy figure and reads either `binary — no partial credits …` or `PARTIAL CREDIT — …`, and in the partial case it names how many points the partials carry, their share of the figure, and the binary re-score (`a partial counts wrong`) that a binary-scored leaderboard would read. When partials contributed and the benchmark has published baselines, a `WARNING: not apples-to-apples` line is printed above the **Competitor comparison** rows, pointing at the binary re-score instead of the headline. See [Comparability limit](#comparability-limit).
- `meta.judge_type` records which judge actually scored the run (see [Judges](#judges)). On the default heuristic judge, numbers are cross-comparable for `single-session-user` and `single-session-preference` questions but **directional only** for `multi-session`, `temporal-reasoning`, `knowledge-update`, `abstention`. Use the LLM judge before quoting numbers against [Wu et al.'s published Table 4](https://arxiv.org/abs/2410.10813) or the competitor baselines.
- Review the report’s `drain` and `extraction` evidence before interpreting the figures. `Unobserved` means drain diagnostics were unavailable. [Report caveats](src/bench/report/format/honesty.rs#L701).
- `metrics.tokens.*` render as `unavailable` in text and serialize as `null`. Brain's wire protocol carries no token counts on `EncodeResponse`, `EncodeTrace`, `RecallResponseFrame`, or `RecallTrace`, so this is a protocol limitation, not a measurement of zero. Do not report `0 tokens` as a finding.
- The reader receives each recalled exchange in session order with the matched turn marked. The `*.run.json` sidecar reports `reader_context_tokens` per question and the sum and mean under `read`. The counts use the fixed `o200k_base` tokenizer on the memory block. Questions that skip the reader contribute zero to the mean.
- Reports for benchmarks with dataset-native category tags include a **Per-category accuracy** section. LoCoMo uses categories `1`–`5`: multi-hop, temporal, open-domain, single-hop, and adversarial / unanswerable — the 1/4 pairing reads backwards and is settled against the released file's evidence counts, not against the numbering, in [Dataset layout](#dataset-layout). The table reports each category's question count, graded count, and accuracy; untagged benchmarks do not get this section. Its figures are descriptive slices, not permission to quote a category-subset score: the published LoCoMo protocol uses a five-category denominator including adversarial category 5, and a well-known published figure inflated its score by roughly 25 points by dropping category 5 while still counting correct abstentions.
- `metrics.write_quality.*` reflects the substrate's fingerprint dedupe behaviour (driven by `EncodeBuilder::deduplicate(true)` in the harness).

### Sanity-check without a live server

The standard suite covers dataset loading, scoring, reporting, and native
request sequencing against a local recording peer.

```bash
cargo test --locked -p brain-eval
```

The live suites use real Brain and are ignored by default.

`tests/` compiles to **one** binary, `all` (see [Architecture](#architecture)), so a suite can no longer be selected by binary name: `--test basic_e2e` has nothing to match. Narrow to one suite by module path instead — `cargo nextest run --profile live --run-ignored ignored-only -E 'test(suites::basic_e2e::)'`, or `BRAIN_EVAL_ENDPOINT=… cargo test --test all suites::basic_e2e -- --ignored --nocapture`.

---

A full DMR / LoCoMo run follows the dataset selection example in [Quick start](#quick-start); the dataset-specific `_competitor_baselines()` functions in `src/bench/report/baselines.rs` are the substitution point for those benchmarks.

## Reclaim latency

Use the external server authentication settings above. Prepare a corpus across
eight spaces, with every second memory in each space hard-forgotten.

```sh
brain-eval system reclaim-latency --prepare --memories 4000 --spaces 8
```

Prepare prints the recall space before loading begins and again on success.
Pass that UUID to the measurement command.

```sh
brain-eval system reclaim-latency --recall-space UUID --recall-rate 100 --json
```

The report measures latency from the scheduled send time and includes late
issues, errors, RSS, and reclaim work by phase. It uses HDR histograms with
three significant digits.
The verdict requires `--encode-rate 0`. A positive encode rate adds write
latency measurements in a separate space and produces a failing verdict.
The run header reports the advertised stream limits and connection count.
Each enabled stream uses one connection up to its advertised limit, and
`--max-in-flight` caps total outstanding requests. Requests delayed by
either limit count as late. A server admission rejection is retried with the
original request and due time.
Each phase's counter window starts when its opening metrics snapshot returns.
Reclaim triggers begin when the reclaim phase's opening snapshot returns.
The latency schedule stays fixed. The run reports a failing verdict of
`reclaim_started_late` if the reclaim opening snapshot takes longer than
`--reclaim-every-secs`, which must be shorter than `--reclaim-secs`.
A failed boundary scrape aborts the run.
`--metrics-timeout-secs` sets the scrape timeout, which defaults to 30 seconds.

## Architecture

One shared adapter layer (`client/`), and two independent surfaces built on
top of it (`bench/`, `blackbox/`):

```
brain-eval/
├── src/
│   ├── lib.rs                     — module declarations + crate-level docs
│   ├── bin/brain-eval/            — CLI entrypoint: parses the verb, dispatches
│   │   ├── main.rs                — verb dispatch, exit codes, runtime
│   │   ├── commands.rs            — datasets / report / diag probe / system verbs
│   │   ├── lanes.rs               — diag lanes
│   │   └── meta_judge.rs          — diag judge
│   ├── cli/                       — the clap command tree; run flags come from
│   │                                 the settings table
│   ├── app/                       — one use case per verb: plan, run, resume,
│   │                                 and the run inspections
│   ├── config/                    — settings table, layers, resolver, RunConfig,
│   │                                 redacted plan view
│   ├── domain/                    — run target, selection, scoring, repetition,
│   │                                 trace and methodology values
│   ├── engine/                    — run-time sizing from Brain's bounds
│   │
│   ├── client/                    — shared adapter layer: connects to and
│   │   │                             drives a brain-server. Used by both
│   │   │                             surfaces below.
│   │   ├── harness/               — BrainEvalHarness (wraps brain-db-sdk):
│   │   │                            connect, ingest, recall, stage observation
│   │   ├── auth/                  — KeyMinter: mints data-plane keys via the admin plane (auth is mandatory)
│   │   ├── admin/                 — AdminClient: the operator admin routes the SDK does not surface
│   │   ├── metrics/               — Prometheus /metrics scraper (write-path diagnostics)
│   │   ├── drain/                 — DrainBarrierStats: shared write-path
│   │   │                            and stage-completion diagnostics
│   │   └── server/                — ServerHandle: docker-boot or attach-to-external brain-server
│   │
│   ├── bench/                     — surface (A): per-question dataset benchmarking
│   │   ├── config/                — RunConfig + env vars + ReporterKind, the
│   │   │                            top-k / concurrency limits, and the
│   │   │                            ingest-cost estimate the CLI prints
│   │   ├── space_manifest/        — persist/reload the per-conversation SpaceId
│   │   │                            manifest, with the corpus fingerprint that
│   │   │                            gates its reuse
│   │   ├── synthesize/            — top-K → candidate answer
│   │   ├── capability/            — the capability axes a benchmark reaches
│   │   ├── probe/                 — brain-eval diag probe: one write, one read,
│   │   │                            every stage want-vs-got
│   │   ├── runner/                — EvalRunner orchestration: provision,
│   │   │                            ingest, read, capture, guards, progress
│   │   │
│   │   ├── core/                  — what types does eval revolve around?
│   │   │   ├── benchmark.rs       — Benchmark trait + EvalError
│   │   │   ├── instance.rs        — EvalInstance, Session, TurnRecord, QuestionType
│   │   │   └── outcome.rs         — QuestionResult, JudgeResult, Verdict
│   │   │
│   │   ├── score/                 — how do we score answers?
│   │   │   ├── judge.rs           — heuristic judge (always available)
│   │   │   ├── llm_judge.rs       — LLM-as-judge (feature `live-llm`)
│   │   │   ├── judge_prompt.rs    — the judge prompt template + its pinned sha256
│   │   │   ├── meta_judge/        — judge-vs-gold agreement / κ / bias
│   │   │   │                        (see Judge meta-evaluation)
│   │   │   ├── context_recall.rs  — LLM-judged "did retrieval surface the supporting context" metric
│   │   │   ├── metrics/           — EvalMetrics, compute_full_metrics
│   │   │   ├── retrieval.rs       — RetrievalStats, Recall@1/5/10 (deprecated substring diagnostic)
│   │   │   ├── stats/             — bootstrap CIs, StabilityReport, StageLatencyStats
│   │   │   └── latency.rs         — LatencyStats, percentile helpers
│   │   │
│   │   ├── report/                — what does the output look like?
│   │   │   ├── shape/             — BenchmarkReport (incl. the promoted
│   │   │   │                        drain / extraction caveats), BenchmarkMeta,
│   │   │   │                        Comparability, CompetitorRow
│   │   │   ├── run_report/        — RunReport, the lossless *.run.json sibling:
│   │   │   │                        full retrieved memories, write ledger,
│   │   │   │                        DrainBarrierStats + ExtractionHealth
│   │   │   ├── category.rs        — per-category aggregation for datasets with
│   │   │   │                        native category tags
│   │   │   ├── stability.rs       — repeat-and-agree across repetitions
│   │   │   ├── baselines.rs       — *_competitor_baselines() per benchmark
│   │   │   └── format/            — output writers
│   │   │       ├── json.rs        — the stable BenchmarkReport summary
│   │   │       ├── run_json.rs    — the *.run.json writer
│   │   │       ├── text/          — plain-text summary; also the scoring-regime
│   │   │       │                    line and the DRAIN / EXTRACTION caveats
│   │   │       └── html.rs        — standalone HTML report
│   │   │
│   │   └── datasets/              — which benchmarks can we load?
│   │       ├── smoke.rs           — compiled-in Aurora corpus (zero download)
│   │       ├── dmr.rs             — DMR (MemGPT 2023)
│   │       ├── longmemeval/       — LongMemEval-S (ICLR 2025)
│   │       ├── locomo/            — LoCoMo (ACL 2024)
│   │       ├── beam.rs            — BEAM-100K (2025; manual conversion required)
│   │       ├── lexical_stress.rs  — compiled-in no-overlap set (proves semantic, not substring, retrieval)
│   │       ├── paraphrase_stress.rs — compiled-in generated no-overlap triples + distractors
│   │       ├── supersession_stress.rs — compiled-in generated OLD→NEW updates
│   │       ├── rule_execution.rs  — compiled-in seeded rules + same-topic distractors
│   │       ├── matrix.rs          — the offline inventory behind brain-eval datasets
│   │       └── pin.rs             — dataset version pinning + contamination guards
│   │
│   ├── blackbox/                  — surface (B): whole-server black-box suites
│   │   ├── acceptance/            — composes scale + system + client into the v1.0 gate
│   │   ├── soak/                  — sustained mixed workload + drift sampling
│   │   ├── namespace_wide/        — cross-space RECALL scope check
│   │   │
│   │   ├── scale/                 — latency + sustained-throughput load generation
│   │   │   ├── open_loop.rs       — `reclaim-latency`: open-loop RECALL/ENCODE latency while frame reclaim runs
│   │   │   ├── recall.rs
│   │   │   ├── throughput/        — N concurrent connections over a fixed window
│   │   │   └── targets.rs         — the warm-shard p50/p99 targets each run is checked against
│   │   │
│   │   └── system/                — black-box behavioural + durability scenarios
│   │       ├── invariants.rs      — idempotency / tombstone-grace / slot-version gates
│   │       ├── isolation.rs       — one space's memories are invisible to another
│   │       ├── lifecycle.rs       — encode → recall → forget
│   │       ├── txn.rs             — read-your-writes, and a delegated txn's commit
│   │       ├── durability.rs
│   │       ├── chaos.rs
│   │       ├── storage.rs
│   │       ├── audit.rs
│   │       ├── backfill.rs
│   │       ├── rebuild.rs
│   │       ├── metrics_families.rs
│   │       └── typed_graph/       — entity / statement / relation / query / schema / extraction scenarios
│   │
│   └── llm/                       — shared LLM HTTP client for judge + synthesis.
│                                    Compiled unconditionally: model and
│                                    provider resolution is needed with or
│                                    without `live-llm`.
│
└── tests/
    ├── all.rs                — the crate's single integration-test binary.
    │                           Cargo compiles every .rs directly under tests/
    │                           as its own binary, each linking the whole
    │                           crate, so this file's whole body is `mod suites;`
    └── suites/               — one module per suite. `longmemeval_loader` is
                                the only one with no #[ignore]d tests — pure
                                parser/golden coverage, runs on a plain
                                `cargo test`. The other eighteen (basic_e2e,
                                runner_e2e, scale_smoke, server_boot,
                                durability, membership_invariants,
                                system_scenarios, typed_graph_external,
                                typed_graph_scaffolds, and the nine `*_live`
                                suites) are `#[ignore]`d — each boots or
                                attaches to a real server. Selected via the
                                `live` nextest profile
                                (`--run-ignored ignored-only`), never a plain
                                `cargo test`.
```

`client/` is the shared adapter layer both surfaces sit on: connect, authenticate, scrape metrics, manage the server process. `bench/` drives one dataset through the cognitive ops loop per question — types in `bench/core/`, orchestration in `bench/runner/`, scoring in `bench/score/`, presentation in `bench/report/`, dataset loaders in `bench/datasets/`. `blackbox/` is the parallel track — whole-server suites (`scale/`, `system/`, `soak/`) rather than per-question scoring — composed together by `blackbox/acceptance/` into the v1.0 gate. The library surface is production code only — test fixtures live in the tests that use them.

A directory above that carries no file name is a module whose root is its
`mod.rs`: an oversized `X.rs` became `X/mod.rs` plus submodules, which leaves
every `mod X;` declaration and every `crate::`-rooted path resolving exactly as
before. So a module path quoted anywhere in this file — `bench::synthesize`,
`bench::score::meta_judge`, `crate::bench::score::metrics::SignalMetric` — is
still correct even where it no longer names a file.

## Environment variables for direct-auth commands and tests

For the `run` resolver and its defaults, see [Quick start](#quick-start) and
`brain-eval run --help`. The table below describes the library entry points
the live test suites drive; the diagnostic and qualification verbs take flags
(`brain-eval diag probe --help`, `brain-eval system --help`).

| Variable | Default | Purpose |
|---|---|---|
| `BRAIN_EVAL_ENDPOINT` | `127.0.0.1:9090` | Brain-server endpoint. |
| `BRAIN_EVAL_DATASETS_DIR` | `$HOME/brain-eval-datasets` | Root containing `dmr/dmr.jsonl`, etc. One resolution for every entry point, each of which prints the directory it used — see [Dataset layout](#dataset-layout). An empty value reads as unset. |
| `BRAIN_EVAL_MAX_QUESTIONS` | _(unset = all)_ | Smoke-mode cap. |
| `BRAIN_EVAL_TOP_K` | `100` | `top_k` (max_results) passed to RECALL. Formal leaderboard runs use `100`. Clamped to the server's ceiling of `1000`; a larger value logs a warning and runs at `1000`. The server clamps an over-cap value silently rather than refusing it, so an unclamped request would label `recall@k` / `nDCG@k` with a cut-off that was never applied. `0` means "use the server default". |
| `BRAIN_EVAL_RETRIEVAL_ONLY` | _(unset = off)_ | Truthy (`1`/`true`) skips answer synthesis and both judges — zero LLM calls per question. Verdicts come back `NotJudged`, accuracy is scored over graded questions only, and the retrieval metrics (recall@k, nDCG@k, MRR) carry the signal. See [Retrieval-only runs](#retrieval-only-runs). |
| `BRAIN_EVAL_ARMS` | `measured` | Comma-separated retrieval arms: `none` (floor), `oracle` (ceiling), and `shuffled` (wrong-memory mutation), alongside the always-present measured arm. |
| `BRAIN_EVAL_OUTPUT_DIR` | `target/eval-reports` | Where reports land. |
| `BRAIN_EVAL_FORMATS` | `json,text,html` | Comma list of `json` / `text` (or `txt`) / `html`. Unrecognised names are dropped, and a list that names nothing recognised falls back to all three rather than writing no report. HTML is the self-contained shareable report with detailed run evidence; `*.run.json` remains the exhaustive machine-readable sidecar and is written regardless of this setting. |
| `BRAIN_EVAL_QUESTION_TYPES` | _(unset = all)_ | Comma list restricting the run to specific question-type tags (e.g. `single_hop`). |
| `BRAIN_EVAL_PERSIST_SPACES` | _(unset)_ | Write the per-conversation `space_id` manifest here during an ingesting run. The manifest carries a corpus fingerprint (benchmark, namespace, dataset-file hash, instance selector, instance count, ingest repetitions), and the write is refused without one — as is overwriting a path that already holds a manifest for a different corpus, so give each corpus its own path. Publication runs off the async worker. Success confirms the complete snapshot was synced; an error can occur after rename, so a new snapshot may already be visible without confirmed durability. Reserved `.brn0-pub-` artifact names in the destination directory are not valid manifest destinations. |
| `BRAIN_EVAL_READ_ONLY_SPACES` | _(unset)_ | Skip ingest; reconnect to the spaces in this manifest and only retrieve/judge. **The manifest's corpus fingerprint is checked against this run's inputs first, and the run is refused if it does not match**; missing or null fingerprints are refused while loading the manifest. A *changed* fingerprint is refused outright, with the differing field and both values named; re-ingest the corpus under a new `BRAIN_EVAL_PERSIST_SPACES` path rather than deleting the old manifest, which is the only record of what its spaces hold. |
| `BRAIN_EVAL_REPETITIONS` | `3` | Number of stability repetitions. With `BRAIN_EVAL_REPEAT_SCOPE=read`, ingest runs once and later repetitions reuse the same spaces. Set to `1` for the historical single-run behaviour. |
| `BRAIN_EVAL_REPEAT_SCOPE` | `read` | Stability scope: `read` is the fast inner loop over one ingest and does **not** cover ingest-induced variance; `full` repeats ingest and read, so it includes that variance and is the scope required for a quotable figure. `full` writes a fresh corpus for each repetition. |
| `BRAIN_EVAL_STABILITY_TOLERANCE` | `0` | Maximum allowed spread (max − min) for each headline and per-capability figure. A larger spread labels the figure **UNSTABLE**, refuses to publish it as a result, and exits non-zero. |
| `BRAIN_EVAL_ADMIN_SECRET` | _(unset)_ | Admin bearer secret — **required** to mint data-plane keys against an **external** server; must equal the server's own `BRAIN__ADMIN__TOKEN` (the docker-boot harness sets this itself). See [Authentication](#authentication-mandatory). |
| `BRAIN_EVAL_ADMIN_PORT` | `9092` | Admin listener port on the endpoint host. |
| `BRAIN_EVAL_NAMESPACE` | `eval` | Tenant namespace minted keys bind to. |
| `BRAIN_EVAL_DRAIN_ADMIN_PORT` | `9091` | Brain metrics listener port used by direct-auth drain diagnostics. |
| `BRAIN_EVAL_INGEST_WAIT` | `ack` | Wait setting for direct diagnostic entry points. The delegated `run` command always uses durable ACK. |
| `BRAIN_EVAL_FULL_TRACE` | _(unset = off)_ | A truthy value records the structured measured RECALL trace and a paginated GRAPH_FETCH export for each conversation in `*.run.json`. |
| `BRAIN_EVAL_WRITE_TRACE` | _(unset = on)_ | Default ON. Retains each encode's client issue/return timestamps, text hash, server trace timeline, and total latency in `*.run.json`; stage distributions include median, p95, failures, and timeouts. Set falsey to avoid this trace payload. |
| `BRAIN_EVAL_STAGE_SUBSCRIBE` | _(unset = on)_ | Opens an exact-space SUBSCRIBE stream during ingest. The report records lifecycle transitions by ENCODE LSN and checks terminal outcomes against SPACE_STATUS. Lagged streams resume from the journal cursor. |
| `BRAIN_EVAL_JUDGE_MODEL` | _(unset)_ | Judge model override. Live calls accept GPT-6 IDs for OpenAI and Claude IDs for Anthropic. Falls back to `BRAIN__LLM__MODEL`, then `gpt-6.2-sol`. See [Judges](#judges). |
| `BRAIN_EVAL_SYNTH_MODEL` | _(unset)_ | Answer synthesizer model override. Uses the same GPT-6 and Claude policy and fallback order as the judge. |
| `BRAIN__LLM__API_KEY` | _(unset)_ | Required for Docker namespace credential registration before writes, independently of `live-llm`. The harness registers it through a loopback relay. The optional judge and synthesizer also read it and fall back to heuristics without it. External servers require a registered credential for each namespace. |
| `BRAIN__LLM__MODEL` | `gpt-6.2-sol` (Eval judge and synthesis) | Shared fallback when an Eval model override is unset. Requires a GPT-6 or Claude ID for Eval. Legacy Docker namespace credential registration reads the same variable and independently defaults to `gpt-4o-mini`. See [namespace credential binding](src/client/llm_credential.rs#L151). |
| `BRAIN_EVAL_CONCURRENCY` | `8` | How many conversations the runner drives at once. One cap on connections, in-flight server requests and concurrent judge calls, so it is also the LLM rate-limit control. `1` is strictly sequential; `0` or an unparseable value reads as unset. |
| `BRAIN_EVAL_ONLY_CONVERSATION` | _(unset = all)_ | Restrict the run to one `conversation_id`, applied before grouping so only that conversation's haystack is ingested. |
| `BRAIN_EVAL_VERIFY_MEMORY_LIST` | _(unset = off)_ | Truthy enables a list-only diagnostic. After ingestion, `MEMORY_LIST` enumerates each conversation's stored memories, prints their count, and checks that the count is above zero. This mode skips per-question retrieval and grading. |
| `BRAIN_EVAL_METRICS_PORT` | `9091` | `/metrics` port used when resolving an external server's metrics address (the same listener `BRAIN_EVAL_DRAIN_ADMIN_PORT` names for the drain check). The `system reclaim-latency` flag `--metrics-endpoint` overrides the address. |
| `BRAIN_EVAL_IMAGE_TAG` | `latest` | Which `brain:<tag>` image the container-booting suites under `tests/suites/` start. Read only by those suites, not by a benchmark run. |
| `RUST_LOG` | `info` | Tracing verbosity (installed by the binary at startup). |

## Dataset layout

Every loader expects a file under `$BRAIN_EVAL_DATASETS_DIR/<dataset>/`.

**That root has one resolution, shared by every entry point**:
`BRAIN_EVAL_DATASETS_DIR` when it is set to a non-empty value, else
`$HOME/brain-eval-datasets` (no leading dot). A dataset benchmark,
`brain-eval datasets` and `brain-eval diag probe <benchmark>` all call
`brain_eval::bench::datasets_dir`, and each prints the directory it resolved
and whether the variable or the default chose it, because a number is only
meaningful alongside the corpus it was read from. The only refusal left is an
unset variable with no absolute home directory to default from, which reports
`EvalError::DatasetsDirNotSet`.

An empty `BRAIN_EVAL_DATASETS_DIR` reads as unset. It used to resolve relative
to the working directory, which is how `probe` came to read a different corpus
than a benchmark run against the same files.

There were four resolutions and two of them disagreed on the same machine: with
the variable unset, the dataset matrix found the BEAM dataset while
`brain-eval beam` answered `dataset directory is not configured`. A single
reader of the variable is pinned by a test, so a second resolution cannot be
added without failing the build.

`scripts/fetch-datasets.sh` resolves the same way and prints the same two
forms, so the directory it writes to is the directory a run reads from. It also
prints the byte count and SHA-256 of every file it keeps or fetches, in the
lowercase hex a report publishes as `meta.dataset_bundles[].sha256`: no upstream
publishes a checksum to pin against, and the LoCoMo URL tracks `main`, so the
record of which bytes a number was measured on is the report's own hash.

### DMR — `dmr/dmr.jsonl`

One JSON object per line:

```jsonc
{
  "id": "dmr-001",
  "question": "What is the user's favourite colour?",
  "answer": "blue",
  "conversation_id": "conv-007",
  "sessions": [
    {
      "session_id": "s1",
      "turns": [
        {"role": "user",      "content": "My favourite colour is blue."},
        {"role": "assistant", "content": "Got it."}
      ]
    }
  ]
}
```

### LongMemEval-S — `longmemeval/longmemeval_s.json`

JSON array (or JSONL — loader auto-detects). Each row carries a `question_type`
tag and its own multi-session haystack. **A haystack session is a bare list of
`{role, content}` turns, not a `{session_id, turns}` object** — that is the
release's shape (all 500 rows of `longmemeval_s.json`) and the only one the
loader accepts; a file written with per-session objects fails to deserialize.
Session ids and timestamps live in the parallel
`haystack_session_ids` and `haystack_dates` arrays:

```jsonc
{
  "question_id":          "lme-001",
  "question_type":        "multi-session",
  "question":             "When did the user move to Berlin?",
  "answer":               "March 2024",
  "haystack_session_ids": ["s-1", "s-2"],
  "haystack_dates":       ["2023/05/20 (Sat) 02:21", "2023/05/21 (Sun) 09:04"],
  "haystack_sessions": [
    [{"role": "user", "content": "I'm planning a move."}],
    [{"role": "assistant", "content": "Berlin, in March 2024."}]
  ]
}
```

`haystack_dates` is load-bearing, not decoration. `haystack_dates[i]` timestamps
`haystack_sessions[i]`, and the release does **not** order the sessions array by
it: 211 of the 500 rows are out of date order, 3,167 of the 23,367 adjacent
session pairs inverted (every inversion inside a single day — the day sequence
is sorted in all 500 rows). The loader sorts on these dates before ingest,
because ingest order is the narrative chain the server builds, and then assigns
positional session ids so `session-0` is the earliest. A row whose dates are
missing, short or unparseable is ingested in source order and without per-turn
event times instead;
`haystack_session_ids` is never used as an id, because 13 rows repeat one inside
a single row.

Tag mapping: `single-session-user|single-session-assistant` → `SingleHop`, `single-session-preference` → `Preference`, `multi-session` → `MultiHop`, `temporal-reasoning` → `Temporal`, `knowledge-update` → `KnowledgeUpdate`.

**Abstention is an id suffix, not a `question_type`.** The string `"abstention"`
appears **zero** times as a `question_type` in `longmemeval_s.json`. The release
marks its 30 abstention rows by suffixing `question_id` with `_abs` and leaves
`question_type` set to whichever dimension the question would otherwise have had
(`multi-session` 12, `single-session-user` 6, `temporal-reasoning` 6,
`knowledge-update` 6). The loader reads the suffix and types those rows
`Abstention`; `dataset_category` keeps the file's own label, so the native
breakdown still reproduces the release's counts. Reading `question_type` alone —
which this section described until this round — leaves a report's abstention row
empty while those 30 questions inflate four other rows.

### LoCoMo — `locomo/locomo10.json`

JSON array. Each sample carries one conversation + many QA pairs sharing it. The loader expands each sample into N `EvalInstance`s with a common `conversation_id` so the runner ingests the conversation once.

The released file holds **10 samples and 1,986 questions** — one conversation per
sample (`conv-26`, `conv-30`, `conv-41`–`conv-44`, `conv-47`–`conv-50`), 19–32
sessions each, and 105–260 QA pairs each. 1,986 is the figure to quote: the
commonly-cited ~1,540 is what is left after dropping the 446 category-5
adversarial questions, which this crate deliberately keeps in the denominator.
So a single-conversation run — every artifact under [`reports/`](reports/README.md)
is one — covers at most 260 of the 1,986 and is never a full-dataset result.

```jsonc
[
  {
    "sample_id": "sample-0",
    "conversation": {
      "session_1": [
        {"speaker": "Alice", "text": "Hi Bob.", "date_time": "2024-01-01"},
        {"speaker": "Bob",   "text": "Hey."}
      ]
    },
    "qa": [
      {"question": "Who greeted whom?", "answer": "Alice greeted Bob.", "category": 1}
    ]
  }
]
```

Category mapping, with the released file's split across the 1,986 questions:

| Category | Meaning | Maps to | Questions |
|---|---|---|---|
| `1` | multi-hop | `MultiHop` | 282 |
| `2` | temporal | `Temporal` | 321 |
| `3` | open-domain | `Other` | 96 |
| `4` | single-hop | `SingleHop` | 841 |
| `5` | adversarial / unanswerable | `Adversarial` | 446 |

**The 1/4 pairing reads backwards, and it is the file that settles it, not the
numbering.** Counted off `locomo10.json`'s `evidence` arrays — the per-question
list of conversation turns the answer is grounded in — category 1 cites a mean
of 3.13 turns with 97.9% of its questions citing more than one, while category 4
cites a mean of 1.07 with only 5.5% citing more than one. Category 1 is
therefore the multi-hop set and category 4 the single-hop set. For completeness,
categories 2, 3 and 5 cite 1.17 / 12.5%, 2.08 / 49.0% and 1.03 / 3.1%. This
mapping was inverted here and in `report::category`'s `category_meaning` until
this round; a per-category LoCoMo figure read off an older report has its
`multi_hop` and `single_hop` rows swapped.

**Adversarial (category 5) is included in the denominator** per the standard protocol — see `datasets/locomo/mod.rs` for the methodology footnote.

## Design notes

- **Per-question space isolation.** Each `EvalRunner` group spins up a fresh `BrainEvalHarness` with a fresh `SpaceId`. Brain routes by `BLAKE3(space_uuid) mod shard_count`, so two harnesses with different space ids touch independent slices of substrate state. This is the natural isolation primitive for benchmark questions — no "scope" or "namespace" wrapper needed.
- **Honest numbers.** `BenchmarkMeta.judge_type` records which judge actually scored a run (see [Judges](#judges)), so a run that partially fell back from the LLM judge to the heuristic is never misreported as fully LLM-judged.
- **No invented features.** Brain's wire today doesn't surface per-request token counts to the SDK, so token metrics are unavailable (`unavailable` in text, `null` in JSON) until the wire grows the fields. This is a protocol limitation, not an observed zero.
- **Single-shard scope.** Each connection is pinned to one shard at AUTH (spec §12/02). Multi-shard spaces are v2; this eval crate runs the v1 single-shard contract.

Authoritative source: `spec/19_benchmarks/ (in the brain-db repo)` — read before adding any new benchmark dimension.
