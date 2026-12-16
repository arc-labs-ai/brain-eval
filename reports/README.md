# Report artifacts

Runs are named `<benchmark>-<run_started_unix_nanos>`, so a directory name sorts
by nothing a reader can see and the enclosing folder names were chosen by hand.
This index is the chronology. Read it before quoting a number.
The stats of the December 2026 runs (216, 265 rounds, 316, 317) are kept in [`history.md`](history.md).

Every run below is **one conversation** — LoCoMo `conv-26`, 199 of the
dataset's 1,986 questions. Nothing here is a full-dataset result.

## LoCoMo conv-26, 2026-07-07/08

| Started (UTC) | Directory | Judge | Mode | Accuracy | correct/partial/incorrect |
|---|---|---|---|---|---|
| 07-07 18:53 | `conv26-tk` | heuristic | persist (ingested) | 0.4950 † | 36/125/38 |
| 07-07 21:05 | `conv26-final` | heuristic | persist (ingested) | 0.4925 † | 35/126/38 |
| 07-07 21:47 | `conv26-llmjudge` | `gpt-4o-mini@v3` | read-only | 0.6281 | 125/0/74 |
| 07-07 23:06 | `conv26-llmjudge2` | `gpt-4o-mini@v3` | read-only | 0.6482 | 129/0/70 |
| 07-08 00:18 | `conv26-llmjudge3` | `gpt-4o-mini@v3` | read-only | **0.6734** | 134/0/65 |

**† Neither heuristic figure is reproducible, and neither may be quoted.** Both
were scored under a judge that awarded half credit, which no longer exists:
`judge_answer_heuristic` is binary and has no `Partial` path at all, so no run
of the current code can produce a partial count — or a figure built out of one.
The rows keep the numbers those runs printed, because that is what they
reported. **Re-scored binary, a partial counting wrong, the same verdicts give
`conv26-tk` 0.1809 (36/0/163) and `conv26-final` 0.1759 (35/0/164)** — each
falls by 63–64%, which is exactly the share of the original figure that was half
credits (62.5 of 98.5 points, and 63 of 98). Those two figures are a conversion of the
recorded verdicts and nothing more — no judge runs to produce them.

**Re-grading the stored records with a current build is not a valid operation
either**, which is the trap this paragraph did not previously close. Each run's
`per_question` holds 47 records typed `adversarial` whose gold is LoCoMo's
`adversarial_answer` — the plausible falsehood ("self-care is important",
"researching adoption agencies"). The current loader replaces that gold with a
refusal sentence and the current judge grades the type on whether the system
declined, so feeding the archived records to today's judge scores 47 questions
against a gold the loader would never produce: it returns 0.1307 (26/199) and
0.1256 (25/199), which measure nothing at all. The archived category mapping
differs too — cat 1 filed as single-hop and 4 as other, against today's 1 as
multi-hop and 4 as single-hop. Neither a re-run nor a re-score of this
conversation is comparable to any row here.

**`conv26-final` is not the final run.** It is the second of five, and the last
heuristic one. The latest is `conv26-llmjudge3`.

## What these numbers will and will not support

**The three LLM-judge runs are the same corpus, the same 199 questions, the
same judge model, the same pinned prompt (v3, sha256 `975031cca462`) at
temperature 0 — and they disagree by 4.5 points.** 0.6281 → 0.6482 → 0.6734 is
about nine questions changing verdict between runs that differ in nothing an
operator chose. So 0.6734 is the highest of three draws, not a measurement, and
the gap to the GPT-4 full-context baseline (0.58) is smaller than it looks.

Quoting any single one of them as "our LoCoMo score" overstates what was
measured. The repeated-run machinery that would put an interval on it
(`BRAIN_EVAL_REPETITIONS`, `bench/report/stability.rs`) was not used — each row
above is a separate single-repetition run. There is no `--repetitions` flag;
repetition is environment-only.

**The variance is in retrieval, not in the judge.** Comparing the per-question
records of `conv26-llmjudge2` and `conv26-llmjudge3` — two read-only runs
against the same persisted corpus, same queries:

| | |
|---|---|
| verdicts that flipped | 17 of 199 |
| of those, with identical retrieval | 1 |
| questions with an identical retrieved sequence | 23 of 199 |
| questions with an identical retrieved *set* | 35 of 199 |
| mean / median Jaccard overlap of retrieved sets | 0.914 / 0.923 |
| questions with a different synthesized answer | 88 of 199 |

About four of every fifty memories churn, which is enough to change the
synthesized answer on 44% of questions and the verdict on 9%. Only one of the
seventeen flips is attributable to the judge.

One question shows zero overlap, and it is worth knowing what that is and is
not. `conv-26-0082` ran an identical plan and an identical filter chain in both
runs. What differed is the abstention gate: run 2 returned **no** members and
answered "I don't know.", run 3 returned four and answered "Mental health",
which is correct. So that row is the membership band flipping on drifted
scores, not retrieval scrambling — a zero Jaccard against an empty set.

**The corpus was not actually unchanged, and that is the mechanism.** The 419
memories were fixed; their *derived* indexes were not. Brain regenerates a
memory's HyPE question vectors whenever that memory's typed-graph neighbourhood
changes, on a round-robin sweep that runs every extractor cycle — and both
ingesting runs recorded `drain.flushed: false`, so extraction had not settled.
The semantic lane scores a memory as `max(direct cosine, best HyPE cosine)`, so
a regenerated question changes its score and its lane membership.

The evidence is in these artifacts: 74 cases where the same memory, same
question and same lane set report a *different* cosine — 39 rose and 35 fell.
A direct passage cosine cannot change for a fixed vector and a fixed query, so
only the HyPE term can. The churn is bimodal, 418 slots at ranks 41-50 and 322
at ranks 1-10, which is exactly HyPE's two insertion points. And the four
accuracies are monotone: 0.4925, 0.6281, 0.6482, 0.6734. That is **drift with a
direction, not noise**. (The first of those four is the heuristic row, the only
partial-credit figure among them, so that series crosses judges and scoring
regimes as well as runs; the three LLM-judge figures are monotone on their own,
and the heuristic row re-scored binary is 0.1759, far enough below them that it
carries no part of the trend.)

So the honest statement is narrower than "reads are not exact". These reads ran
over an index that was still being derived. Whether reads over a *settled* index
are exact was not established — the server these ran against no longer exists,
and separating drift from same-instant nondeterminism needs a repeated-read run
on a quiescent corpus (`BRAIN_EVAL_REPETITIONS` with
`BRAIN_EVAL_REPEAT_SCOPE=read`, which `bench/report/stability.rs` exists for
and no run has used).

There is also one genuine determinism bug on the read path, found while
investigating this: `SharedHnsw::merge_dedupe_descending` round-trips through a
`HashMap`, sorts on score with no id tiebreak, then truncates — so a tie group
straddling the cut is resolved arbitrarily per call. It is almost certainly not
what produced these numbers (this corpus has no exact direct-cosine ties), but
it means "reads are exact" could not be asserted even for a settled index.

Either way, the consequence for reading deltas is unchanged: a 1-2 point move
between two runs of this benchmark cannot be attributed to a code change
without repetitions.

**The two heuristic rows are not comparable to the LLM-judge rows, or to the
competitor baselines.** `accuracy` was `mean(score)` with `partial = 0.5` when
these ran, and those runs scored 125-126 questions partial: of 0.4925's 98
points, 63 came from half credits. The LLM-judge runs returned no partials, so
those three were binary and comparable in form. **The half-credit bucket has
since been removed from the heuristic judge** — it is binary now, which is why
the two rows above carry a binary re-score and cannot be reproduced; the
regime difference these two paragraphs describe is history, and what remains
between the judges is a difference in quality, not in scoring.

**The judge itself is unvalidated.** `judge_heuristic_fallbacks: 0` says the LLM
judge answered every item, which is not the same as answering correctly.
Agreement against human labels has never been measured — see the meta-judge
section of the root README.

## Ingest caveats on the two `persist` rows

Both carry `drain.flushed: false` in their `run.json`: the read phase was not
proven to be behind a settled extraction queue, so retrieval had an unknown
amount of the corpus available to it.

They also disagree with each other about extraction. The same corpus ingested
twice dropped 15 items the first time and 65 the second — a 4x difference
between two runs of the same input, which is unexplained and worth resolving
before either row is cited.

`write.summary.total_attempted` reads 83,381 on both, which is 199 x 419: one
conversation's 419 turns multiplied by the 199 questions sharing it.
`write.conversations` holds the correct single entry (`attempted: 419`). The
ratios (`store_rate`, `dedup_rate`) are unaffected; the totals are not.

## Reproducing

These were produced by a build from 2026-07, four months older than the current
tree. Several of the problems above have since been addressed in code, so a
re-run will not reproduce these artifacts line for line — which is the point of
re-running rather than citing them.

**How far behind: 328 commits**, and that is established rather than estimated.
Every trace in these artifacts prints `PRE_FILTERS: Semantic: agent_ids(1
items)`, while the current tree prints `space_ids(...)` — renamed in
`6c8c3158 refactor(tenancy): rename agent → space` on 2026-07-24. So any claim
about *why* these numbers came out as they did has to be checked against
`4cba92f8` (the last commit before the runs), not against today's source. One
thing that changes: the exact-scan brute-force recall lane did not exist then,
so the memory lane here went through approximate HNSW.

The two `persist` rows are also not from the same binary as each other. Run 2
rendered no statement object as `Text("…")` and its longest object is exactly
four tokens, against run 1's ten — which is the `CLAUSE_MAX_WORDS = 4` gate
introduced in `7c4b1e29` executing. Run 2 therefore ran an uncommitted tree of
a commit run 1 predates. Both artifacts report `brain_version: "1.0.0"`, a
placeholder, which is what made them look like the same build.
