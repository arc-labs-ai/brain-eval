# Eval run history

This file keeps the statistics of every eval run whose raw artifacts were kept under `brain-eval/reports/` (the gitignored run directories), so those directories can be deleted without losing the numbers. It was generated on 2026-12-16 by `.work/scratchpad/eval-history/summarise.py` (in the work-tree root, python3 stdlib) from the report JSON, the head of each `*.run.json`, the progress/partial JSONL of runs that never wrote a report, and the harness files of the 316 runs. Values are copied as recorded; percentages are rounded to one decimal; `—` means the run did not record the field.

- Run directories: **32**; run units: **41** (`316-conv-42` holds 10 harness sub-runs, each listed separately).
- Status: **24 complete**, **1 partial**, **16 failed**.
- Disk: 2.4 GiB allocated (2.4 GiB apparent) across the run directories (appendix lists every file).
- Times are UTC. Start is `run_started_unix_nanos` (the timestamp in the artifact names); end is `run_finished_unix_nanos` from `*.run.json` when recorded, otherwise the newest file mtime (marked). 316 sub-runs start at their `input.json` mtime.
- Every run uses the gpt-6.2-sol v3 LLM judge unless stated, a debug build and `ack` ingest; each report's comparability verdict marks them as canaries that must not be quoted against published numbers. Nothing here is a full-dataset result.
- Mode (from `*.run.json`): `ingest` = ingest then read in one run, `persist` = ingest phase only, `read_only` = read over a space ingested earlier (no writes, so write fields are zero).
- `read p99` is not recorded by the reports; the column marked `p99*` is computed here by nearest rank over `per_question[].read_latency_ms` of questions whose retrieval did not fail.

## Overview

| # | Run | Start (UTC) | Bench | Scope | Accuracy | Status |
|---:|---|---|---|---|---|---|
| 1 | [`216-eval-sdk-update`](#216-eval-sdk-update) | 2026-12-11T19:53:47Z | locomo | conv-26 (199 q) | 0.0% (0/5) | failed |
| 2 | [`216-eval-sdk-update-ack-probe`](#216-eval-sdk-update-ack-probe) | 2026-12-11T19:54:33Z | locomo | conv-26 (1 q) | 0.0% (0/1) | failed |
| 3 | [`265-locomo-conv26`](#265-locomo-conv26) | 2026-12-13T03:09:35Z | locomo | conv-26 (199 q) | — | failed |
| 4 | [`265-longmemeval-01493427`](#265-longmemeval-01493427) | 2026-12-13T03:16:23Z | longmemeval-s | 01493427 (1 q) | — | failed |
| 5 | [`265-round4-longmemeval-01493427-smoke`](#265-round4-longmemeval-01493427-smoke) | 2026-12-13T03:32:00Z | longmemeval-s | 01493427 (1 q) | 0.0% (0/1) | failed |
| 6 | [`265-round5-longmemeval-01493427-smoke`](#265-round5-longmemeval-01493427-smoke) | 2026-12-13T03:56:34Z | longmemeval-s | 01493427 (1 q) | 100.0% (1/1) | complete |
| 7 | [`265-round5-locomo-conv26`](#265-round5-locomo-conv26) | 2026-12-13T04:07:28Z | locomo | conv-26 (199 q) | 62.3% (124/199) | complete |
| 8 | [`265-round5-longmemeval-01493427`](#265-round5-longmemeval-01493427) | 2026-12-13T04:34:39Z | longmemeval-s | 01493427 (1 q) | 100.0% (1/1) | complete |
| 9 | [`265-round5-longmemeval-031748ae`](#265-round5-longmemeval-031748ae) | 2026-12-13T04:45:28Z | longmemeval-s | 031748ae (1 q) | 100.0% (1/1) | complete |
| 10 | [`265-round5-longmemeval-031748ae_abs`](#265-round5-longmemeval-031748ae_abs) | 2026-12-13T04:55:58Z | longmemeval-s | 031748ae_abs (1 q) | 0.0% (0/1) | complete |
| 11 | [`265-round5-longmemeval-06db6396`](#265-round5-longmemeval-06db6396) | 2026-12-13T05:06:37Z | longmemeval-s | 06db6396 (1 q) | 100.0% (1/1) | complete |
| 12 | [`265-round5-longmemeval-07741c44`](#265-round5-longmemeval-07741c44) | 2026-12-13T05:18:29Z | longmemeval-s | 07741c44 (1 q) | 100.0% (1/1) | complete |
| 13 | [`265-round5-longmemeval-07741c45`](#265-round5-longmemeval-07741c45) | 2026-12-13T05:31:07Z | longmemeval-s | 07741c45 (1 q) | 0.0% (0/1) | complete |
| 14 | [`265-round5-longmemeval-08e075c7`](#265-round5-longmemeval-08e075c7) | 2026-12-13T05:42:46Z | longmemeval-s | 08e075c7 (1 q) | 100.0% (1/1) | complete |
| 15 | [`265-round6-locomo-conv26`](#265-round6-locomo-conv26) | 2026-12-13T06:07:22Z | locomo | conv-26 (199 q) | 57.8% (115/199) | complete |
| 16 | [`265-round6-longmemeval-01493427`](#265-round6-longmemeval-01493427) | 2026-12-13T06:36:45Z | longmemeval-s | 01493427 (1 q) | 100.0% (1/1) | complete |
| 17 | [`265-round6-longmemeval-031748ae`](#265-round6-longmemeval-031748ae) | 2026-12-13T06:49:05Z | longmemeval-s | 031748ae (1 q) | — | failed |
| 18 | [`265-round7-locomo-conv26`](#265-round7-locomo-conv26) | 2026-12-13T07:47:51Z | locomo | conv-26 (199 q) | 59.8% (119/199) | complete |
| 19 | [`265-round7-longmemeval-01493427`](#265-round7-longmemeval-01493427) | 2026-12-13T08:14:40Z | longmemeval-s | 01493427 (1 q) | 100.0% (1/1) | complete |
| 20 | [`265-round7-longmemeval-031748ae`](#265-round7-longmemeval-031748ae) | 2026-12-13T08:26:21Z | longmemeval-s | 031748ae (1 q) | 100.0% (1/1) | complete |
| 21 | [`265-round7-longmemeval-031748ae_abs`](#265-round7-longmemeval-031748ae_abs) | 2026-12-13T08:37:38Z | longmemeval-s | 031748ae_abs (1 q) | 0.0% (0/1) | failed |
| 22 | [`265-round8-locomo-conv26`](#265-round8-locomo-conv26) | 2026-12-13T12:11:17Z | locomo | conv-26 (199 q) | 67.3% (134/199) | complete |
| 23 | [`265-round8-longmemeval-01493427`](#265-round8-longmemeval-01493427) | 2026-12-13T12:40:12Z | longmemeval-s | 01493427 (1 q) | — | failed |
| 24 | [`265-round9-locomo-conv26`](#265-round9-locomo-conv26) | 2026-12-13T12:54:24Z | locomo | conv-26 (199 q) | 70.4% (140/199) | complete |
| 25 | [`265-round10-locomo-conv26`](#265-round10-locomo-conv26) | 2026-12-13T14:50:00Z | locomo | conv-26 (199 q) | 72.4% (144/199) | complete |
| 26 | [`265-round11-locomo-full`](#265-round11-locomo-full) | 2026-12-13T16:17:55Z | locomo | conv-26, conv-30, conv-41, conv-42, conv-43, conv-44, conv-47, conv-48, conv-49, conv-50 (1986 q) | — | failed |
| 27 | [`317-read-conv-26`](#317-read-conv-26) | 2026-12-13T17:39:33Z | locomo | conv-26 (199 q) | 70.4% (140/199) | complete |
| 28 | [`317-read-conv-30`](#317-read-conv-30) | 2026-12-13T17:41:47Z | locomo | conv-30 (105 q) | 74.3% (78/105) | complete |
| 29 | [`317-read-conv-41`](#317-read-conv-41) | 2026-12-13T17:41:47Z | locomo | conv-41 (193 q) | 74.6% (144/193) | complete |
| 30 | [`317-read-conv-43`](#317-read-conv-43) | 2026-12-13T18:01:28Z | locomo | conv-43 (242 q) | 67.4% (163/242) | complete |
| 31 | [`317-read-conv-42`](#317-read-conv-42) | 2026-12-13T18:01:28Z | locomo | conv-42 (260 q) | 67.3% (175/260) | complete |
| 32 | [`316-conv-42/run.HoT6JVwU`](#316-conv-42runhot6jvwu) | 2026-12-14T03:38:53Z | locomo | conv-42 (260 q) | — | failed |
| 33 | [`316-conv-42/run.hD1iX2w9`](#316-conv-42runhd1ix2w9) | 2026-12-14T03:44:56Z | locomo | conv-42 (260 q selected; ingest only) | ingest only | partial |
| 34 | [`316-conv-42/run.qLlJ2hkM`](#316-conv-42runqllj2hkm) | 2026-12-14T04:16:07Z | locomo | conv-42 (260 q) | 62.3% (162/260) | complete |
| 35 | [`316-conv-42/run.puyTpdZo`](#316-conv-42runpuytpdzo) | 2026-12-14T07:14:23Z | locomo | conv-42 (260 q) | 68.1% (177/260) | complete |
| 36 | [`316-conv-42/run.UAjrgUcN`](#316-conv-42runuajrgucn) | 2026-12-15T21:45:50Z | locomo | — | — | failed |
| 37 | [`316-conv-42/run.Oi1tU0kr`](#316-conv-42runoi1tu0kr) | 2026-12-15T21:51:44Z | locomo | conv-42 (260 q) | — | failed |
| 38 | [`316-conv-42/run.E7lqvP35`](#316-conv-42rune7lqvp35) | 2026-12-15T21:52:25Z | locomo | conv-42 (260 q) | — | failed |
| 39 | [`316-conv-42/run.5pw9LAFz`](#316-conv-42run5pw9lafz) | 2026-12-15T22:06:04Z | locomo | conv-42 (260 q) | — | failed |
| 40 | [`316-conv-42/run.PY15hrKN`](#316-conv-42runpy15hrkn) | 2026-12-15T22:11:44Z | locomo | conv-42 (260 q) | — | failed |
| 41 | [`316-conv-42/run.gdOGbZ9T`](#316-conv-42rungdogbz9t) | 2026-12-15T22:21:15Z | locomo | conv-42 (260 q) | — | failed |

## LoCoMo — category scores

Accuracy per LoCoMo category as `accuracy (correct/graded)`. Context recall is the judged share of questions whose retrieved context supports the gold answer.

### 265 rounds (conv-26, 199 questions) — trend

| Round | Run | Overall | Single-hop | Multi-hop | Temporal | Open-domain | Adversarial | Context recall | Read p50/p95/p99* ms | Status |
|---:|---|---|---|---|---|---|---|---|---|---|
| pre | `265-locomo-conv26` | — | — | — | — | — | — | — | — | failed |
| 5 | `265-round5-locomo-conv26` | 62.3% (124/199) | 62.9% (44/70) | 25.0% (8/32) | 91.9% (34/37) | 61.5% (8/13) | 63.8% (30/47) | 68.3% (136/199) | 415/549/660 | complete |
| 6 | `265-round6-locomo-conv26` | 57.8% (115/199) | 61.4% (43/70) | 21.9% (7/32) | 89.2% (33/37) | 53.8% (7/13) | 53.2% (25/47) | 65.3% (130/199) | 385/556/643 | complete |
| 7 | `265-round7-locomo-conv26` | 59.8% (119/199) | 58.6% (41/70) | 21.9% (7/32) | 91.9% (34/37) | 46.2% (6/13) | 66.0% (31/47) | 66.8% (133/199) | 386/584/652 | complete |
| 8 | `265-round8-locomo-conv26` | 67.3% (134/199) | 82.9% (58/70) | 34.4% (11/32) | 86.5% (32/37) | 53.8% (7/13) | 55.3% (26/47) | 75.4% (150/199) | 424/513/579 | complete |
| 9 | `265-round9-locomo-conv26` | 70.4% (140/199) | 90.0% (63/70) | 46.9% (15/32) | 75.7% (28/37) | 61.5% (8/13) | 55.3% (26/47) | 74.9% (149/199) | 459/796/3312 | complete |
| 10 | `265-round10-locomo-conv26` | 72.4% (144/199) | 87.1% (61/70) | 31.2% (10/32) | 91.9% (34/37) | 61.5% (8/13) | 66.0% (31/47) | 73.4% (146/199) | 387/539/694 | complete |
| 11 | `265-round11-locomo-full` | — | — | — | — | — | — | — | — | failed |

Rounds 1–3 left no artifacts here. `265-locomo-conv26` is the unnumbered first attempt; `265-round11-locomo-full` was the full 10-conversation run and stopped during ingest.

### Other LoCoMo runs

| Run | Scope | Overall | Single-hop | Multi-hop | Temporal | Open-domain | Adversarial | Context recall | Read p50/p95/p99* ms | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `216-eval-sdk-update-ack-probe` | conv-26 (1 q) | 0.0% (0/1) | — | — | 0.0% (0/1) | — | — | — | 0/0/— | failed |
| `317-read-conv-26` | conv-26 (199 q) | 70.4% (140/199) | 90.0% (63/70) | 28.1% (9/32) | 86.5% (32/37) | 61.5% (8/13) | 59.6% (28/47) | 70.4% (140/199) | 412/681/928 | complete |
| `317-read-conv-30` | conv-30 (105 q) | 74.3% (78/105) | 79.5% (35/44) | 27.3% (3/11) | 84.6% (22/26) | — | 75.0% (18/24) | 79.0% (83/105) | 425/794/893 | complete |
| `317-read-conv-41` | conv-41 (193 q) | 74.6% (144/193) | 87.2% (75/86) | 38.7% (12/31) | 96.3% (26/27) | 37.5% (3/8) | 68.3% (28/41) | 75.1% (145/193) | 411/722/1067 | complete |
| `317-read-conv-43` | conv-43 (242 q) | 67.4% (163/242) | 86.0% (92/107) | 38.7% (12/31) | 73.1% (19/26) | 35.7% (5/14) | 54.7% (35/64) | 71.9% (174/242) | 405/584/779 | complete |
| `317-read-conv-42` | conv-42 (260 q) | 67.3% (175/260) | 81.1% (90/111) | 21.6% (8/37) | 80.0% (32/40) | 18.2% (2/11) | 70.5% (43/61) | 72.3% (188/260) | 409/511/662 | complete |
| `316-conv-42/run.hD1iX2w9` | conv-42 (260 q selected; ingest only) | — | — | — | — | — | — | — | —/—/— | partial |
| `316-conv-42/run.qLlJ2hkM` | conv-42 (260 q) | 62.3% (162/260) | 74.8% (83/111) | 24.3% (9/37) | 72.5% (29/40) | 27.3% (3/11) | 62.3% (38/61) | 56.2% (146/260) | 445/604/751 | complete |
| `316-conv-42/run.puyTpdZo` | conv-42 (260 q) | 68.1% (177/260) | 86.5% (96/111) | 24.3% (9/37) | 75.0% (30/40) | 27.3% (3/11) | 63.9% (39/61) | 75.0% (195/260) | 439/581/763 | complete |
| `216-eval-sdk-update` | conv-26 (199 q) | — | — | — | — | — | — | — | — | failed |
| `316-conv-42/run.HoT6JVwU` | conv-42 (260 q) | — | — | — | — | — | — | — | — | failed |
| `316-conv-42/run.UAjrgUcN` | — | — | — | — | — | — | — | — | — | failed |
| `316-conv-42/run.Oi1tU0kr` | conv-42 (260 q) | — | — | — | — | — | — | — | — | failed |
| `316-conv-42/run.E7lqvP35` | conv-42 (260 q) | — | — | — | — | — | — | — | — | failed |
| `316-conv-42/run.5pw9LAFz` | conv-42 (260 q) | — | — | — | — | — | — | — | — | failed |
| `316-conv-42/run.PY15hrKN` | conv-42 (260 q) | — | — | — | — | — | — | — | — | failed |
| `316-conv-42/run.gdOGbZ9T` | conv-42 (260 q) | — | — | — | — | — | — | — | — | failed |

## LongMemEval-S — per-question results

Each LongMemEval run here answers one question (its id is in the directory name). The matrix shows the verdict per round; the table below it the per-run detail.

| Question (type) | R4 | R5 | R6 | R7 | R8 | unnumbered |
|---|---|---|---|---|---|---|
| `01493427` (knowledge_update) | error `-smoke` | correct `-smoke`<br>correct | correct | correct | no result | no result |
| `031748ae` (knowledge_update) | — | correct | no result | correct | — | — |
| `031748ae_abs` (abstention) | — | incorrect | — | error | — | — |
| `06db6396` (knowledge_update) | — | correct | — | — | — | — |
| `07741c44` (knowledge_update) | — | correct | — | — | — | — |
| `07741c45` (knowledge_update) | — | incorrect | — | — | — | — |
| `08e075c7` (knowledge_update) | — | correct | — | — | — | — |

| Run | Question type | Accuracy | Answer kind | Context supported | Memories stored | Write ms | Read ms | Status |
|---|---|---|---|---|---|---|---|---|
| `265-longmemeval-01493427` | — | — | — | — | — | — | — | failed |
| `265-round4-longmemeval-01493427-smoke` | knowledge_update | 0.0% (0/1) | error | — | 242 | 520233 | 0 | failed |
| `265-round5-longmemeval-01493427-smoke` | knowledge_update | 100.0% (1/1) | many | 100.0% (1/1) | 242 | 620568 | 449 | complete |
| `265-round5-longmemeval-01493427` | knowledge_update | 100.0% (1/1) | many | 100.0% (1/1) | 242 | 584031 | 333 | complete |
| `265-round5-longmemeval-031748ae` | knowledge_update | 100.0% (1/1) | many | 100.0% (1/1) | 246 | 566177 | 465 | complete |
| `265-round5-longmemeval-031748ae_abs` | abstention | 0.0% (0/1) | many | 100.0% (1/1) | 258 | 574870 | 392 | complete |
| `265-round5-longmemeval-06db6396` | knowledge_update | 100.0% (1/1) | many | 100.0% (1/1) | 240 | 647779 | 380 | complete |
| `265-round5-longmemeval-07741c44` | knowledge_update | 100.0% (1/1) | many | 100.0% (1/1) | 254 | 693259 | 370 | complete |
| `265-round5-longmemeval-07741c45` | knowledge_update | 0.0% (0/1) | many | 0.0% (0/1) | 261 | 635150 | 372 | complete |
| `265-round5-longmemeval-08e075c7` | knowledge_update | 100.0% (1/1) | many | 100.0% (1/1) | 241 | 591259 | 367 | complete |
| `265-round6-longmemeval-01493427` | knowledge_update | 100.0% (1/1) | many | 100.0% (1/1) | 242 | 671388 | 382 | complete |
| `265-round6-longmemeval-031748ae` | — | — | — | — | — | — | — | failed |
| `265-round7-longmemeval-01493427` | knowledge_update | 100.0% (1/1) | many | 100.0% (1/1) | 242 | 647467 | 446 | complete |
| `265-round7-longmemeval-031748ae` | knowledge_update | 100.0% (1/1) | many | 100.0% (1/1) | 246 | 622090 | 438 | complete |
| `265-round7-longmemeval-031748ae_abs` | abstention | 0.0% (0/1) | error | — | 12 | 32516 | 0 | failed |
| `265-round8-longmemeval-01493427` | — | — | — | — | — | — | — | failed |

## Per-run detail

### 216-eval-sdk-update

| Field | Value |
|---|---|
| Status | failed — no final report; progress stopped at 5/199 done (last per-question states: awaiting_read 193, failed 5, reading 1); 5 ingest failure(s) |
| Benchmark / mode | locomo / ingest_and_read |
| Scope | conv-26 (199 q) |
| Start (UTC) | 2026-12-11T19:53:47Z |
| End (UTC) | 2026-12-11T19:53:58Z (mtime of last progress write) |
| Duration | 11s |
| Server / brain-eval / build | — / — / — |
| Questions | total 199, graded 5, correct 0, partial —, incorrect —, errored —, abstained — |
| Accuracy | 0.0% (0/5) (raw 0.0) |
| Last progress counts | selected 199, pending 193, active 1, done 5, graded 5, failed 5, ingest_failed 5, retrieval_failed 5, accuracy 0 |
| partial.jsonl records | 5 graded, 0 correct |

### 216-eval-sdk-update-ack-probe

| Field | Value |
|---|---|
| Status | failed — every question errored (1 failed task(s), 1 ingestion error(s), 1 retrieval error(s)) |
| Benchmark / mode | locomo / ingest |
| Scope | conv-26 (1 q) |
| Question ids | conv-26-0000 |
| Start (UTC) | 2026-12-11T19:54:33Z |
| End (UTC) | 2026-12-11T19:54:49Z (run.json) |
| Duration | 16s |
| Report file | locomo-1797018873184254000.json |
| brain-eval pipeline commit | ca7b4419a69d22b97077727211083804adbda52f (dirty=True) |
| Server / brain-eval / build | brain-server/0.4.3 / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_conv26_1a57af2fd569 |
| Questions | total 1, graded 1, correct 0, partial 0, incorrect 1, errored 1, abstained 0 |
| Accuracy | 0.0% (0/1) (raw 0.0) |
| Committed answers / precision | 0 / — |
| Ingestion / retrieval errors | 1 / 1 |
| Task completeness | failed 1, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar False |
| Per category | temporal 0.0% (0/1) |
| Write latency ms (p50/p95/mean) | 0/0/0 |
| Read latency ms (p50/p95/mean, p99*) | 0/0/0, — |
| Memories written (attempted/stored/dedup) | 0/0/0 |
| Tokens | synthesis total — (avg —), judge total 331, system grand total — |
| Extraction tiers | pattern 429, classifier 147, llm 3, failed 426; drain queues_empty |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-locomo-conv26

| Field | Value |
|---|---|
| Status | failed — no final report; progress stopped at 0/199 done (last per-question states: ingesting 199) |
| Benchmark / mode | locomo / ingest_and_read |
| Scope | conv-26 (199 q) |
| Start (UTC) | 2026-12-13T03:09:35Z |
| End (UTC) | 2026-12-13T03:09:35Z (mtime of last progress write) |
| Duration | 0s |
| Server / brain-eval / build | — / — / — |
| Questions | total 199, graded —, correct —, partial —, incorrect —, errored —, abstained — |
| Last progress counts | selected 199, pending 0, active 199, done 0, graded 0, failed 0, ingest_failed 0, retrieval_failed 0, accuracy — |

### 265-longmemeval-01493427

| Field | Value |
|---|---|
| Status | failed — no final report; progress stopped at 0/1 done (last per-question states: ingesting 1) |
| Benchmark / mode | longmemeval-s / ingest_and_read |
| Scope | 01493427 (1 q) |
| Question ids | 01493427 |
| Start (UTC) | 2026-12-13T03:16:23Z |
| End (UTC) | 2026-12-13T03:16:23Z (mtime of last progress write) |
| Duration | 0s |
| Server / brain-eval / build | — / — / — |
| Questions | total 1, graded —, correct —, partial —, incorrect —, errored —, abstained — |
| Last progress counts | selected 1, pending 0, active 1, done 0, graded 0, failed 0, ingest_failed 0, retrieval_failed 0, accuracy — |

### 265-round4-longmemeval-01493427-smoke

| Field | Value |
|---|---|
| Status | failed — every question errored (1 failed task(s), 1 retrieval error(s)) |
| Benchmark / mode | longmemeval-s / ingest |
| Scope | 01493427 (1 q) |
| Question ids | 01493427 |
| Start (UTC) | 2026-12-13T03:32:00Z |
| End (UTC) | 2026-12-13T03:40:54Z (run.json) |
| Duration | 8m54s |
| Report file | longmemeval-s-1797132720397455000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_e4e2519219a6 |
| Questions | total 1, graded 1, correct 0, partial 0, incorrect 1, errored 1, abstained 0 |
| Accuracy | 0.0% (0/1) (raw 0.0) |
| Committed answers / precision | 0 / — |
| Ingestion / retrieval errors | 0 / 1 |
| Task completeness | failed 1, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar False |
| Per question type | knowledge_update 0.0% (0/1) |
| Write latency ms (p50/p95/mean) | 520233/520233/520233 |
| Read latency ms (p50/p95/mean, p99*) | 0/0/0, — |
| Memories written (attempted/stored/dedup) | 242/242/0 |
| Ingest throughput | 0.47 memories/s (stored / write wall time) |
| Tokens | synthesis total — (avg —), judge total 317, system grand total — |
| Extraction tiers | pattern 295, classifier 295, llm 290, failed 16; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round5-longmemeval-01493427-smoke

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | longmemeval-s / ingest |
| Scope | 01493427 (1 q) |
| Question ids | 01493427 |
| Start (UTC) | 2026-12-13T03:56:34Z |
| End (UTC) | 2026-12-13T04:07:12Z (run.json) |
| Duration | 10m38s |
| Report file | longmemeval-s-1797134194677444000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_d8ab9d4e48ae |
| Questions | total 1, graded 1, correct 1, partial 0, incorrect 0, errored 0, abstained 0 |
| Accuracy | 100.0% (1/1) (raw 1.0) |
| Committed answers / precision | 1 / 100.0% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per question type | knowledge_update 100.0% (1/1) |
| Context recall | 100.0% (1/1) |
| Retrieval (substring, diagnostic) | R@1 1, R@5 1, R@10 1, NDCG@5 1 (1 q), NDCG@10 1 (1 q), MRR 1, queries 1 |
| Write latency ms (p50/p95/mean) | 620568/620568/620568 |
| Read latency ms (p50/p95/mean, p99*) | 449/449/449, 449 |
| Memories written (attempted/stored/dedup) | 242/242/0 |
| Ingest throughput | 0.39 memories/s (stored / write wall time) |
| Tokens | synthesis total 1515 (avg 1515), judge total 1379, system grand total — |
| Extraction tiers | pattern 544, classifier 544, llm 535, failed 29; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round5-locomo-conv26

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | locomo / ingest |
| Scope | conv-26 (199 q) |
| Start (UTC) | 2026-12-13T04:07:28Z |
| End (UTC) | 2026-12-13T04:32:50Z (run.json) |
| Duration | 25m22s |
| Report file | locomo-1797134848761859000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_9d3ca1fdbd01 |
| Questions | total 199, graded 199, correct 124, partial 0, incorrect 75, errored 0, abstained 0 |
| Accuracy | 62.3% (124/199) (raw 0.6231155778894473) |
| Committed answers / precision | 154 / 61.0% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per category | multi-hop 25.0% (8/32); temporal 91.9% (34/37); open-domain 61.5% (8/13); single-hop 62.9% (44/70); adversarial / unanswerable 63.8% (30/47) |
| Context recall | 68.3% (136/199) |
| Retrieval (substring, diagnostic) | R@1 0.0653, R@5 0.0905, R@10 0.1106, NDCG@5 0.6953 (22 q), NDCG@10 0.7670 (22 q), MRR 0.0767, queries 199 |
| Write latency ms (p50/p95/mean) | 554907/554907/554907 |
| Read latency ms (p50/p95/mean, p99*) | 415/549/413, 660 |
| Memories written (attempted/stored/dedup) | 419/419/0 |
| Ingest throughput | 0.76 memories/s (stored / write wall time) |
| Tokens | synthesis total 239671 (avg 1204.3769), judge total 214910, system grand total — |
| Extraction tiers | pattern 983, classifier 983, llm 974, failed 34; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round5-longmemeval-01493427

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | longmemeval-s / ingest |
| Scope | 01493427 (1 q) |
| Question ids | 01493427 |
| Start (UTC) | 2026-12-13T04:34:39Z |
| End (UTC) | 2026-12-13T04:44:41Z (run.json) |
| Duration | 10m02s |
| Report file | longmemeval-s-1797136479655256000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_b55cc0e712c2 |
| Questions | total 1, graded 1, correct 1, partial 0, incorrect 0, errored 0, abstained 0 |
| Accuracy | 100.0% (1/1) (raw 1.0) |
| Committed answers / precision | 1 / 100.0% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per question type | knowledge_update 100.0% (1/1) |
| Context recall | 100.0% (1/1) |
| Retrieval (substring, diagnostic) | R@1 1, R@5 1, R@10 1, NDCG@5 1 (1 q), NDCG@10 1 (1 q), MRR 1, queries 1 |
| Write latency ms (p50/p95/mean) | 584031/584031/584031 |
| Read latency ms (p50/p95/mean, p99*) | 333/333/333, 333 |
| Memories written (attempted/stored/dedup) | 242/242/0 |
| Ingest throughput | 0.41 memories/s (stored / write wall time) |
| Tokens | synthesis total 1515 (avg 1515), judge total 1373, system grand total — |
| Extraction tiers | pattern 1228, classifier 1228, llm 1219, failed 34; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round5-longmemeval-031748ae

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | longmemeval-s / ingest |
| Scope | 031748ae (1 q) |
| Question ids | 031748ae |
| Start (UTC) | 2026-12-13T04:45:28Z |
| End (UTC) | 2026-12-13T04:55:11Z (run.json) |
| Duration | 9m43s |
| Report file | longmemeval-s-1797137128457804000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_684c5e5f45cd |
| Questions | total 1, graded 1, correct 1, partial 0, incorrect 0, errored 0, abstained 0 |
| Accuracy | 100.0% (1/1) (raw 1.0) |
| Committed answers / precision | 1 / 100.0% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per question type | knowledge_update 100.0% (1/1) |
| Context recall | 100.0% (1/1) |
| Retrieval (substring, diagnostic) | R@1 0, R@5 0, R@10 0, NDCG@5 — (0 q), NDCG@10 — (0 q), MRR 0, queries 1 |
| Write latency ms (p50/p95/mean) | 566177/566177/566177 |
| Read latency ms (p50/p95/mean, p99*) | 465/465/465, 465 |
| Memories written (attempted/stored/dedup) | 246/246/0 |
| Ingest throughput | 0.43 memories/s (stored / write wall time) |
| Tokens | synthesis total 1362 (avg 1362), judge total 1289, system grand total — |
| Extraction tiers | pattern 1480, classifier 1480, llm 1471, failed 34; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round5-longmemeval-031748ae_abs

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | longmemeval-s / ingest |
| Scope | 031748ae_abs (1 q) |
| Question ids | 031748ae_abs |
| Start (UTC) | 2026-12-13T04:55:58Z |
| End (UTC) | 2026-12-13T05:05:50Z (run.json) |
| Duration | 9m52s |
| Report file | longmemeval-s-1797137758623866000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_2360d3ebef41 |
| Questions | total 1, graded 1, correct 0, partial 0, incorrect 1, errored 0, abstained 0 |
| Accuracy | 0.0% (0/1) (raw 0.0) |
| Committed answers / precision | 1 / 0.0% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per question type | abstention 0.0% (0/1) |
| Context recall | 100.0% (1/1) |
| Retrieval (substring, diagnostic) | R@1 0, R@5 0, R@10 0, NDCG@5 — (0 q), NDCG@10 — (0 q), MRR 0, queries 1 |
| Write latency ms (p50/p95/mean) | 574870/574870/574870 |
| Read latency ms (p50/p95/mean, p99*) | 392/392/392, 392 |
| Memories written (attempted/stored/dedup) | 258/258/0 |
| Ingest throughput | 0.45 memories/s (stored / write wall time) |
| Tokens | synthesis total 1292 (avg 1292), judge total 1198, system grand total — |
| Extraction tiers | pattern 1742, classifier 1742, llm 1733, failed 34; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round5-longmemeval-06db6396

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | longmemeval-s / ingest |
| Scope | 06db6396 (1 q) |
| Question ids | 06db6396 |
| Start (UTC) | 2026-12-13T05:06:37Z |
| End (UTC) | 2026-12-13T05:17:42Z (run.json) |
| Duration | 11m05s |
| Report file | longmemeval-s-1797138397954628000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_941dfd8d4185 |
| Questions | total 1, graded 1, correct 1, partial 0, incorrect 0, errored 0, abstained 0 |
| Accuracy | 100.0% (1/1) (raw 1.0) |
| Committed answers / precision | 1 / 100.0% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per question type | knowledge_update 100.0% (1/1) |
| Context recall | 100.0% (1/1) |
| Retrieval (substring, diagnostic) | R@1 1, R@5 1, R@10 1, NDCG@5 0.6131 (1 q), NDCG@10 0.8066 (1 q), MRR 1, queries 1 |
| Write latency ms (p50/p95/mean) | 647779/647779/647779 |
| Read latency ms (p50/p95/mean, p99*) | 380/380/380, 380 |
| Memories written (attempted/stored/dedup) | 240/240/0 |
| Ingest throughput | 0.37 memories/s (stored / write wall time) |
| Tokens | synthesis total 1273 (avg 1273), judge total 1131, system grand total — |
| Extraction tiers | pattern 1987, classifier 1987, llm 1978, failed 35; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round5-longmemeval-07741c44

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | longmemeval-s / ingest |
| Scope | 07741c44 (1 q) |
| Question ids | 07741c44 |
| Start (UTC) | 2026-12-13T05:18:29Z |
| End (UTC) | 2026-12-13T05:30:19Z (run.json) |
| Duration | 11m50s |
| Report file | longmemeval-s-1797139109528631000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_a92b019d0fe5 |
| Questions | total 1, graded 1, correct 1, partial 0, incorrect 0, errored 0, abstained 0 |
| Accuracy | 100.0% (1/1) (raw 1.0) |
| Committed answers / precision | 1 / 100.0% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per question type | knowledge_update 100.0% (1/1) |
| Context recall | 100.0% (1/1) |
| Retrieval (substring, diagnostic) | R@1 1, R@5 1, R@10 1, NDCG@5 1 (1 q), NDCG@10 1 (1 q), MRR 1, queries 1 |
| Write latency ms (p50/p95/mean) | 693259/693259/693259 |
| Read latency ms (p50/p95/mean, p99*) | 370/370/370, 370 |
| Memories written (attempted/stored/dedup) | 254/254/0 |
| Ingest throughput | 0.37 memories/s (stored / write wall time) |
| Tokens | synthesis total 1145 (avg 1145), judge total 1005, system grand total — |
| Extraction tiers | pattern 2248, classifier 2248, llm 2239, failed 36; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round5-longmemeval-07741c45

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | longmemeval-s / ingest |
| Scope | 07741c45 (1 q) |
| Question ids | 07741c45 |
| Start (UTC) | 2026-12-13T05:31:07Z |
| End (UTC) | 2026-12-13T05:41:59Z (run.json) |
| Duration | 10m52s |
| Report file | longmemeval-s-1797139867177374000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_f743ab11661d |
| Questions | total 1, graded 1, correct 0, partial 0, incorrect 1, errored 0, abstained 0 |
| Accuracy | 0.0% (0/1) (raw 0.0) |
| Committed answers / precision | 1 / 0.0% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per question type | knowledge_update 0.0% (0/1) |
| Context recall | 0.0% (0/1) |
| Retrieval (substring, diagnostic) | R@1 0, R@5 0, R@10 0, NDCG@5 — (0 q), NDCG@10 — (0 q), MRR 0, queries 1 |
| Write latency ms (p50/p95/mean) | 635150/635150/635150 |
| Read latency ms (p50/p95/mean, p99*) | 372/372/372, 372 |
| Memories written (attempted/stored/dedup) | 261/261/0 |
| Ingest throughput | 0.41 memories/s (stored / write wall time) |
| Tokens | synthesis total 1096 (avg 1096), judge total 970, system grand total — |
| Extraction tiers | pattern 2519, classifier 2519, llm 2510, failed 36; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round5-longmemeval-08e075c7

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | longmemeval-s / ingest |
| Scope | 08e075c7 (1 q) |
| Question ids | 08e075c7 |
| Start (UTC) | 2026-12-13T05:42:46Z |
| End (UTC) | 2026-12-13T05:52:55Z (run.json) |
| Duration | 10m09s |
| Report file | longmemeval-s-1797140566575874000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_acfccb07e9ef |
| Questions | total 1, graded 1, correct 1, partial 0, incorrect 0, errored 0, abstained 0 |
| Accuracy | 100.0% (1/1) (raw 1.0) |
| Committed answers / precision | 1 / 100.0% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per question type | knowledge_update 100.0% (1/1) |
| Context recall | 100.0% (1/1) |
| Retrieval (substring, diagnostic) | R@1 1, R@5 1, R@10 1, NDCG@5 1 (1 q), NDCG@10 1 (1 q), MRR 1, queries 1 |
| Write latency ms (p50/p95/mean) | 591259/591259/591259 |
| Read latency ms (p50/p95/mean, p99*) | 367/367/367, 367 |
| Memories written (attempted/stored/dedup) | 241/241/0 |
| Ingest throughput | 0.41 memories/s (stored / write wall time) |
| Tokens | synthesis total 1374 (avg 1374), judge total 1241, system grand total — |
| Extraction tiers | pattern 2764, classifier 2764, llm 2755, failed 37; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round6-locomo-conv26

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | locomo / ingest |
| Scope | conv-26 (199 q) |
| Start (UTC) | 2026-12-13T06:07:22Z |
| End (UTC) | 2026-12-13T06:35:06Z (run.json) |
| Duration | 27m43s |
| Report file | locomo-1797142042911870000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_0514e67c30c9 |
| Questions | total 199, graded 199, correct 115, partial 0, incorrect 84, errored 0, abstained 0 |
| Accuracy | 57.8% (115/199) (raw 0.5778894472361809) |
| Committed answers / precision | 162 / 55.6% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per category | multi-hop 21.9% (7/32); temporal 89.2% (33/37); open-domain 53.8% (7/13); single-hop 61.4% (43/70); adversarial / unanswerable 53.2% (25/47) |
| Context recall | 65.3% (130/199) |
| Retrieval (substring, diagnostic) | R@1 0.0503, R@5 0.0955, R@10 0.1106, NDCG@5 0.6508 (22 q), NDCG@10 0.7090 (22 q), MRR 0.0674, queries 199 |
| Write latency ms (p50/p95/mean) | 646024/646024/646024 |
| Read latency ms (p50/p95/mean, p99*) | 385/556/403, 643 |
| Memories written (attempted/stored/dedup) | 419/419/0 |
| Ingest throughput | 0.65 memories/s (stored / write wall time) |
| Tokens | synthesis total 249995 (avg 1256.2563), judge total 218283, system grand total — |
| Extraction tiers | pattern 439, classifier 439, llm 439, failed 4; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round6-longmemeval-01493427

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | longmemeval-s / ingest |
| Scope | 01493427 (1 q) |
| Question ids | 01493427 |
| Start (UTC) | 2026-12-13T06:36:45Z |
| End (UTC) | 2026-12-13T06:48:14Z (run.json) |
| Duration | 11m28s |
| Report file | longmemeval-s-1797143805946258000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_eaea726b5cf2 |
| Questions | total 1, graded 1, correct 1, partial 0, incorrect 0, errored 0, abstained 0 |
| Accuracy | 100.0% (1/1) (raw 1.0) |
| Committed answers / precision | 1 / 100.0% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per question type | knowledge_update 100.0% (1/1) |
| Context recall | 100.0% (1/1) |
| Retrieval (substring, diagnostic) | R@1 0, R@5 1, R@10 1, NDCG@5 0.5000 (1 q), NDCG@10 0.5000 (1 q), MRR 0.3333, queries 1 |
| Write latency ms (p50/p95/mean) | 671388/671388/671388 |
| Read latency ms (p50/p95/mean, p99*) | 382/382/382, 382 |
| Memories written (attempted/stored/dedup) | 242/242/0 |
| Ingest throughput | 0.36 memories/s (stored / write wall time) |
| Tokens | synthesis total 1397 (avg 1397), judge total 1231, system grand total — |
| Extraction tiers | pattern 684, classifier 684, llm 684, failed 4; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round6-longmemeval-031748ae

| Field | Value |
|---|---|
| Status | failed — no final report; progress stopped at 0/1 done (last per-question states: awaiting_read 1) |
| Benchmark / mode | longmemeval-s / ingest_and_read |
| Scope | 031748ae (1 q) |
| Question ids | 031748ae |
| Start (UTC) | 2026-12-13T06:49:05Z |
| End (UTC) | 2026-12-13T07:00:41Z (mtime of last progress write) |
| Duration | 11m36s |
| Server / brain-eval / build | — / — / — |
| Questions | total 1, graded —, correct —, partial —, incorrect —, errored —, abstained — |
| Last progress counts | selected 1, pending 1, active 0, done 0, graded 0, failed 0, ingest_failed 0, retrieval_failed 0, accuracy — |

### 265-round7-locomo-conv26

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | locomo / ingest |
| Scope | conv-26 (199 q) |
| Start (UTC) | 2026-12-13T07:47:51Z |
| End (UTC) | 2026-12-13T08:13:12Z (run.json) |
| Duration | 25m21s |
| Report file | locomo-1797148071338764000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_19595044962d |
| Questions | total 199, graded 199, correct 119, partial 0, incorrect 80, errored 0, abstained 0 |
| Accuracy | 59.8% (119/199) (raw 0.5979899497487438) |
| Committed answers / precision | 154 / 57.1% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per category | multi-hop 21.9% (7/32); temporal 91.9% (34/37); open-domain 46.2% (6/13); single-hop 58.6% (41/70); adversarial / unanswerable 66.0% (31/47) |
| Context recall | 66.8% (133/199) |
| Retrieval (substring, diagnostic) | R@1 0.0603, R@5 0.0955, R@10 0.1055, NDCG@5 0.7116 (21 q), NDCG@10 0.7529 (21 q), MRR 0.0719, queries 199 |
| Write latency ms (p50/p95/mean) | 485649/485649/485649 |
| Read latency ms (p50/p95/mean, p99*) | 386/584/412, 652 |
| Memories written (attempted/stored/dedup) | 419/419/0 |
| Ingest throughput | 0.86 memories/s (stored / write wall time) |
| Tokens | synthesis total 250729 (avg 1259.9447), judge total 219538, system grand total — |
| Extraction tiers | pattern 439, classifier 439, llm 453, failed 0; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round7-longmemeval-01493427

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | longmemeval-s / ingest |
| Scope | 01493427 (1 q) |
| Question ids | 01493427 |
| Start (UTC) | 2026-12-13T08:14:40Z |
| End (UTC) | 2026-12-13T08:25:44Z (run.json) |
| Duration | 11m03s |
| Report file | longmemeval-s-1797149680872123000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_8ec8a2100a2f |
| Questions | total 1, graded 1, correct 1, partial 0, incorrect 0, errored 0, abstained 0 |
| Accuracy | 100.0% (1/1) (raw 1.0) |
| Committed answers / precision | 1 / 100.0% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per question type | knowledge_update 100.0% (1/1) |
| Context recall | 100.0% (1/1) |
| Retrieval (substring, diagnostic) | R@1 0, R@5 1, R@10 1, NDCG@5 0.4307 (1 q), NDCG@10 0.4307 (1 q), MRR 0.2500, queries 1 |
| Write latency ms (p50/p95/mean) | 647467/647467/647467 |
| Read latency ms (p50/p95/mean, p99*) | 446/446/446, 446 |
| Memories written (attempted/stored/dedup) | 242/242/0 |
| Ingest throughput | 0.37 memories/s (stored / write wall time) |
| Tokens | synthesis total 1482 (avg 1482), judge total 1279, system grand total — |
| Extraction tiers | pattern 684, classifier 684, llm 698, failed 0; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round7-longmemeval-031748ae

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | longmemeval-s / ingest |
| Scope | 031748ae (1 q) |
| Question ids | 031748ae |
| Start (UTC) | 2026-12-13T08:26:21Z |
| End (UTC) | 2026-12-13T08:37:02Z (run.json) |
| Duration | 10m41s |
| Report file | longmemeval-s-1797150381628295000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_2efe83e9083c |
| Questions | total 1, graded 1, correct 1, partial 0, incorrect 0, errored 0, abstained 0 |
| Accuracy | 100.0% (1/1) (raw 1.0) |
| Committed answers / precision | 1 / 100.0% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per question type | knowledge_update 100.0% (1/1) |
| Context recall | 100.0% (1/1) |
| Retrieval (substring, diagnostic) | R@1 0, R@5 0, R@10 0, NDCG@5 — (0 q), NDCG@10 — (0 q), MRR 0, queries 1 |
| Write latency ms (p50/p95/mean) | 622090/622090/622090 |
| Read latency ms (p50/p95/mean, p99*) | 438/438/438, 438 |
| Memories written (attempted/stored/dedup) | 246/246/0 |
| Ingest throughput | 0.40 memories/s (stored / write wall time) |
| Tokens | synthesis total 1392 (avg 1392), judge total 1299, system grand total — |
| Extraction tiers | pattern 936, classifier 936, llm 958, failed 1; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round7-longmemeval-031748ae_abs

| Field | Value |
|---|---|
| Status | failed — every question errored (1 failed task(s), 1 ingestion error(s), 2 incomplete derivation(s)) |
| Benchmark / mode | longmemeval-s / ingest |
| Scope | 031748ae_abs (1 q) |
| Question ids | 031748ae_abs |
| Start (UTC) | 2026-12-13T08:37:38Z |
| End (UTC) | 2026-12-13T08:48:11Z (run.json) |
| Duration | 10m33s |
| Report file | longmemeval-s-1797151058948798000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_bcd3c4969fcb |
| Questions | total 1, graded 1, correct 0, partial 0, incorrect 1, errored 1, abstained 0 |
| Accuracy | 0.0% (0/1) (raw 0.0) |
| Committed answers / precision | 0 / — |
| Ingestion / retrieval errors | 1 / 0 |
| Task completeness | failed 1, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 2, publication bar False |
| Per question type | abstention 0.0% (0/1) |
| Write latency ms (p50/p95/mean) | 32516/32516/32516 |
| Read latency ms (p50/p95/mean, p99*) | 0/0/0, 0 |
| Memories written (attempted/stored/dedup) | 12/12/0 |
| Ingest throughput | 0.37 memories/s (stored / write wall time) |
| Extraction tiers | pattern 949, classifier 949, llm 971, failed 1; drain queues_not_empty |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers; not clean: 2 fresh memories lack successful extraction |

### 265-round8-locomo-conv26

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | locomo / ingest |
| Scope | conv-26 (199 q) |
| Start (UTC) | 2026-12-13T12:11:17Z |
| End (UTC) | 2026-12-13T12:38:27Z (run.json) |
| Duration | 27m10s |
| Report file | locomo-1797163877688244000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_6a69517bf0b9 |
| Questions | total 199, graded 199, correct 134, partial 0, incorrect 65, errored 0, abstained 0 |
| Accuracy | 67.3% (134/199) (raw 0.6733668341708543) |
| Committed answers / precision | 166 / 65.1% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per category | multi-hop 34.4% (11/32); temporal 86.5% (32/37); open-domain 53.8% (7/13); single-hop 82.9% (58/70); adversarial / unanswerable 55.3% (26/47) |
| Context recall | 75.4% (150/199) |
| Retrieval (substring, diagnostic) | R@1 0.0754, R@5 0.1457, R@10 0.1508, NDCG@5 0.7379 (30 q), NDCG@10 0.7679 (30 q), MRR 0.1048, queries 199 |
| Write latency ms (p50/p95/mean) | 519041/519041/519041 |
| Read latency ms (p50/p95/mean, p99*) | 424/513/421, 579 |
| Memories written (attempted/stored/dedup) | 419/419/0 |
| Ingest throughput | 0.81 memories/s (stored / write wall time) |
| Tokens | synthesis total 277919 (avg 1396.5779), judge total 227320, system grand total — |
| Extraction tiers | pattern 438, classifier 438, llm 438, failed 0; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round8-longmemeval-01493427

| Field | Value |
|---|---|
| Status | failed — no final report; progress stopped at 0/1 done (last per-question states: ingesting 1) |
| Benchmark / mode | longmemeval-s / ingest_and_read |
| Scope | 01493427 (1 q) |
| Question ids | 01493427 |
| Start (UTC) | 2026-12-13T12:40:12Z |
| End (UTC) | 2026-12-13T12:40:12Z (mtime of last progress write) |
| Duration | 0s |
| Server / brain-eval / build | — / — / — |
| Questions | total 1, graded —, correct —, partial —, incorrect —, errored —, abstained — |
| Last progress counts | selected 1, pending 0, active 1, done 0, graded 0, failed 0, ingest_failed 0, retrieval_failed 0, accuracy — |

### 265-round9-locomo-conv26

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | locomo / ingest |
| Scope | conv-26 (199 q) |
| Start (UTC) | 2026-12-13T12:54:24Z |
| End (UTC) | 2026-12-13T13:23:13Z (run.json) |
| Duration | 28m49s |
| Report file | locomo-1797166464717031000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_0259eab5c307 |
| Questions | total 199, graded 199, correct 140, partial 0, incorrect 59, errored 0, abstained 0 |
| Accuracy | 70.4% (140/199) (raw 0.7035175879396985) |
| Committed answers / precision | 168 / 67.9% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per category | multi-hop 46.9% (15/32); temporal 75.7% (28/37); open-domain 61.5% (8/13); single-hop 90.0% (63/70); adversarial / unanswerable 55.3% (26/47) |
| Context recall | 74.9% (149/199) |
| Retrieval (substring, diagnostic) | R@1 0.0854, R@5 0.1407, R@10 0.1608, NDCG@5 0.7148 (32 q), NDCG@10 0.7644 (32 q), MRR 0.1101, queries 199 |
| Write latency ms (p50/p95/mean) | 538188/538188/538188 |
| Read latency ms (p50/p95/mean, p99*) | 459/796/547, 3312 |
| Memories written (attempted/stored/dedup) | 419/419/0 |
| Ingest throughput | 0.78 memories/s (stored / write wall time) |
| Tokens | synthesis total 512403 (avg 2574.8894), judge total 226675, system grand total — |
| Extraction tiers | pattern 1012, classifier 1012, llm 1012, failed 0; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round10-locomo-conv26

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | locomo / ingest |
| Scope | conv-26 (199 q) |
| Start (UTC) | 2026-12-13T14:50:00Z |
| End (UTC) | 2026-12-13T15:21:52Z (run.json) |
| Duration | 31m52s |
| Report file | locomo-1797173400152084000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_6cc22dbe28b4 |
| Questions | total 199, graded 199, correct 144, partial 0, incorrect 55, errored 0, abstained 0 |
| Accuracy | 72.4% (144/199) (raw 0.7236180904522613) |
| Committed answers / precision | 166 / 68.7% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per category | multi-hop 31.2% (10/32); temporal 91.9% (34/37); open-domain 61.5% (8/13); single-hop 87.1% (61/70); adversarial / unanswerable 66.0% (31/47) |
| Context recall | 73.4% (146/199) |
| Retrieval (substring, diagnostic) | R@1 0.0553, R@5 0.1256, R@10 0.1357, NDCG@5 0.6820 (27 q), NDCG@10 0.7132 (27 q), MRR 0.0845, queries 199 |
| Write latency ms (p50/p95/mean) | 676124/676124/676124 |
| Read latency ms (p50/p95/mean, p99*) | 387/539/405, 694 |
| Memories written (attempted/stored/dedup) | 419/419/0 |
| Ingest throughput | 0.62 memories/s (stored / write wall time) |
| Tokens | synthesis total 536584 (avg 2696.4020), judge total —, system grand total — |
| Extraction tiers | pattern 438, classifier 438, llm 438, failed 0; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 265-round11-locomo-full

| Field | Value |
|---|---|
| Status | failed — no final report; progress stopped at 0/1986 done (last per-question states: awaiting_read 999, ingesting 348) |
| Benchmark / mode | locomo / ingest_and_read |
| Scope | conv-26, conv-30, conv-41, conv-42, conv-43, conv-44, conv-47, conv-48, conv-49, conv-50 (1986 q) |
| Start (UTC) | 2026-12-13T16:17:55Z |
| End (UTC) | 2026-12-13T17:14:30Z (mtime of last progress write) |
| Duration | 56m35s |
| Server / brain-eval / build | — / — / — |
| Questions | total 1986, graded —, correct —, partial —, incorrect —, errored —, abstained — |
| Last progress counts | selected 1986, pending 1638, active 348, done 0, graded 0, failed 0, ingest_failed 0, retrieval_failed 0, accuracy — |

### 317-read-conv-26

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | locomo / read_only |
| Scope | conv-26 (199 q) |
| Start (UTC) | 2026-12-13T17:39:33Z |
| End (UTC) | 2026-12-13T17:58:27Z (run.json) |
| Duration | 18m53s |
| Report file | locomo-1797183573654095000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_acf3d09f6900 |
| Questions | total 199, graded 199, correct 140, partial 0, incorrect 59, errored 0, abstained 0 |
| Accuracy | 70.4% (140/199) (raw 0.7035175879396985) |
| Committed answers / precision | 167 / 67.1% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per category | multi-hop 28.1% (9/32); temporal 86.5% (32/37); open-domain 61.5% (8/13); single-hop 90.0% (63/70); adversarial / unanswerable 59.6% (28/47) |
| Context recall | 70.4% (140/199) |
| Retrieval (substring, diagnostic) | R@1 0.0503, R@5 0.1005, R@10 0.1307, NDCG@5 0.5854 (26 q), NDCG@10 0.6611 (26 q), MRR 0.0728, queries 199 |
| Write latency ms (p50/p95/mean) | 0/0/0 |
| Read latency ms (p50/p95/mean, p99*) | 412/681/451, 928 |
| Memories written (attempted/stored/dedup) | 0/0/0 |
| Tokens | synthesis total 531252 (avg 2669.6080), judge total 227022, system grand total — |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 317-read-conv-30

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | locomo / read_only |
| Scope | conv-30 (105 q) |
| Start (UTC) | 2026-12-13T17:41:47Z |
| End (UTC) | 2026-12-13T17:51:54Z (run.json) |
| Duration | 10m07s |
| Report file | locomo-1797183707732296000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_acf3d09f6900 |
| Questions | total 105, graded 105, correct 78, partial 0, incorrect 27, errored 0, abstained 0 |
| Accuracy | 74.3% (78/105) (raw 0.7428571428571429) |
| Committed answers / precision | 85 / 70.6% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per category | multi-hop 27.3% (3/11); temporal 84.6% (22/26); single-hop 79.5% (35/44); adversarial / unanswerable 75.0% (18/24) |
| Context recall | 79.0% (83/105) |
| Retrieval (substring, diagnostic) | R@1 0.1524, R@5 0.2286, R@10 0.2571, NDCG@5 0.6874 (27 q), NDCG@10 0.7737 (27 q), MRR 0.1866, queries 105 |
| Write latency ms (p50/p95/mean) | 0/0/0 |
| Read latency ms (p50/p95/mean, p99*) | 425/794/456, 893 |
| Memories written (attempted/stored/dedup) | 0/0/0 |
| Tokens | synthesis total 272043 (avg 2590.8857), judge total 119427, system grand total — |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 317-read-conv-41

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | locomo / read_only |
| Scope | conv-41 (193 q) |
| Start (UTC) | 2026-12-13T17:41:47Z |
| End (UTC) | 2026-12-13T18:00:29Z (run.json) |
| Duration | 18m42s |
| Report file | locomo-1797183707745555000.json |
| brain-eval pipeline commit | a2673324fd6d7097dc00f6a009c343190797f4d7 (dirty=True) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_acf3d09f6900 |
| Questions | total 193, graded 193, correct 144, partial 0, incorrect 49, errored 0, abstained 0 |
| Accuracy | 74.6% (144/193) (raw 0.7461139896373057) |
| Committed answers / precision | 158 / 73.4% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per category | multi-hop 38.7% (12/31); temporal 96.3% (26/27); open-domain 37.5% (3/8); single-hop 87.2% (75/86); adversarial / unanswerable 68.3% (28/41) |
| Context recall | 75.1% (145/193) |
| Retrieval (substring, diagnostic) | R@1 0.1295, R@5 0.2539, R@10 0.2902, NDCG@5 0.6410 (56 q), NDCG@10 0.7056 (56 q), MRR 0.1783, queries 193 |
| Write latency ms (p50/p95/mean) | 0/0/0 |
| Read latency ms (p50/p95/mean, p99*) | 411/722/461, 1067 |
| Memories written (attempted/stored/dedup) | 0/0/0 |
| Tokens | synthesis total 496568 (avg 2572.8912), judge total 215133, system grand total — |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 317-read-conv-43

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | locomo / read_only |
| Scope | conv-43 (242 q) |
| Start (UTC) | 2026-12-13T18:01:28Z |
| End (UTC) | 2026-12-13T18:24:46Z (run.json) |
| Duration | 23m18s |
| Report file | locomo-1797184888259537000.json |
| brain-eval pipeline commit | a73fb00b60ba8ff12b116454c8d00e05d62212fb (dirty=False) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_acf3d09f6900 |
| Questions | total 242, graded 242, correct 163, partial 0, incorrect 79, errored 0, abstained 0 |
| Accuracy | 67.4% (163/242) (raw 0.6735537190082644) |
| Committed answers / precision | 197 / 65.0% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per category | multi-hop 38.7% (12/31); temporal 73.1% (19/26); open-domain 35.7% (5/14); single-hop 86.0% (92/107); adversarial / unanswerable 54.7% (35/64) |
| Context recall | 71.9% (174/242) |
| Retrieval (substring, diagnostic) | R@1 0.0702, R@5 0.2149, R@10 0.2603, NDCG@5 0.5492 (63 q), NDCG@10 0.6443 (63 q), MRR 0.1381, queries 242 |
| Write latency ms (p50/p95/mean) | 0/0/0 |
| Read latency ms (p50/p95/mean, p99*) | 405/584/427, 779 |
| Memories written (attempted/stored/dedup) | 0/0/0 |
| Tokens | synthesis total 634325 (avg 2621.1777), judge total 276040, system grand total — |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 317-read-conv-42

| Field | Value |
|---|---|
| Status | complete — all questions graded, no task failures |
| Benchmark / mode | locomo / read_only |
| Scope | conv-42 (260 q) |
| Start (UTC) | 2026-12-13T18:01:28Z |
| End (UTC) | 2026-12-13T18:26:05Z (run.json) |
| Duration | 24m37s |
| Report file | locomo-1797184888259576000.json |
| brain-eval pipeline commit | a73fb00b60ba8ff12b116454c8d00e05d62212fb (dirty=False) |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_265_conv26_acf3d09f6900 |
| Questions | total 260, graded 260, correct 175, partial 0, incorrect 85, errored 0, abstained 0 |
| Accuracy | 67.3% (175/260) (raw 0.6730769230769231) |
| Committed answers / precision | 203 / 65.0% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per category | multi-hop 21.6% (8/37); temporal 80.0% (32/40); open-domain 18.2% (2/11); single-hop 81.1% (90/111); adversarial / unanswerable 70.5% (43/61) |
| Context recall | 72.3% (188/260) |
| Retrieval (substring, diagnostic) | R@1 0.1000, R@5 0.1846, R@10 0.2192, NDCG@5 0.6259 (57 q), NDCG@10 0.6956 (57 q), MRR 0.1338, queries 260 |
| Write latency ms (p50/p95/mean) | 0/0/0 |
| Read latency ms (p50/p95/mean, p99*) | 409/511/418, 662 |
| Memories written (attempted/stored/dedup) | 0/0/0 |
| Tokens | synthesis total 656759 (avg 2525.9962), judge total 286115, system grand total — |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 316-conv-42/run.HoT6JVwU

| Field | Value |
|---|---|
| Status | failed — stopped after the round-11 baseline check; no Brain build, ingest or read artifacts |
| Benchmark / mode | locomo / — |
| Scope | conv-42 (260 q) |
| Start (UTC) | 2026-12-14T03:38:53Z (input.json mtime) |
| End (UTC) | 2026-12-14T03:38:54Z (newest file mtime) |
| Duration | 1s |
| Server / brain-eval / build | — / — / — |

### 316-conv-42/run.hD1iX2w9

| Field | Value |
|---|---|
| Status | partial — ingest phase reported (all writes stored) but no read phase ran |
| Benchmark / mode | locomo / persist |
| Scope | conv-42 (260 q selected; ingest only) |
| Start (UTC) | 2026-12-14T03:44:56Z (input.json mtime) |
| End (UTC) | 2026-12-14T04:07:43Z (newest file mtime) |
| Duration | 22m46s |
| Report file | locomo-1797220367467264000.json |
| brain-eval pipeline commit | 5ff8a5861477cecd8be46e798ac98dfba5b6b1d5 (dirty=True) |
| Heads (eval / brain / sdk) | a73fb00b60ba8ff12b116454c8d00e05d62212fb / 206e90b3b95abcf6f7e0a3a6688a2b7838abb806 / eb217a6f3b98bad798fa2e1fb05952f11df0fb72 |
| Brain image | sha256:dbc607a7a15141392e7ee82a3649fb200f351c64f5d8e5eae8c33082b4d44338 |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Harness config | ingest concurrency 2, read concurrency 1, synth gpt-6.2-sol, judge gpt-6.2-sol, top_k 10, write_trace true, stage_subscribe true |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_316_5ffa23d5f3ca4218 |
| Questions | total 0, graded 0, correct 0, partial 0, incorrect 0, errored 0, abstained 0 |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 260, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar False |
| Per category | multi-hop —; temporal —; open-domain —; single-hop —; adversarial / unanswerable — |
| Write latency ms (p50/p95/mean) | 869339/869339/869339 |
| Read latency ms (p50/p95/mean, p99*) | —/—/—, — |
| Memories written (attempted/stored/dedup) | 629/629/0 |
| Ingest throughput | 0.72 memories/s (stored / write wall time) |
| Ingest phase | report locomo-1797220367467264000.json; stored 629/629; write 869339 ms; 0.72 memories/s; started 2026-12-14T03:52:47Z, finished 2026-12-14T04:07:28Z |
| Extraction tiers | pattern 652, classifier 652, llm 652, failed 0; drain stages_completed |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 316-conv-42/run.qLlJ2hkM

| Field | Value |
|---|---|
| Status | complete — ingest + read phases reported; all questions graded, no task failures |
| Benchmark / mode | locomo / read_only |
| Scope | conv-42 (260 q) |
| Start (UTC) | 2026-12-14T04:16:07Z (input.json mtime) |
| End (UTC) | 2026-12-14T04:58:02Z (newest file mtime) |
| Duration | 41m56s |
| Report file | locomo-1797222844045408000.json |
| brain-eval pipeline commit | 5ff8a5861477cecd8be46e798ac98dfba5b6b1d5 (dirty=True) |
| Heads (eval / brain / sdk) | a73fb00b60ba8ff12b116454c8d00e05d62212fb / 206e90b3b95abcf6f7e0a3a6688a2b7838abb806 / eb217a6f3b98bad798fa2e1fb05952f11df0fb72 |
| Brain image | sha256:53bd7e1018947c81bdffacb12999bafe55d97f7decf4cc5187b43624f8e09c25 |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Harness config | ingest concurrency 2, read concurrency 1, synth gpt-6.2-sol, judge gpt-6.2-sol, top_k 10, write_trace true, stage_subscribe true |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_316_38bc41449399479b |
| Questions | total 260, graded 260, correct 162, partial 0, incorrect 98, errored 0, abstained 0 |
| Accuracy | 62.3% (162/260) (raw 0.6230769230769231) |
| Committed answers / precision | 207 / 59.9% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per category | multi-hop 24.3% (9/37); temporal 72.5% (29/40); open-domain 27.3% (3/11); single-hop 74.8% (83/111); adversarial / unanswerable 62.3% (38/61) |
| Context recall | 56.2% (146/260) |
| Retrieval (substring, diagnostic) | R@1 0.1269, R@5 0.1615, R@10 0.1692, NDCG@5 0.8146 (44 q), NDCG@10 0.8542 (44 q), MRR 0.1396, queries 260 |
| Write latency ms (p50/p95/mean) | 0/0/0 |
| Read latency ms (p50/p95/mean, p99*) | 445/604/451, 751 |
| Memories written (attempted/stored/dedup) | 0/0/0 |
| Ingest phase | report locomo-1797221888550995000.json; stored 629/629; write 928183 ms; 0.68 memories/s; started 2026-12-14T04:18:08Z, finished 2026-12-14T04:33:47Z |
| Tokens | synthesis total 664275 (avg 2554.9038), judge total 283545, system grand total — |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 316-conv-42/run.puyTpdZo

| Field | Value |
|---|---|
| Status | complete — ingest + read phases reported; all questions graded, no task failures |
| Benchmark / mode | locomo / read_only |
| Scope | conv-42 (260 q) |
| Start (UTC) | 2026-12-14T07:14:23Z (input.json mtime) |
| End (UTC) | 2026-12-14T08:00:04Z (newest file mtime) |
| Duration | 45m41s |
| Report file | locomo-1797233592535220000.json |
| brain-eval pipeline commit | 5ff8a5861477cecd8be46e798ac98dfba5b6b1d5 (dirty=True) |
| Heads (eval / brain / sdk) | a73fb00b60ba8ff12b116454c8d00e05d62212fb / 206e90b3b95abcf6f7e0a3a6688a2b7838abb806 / eb217a6f3b98bad798fa2e1fb05952f11df0fb72 |
| Brain image | sha256:8ec430489f62a4662cdb121446ec1fc44fa98ea59e12c457b1916283df4e4b39 |
| Server / brain-eval / build | brain-server / 0.1.3 / debug |
| Judge | llm:openai:gpt-6.2-sol@v3 (heuristic fallbacks 0) |
| Harness config | ingest concurrency 2, read concurrency 1, synth gpt-6.2-sol, judge gpt-6.2-sol, top_k 10, write_trace true, stage_subscribe true |
| Settings | top_k 10, concurrency 1, ingest_wait ack, repeat_scope read, repetitions 1, retrieval_only False, context budget 117760 tokens |
| Namespace | eval_316_edaf6be47c864019 |
| Questions | total 260, graded 260, correct 177, partial 0, incorrect 83, errored 0, abstained 0 |
| Accuracy | 68.1% (177/260) (raw 0.6807692307692308) |
| Committed answers / precision | 208 / 66.3% |
| Ingestion / retrieval errors | 0 / 0 |
| Task completeness | failed 0, missing 0, duplicated 0, ingest-failed conversations 0, incomplete derivation 0, publication bar True |
| Per category | multi-hop 24.3% (9/37); temporal 75.0% (30/40); open-domain 27.3% (3/11); single-hop 86.5% (96/111); adversarial / unanswerable 63.9% (39/61) |
| Context recall | 75.0% (195/260) |
| Retrieval (substring, diagnostic) | R@1 0.1154, R@5 0.1769, R@10 0.2000, NDCG@5 0.7120 (52 q), NDCG@10 0.7703 (52 q), MRR 0.1421, queries 260 |
| Write latency ms (p50/p95/mean) | 0/0/0 |
| Read latency ms (p50/p95/mean, p99*) | 439/581/442, 763 |
| Memories written (attempted/stored/dedup) | 0/0/0 |
| Ingest phase | report locomo-1797232755365014000.json; stored 629/629; write 815032 ms; 0.77 memories/s; started 2026-12-14T07:19:15Z, finished 2026-12-14T07:33:01Z |
| Tokens | synthesis total 657407 (avg 2528.4885), judge total 623643, system grand total — |
| Comparability verdict | canary: debug build, ack ingest, read-scope; not cross-comparable and must not be quoted against published numbers |

### 316-conv-42/run.UAjrgUcN

| Field | Value |
|---|---|
| Status | failed — aborted at setup: input.json is empty and nothing else was written |
| Benchmark / mode | locomo / — |
| Scope | — |
| Start (UTC) | 2026-12-15T21:45:50Z (input.json mtime) |
| End (UTC) | 2026-12-15T21:45:50Z (newest file mtime) |
| Duration | 0s |
| Server / brain-eval / build | — / — / — |

### 316-conv-42/run.Oi1tU0kr

| Field | Value |
|---|---|
| Status | failed — stopped after the round-11 baseline check; no Brain build, ingest or read artifacts |
| Benchmark / mode | locomo / — |
| Scope | conv-42 (260 q) |
| Start (UTC) | 2026-12-15T21:51:44Z (input.json mtime) |
| End (UTC) | 2026-12-15T21:51:44Z (newest file mtime) |
| Duration | 1s |
| Server / brain-eval / build | — / — / — |

### 316-conv-42/run.E7lqvP35

| Field | Value |
|---|---|
| Status | failed — stopped after the round-11 baseline check; no Brain build, ingest or read artifacts |
| Benchmark / mode | locomo / — |
| Scope | conv-42 (260 q) |
| Start (UTC) | 2026-12-15T21:52:25Z (input.json mtime) |
| End (UTC) | 2026-12-15T21:52:26Z (newest file mtime) |
| Duration | 1s |
| Server / brain-eval / build | — / — / — |

### 316-conv-42/run.5pw9LAFz

| Field | Value |
|---|---|
| Status | failed — stopped after the round-11 baseline check; no Brain build, ingest or read artifacts |
| Benchmark / mode | locomo / — |
| Scope | conv-42 (260 q) |
| Start (UTC) | 2026-12-15T22:06:04Z (input.json mtime) |
| End (UTC) | 2026-12-15T22:06:04Z (newest file mtime) |
| Duration | 1s |
| Server / brain-eval / build | — / — / — |

### 316-conv-42/run.PY15hrKN

| Field | Value |
|---|---|
| Status | failed — Brain built and booted (readiness pass) but no ingest/read config or output followed |
| Benchmark / mode | locomo / — |
| Scope | conv-42 (260 q) |
| Start (UTC) | 2026-12-15T22:11:44Z (input.json mtime) |
| End (UTC) | 2026-12-15T22:19:36Z (newest file mtime) |
| Duration | 7m53s |
| Heads (eval / brain / sdk) | cbda2d1e45871c475e3ef71cf54894eec15809e1 / 28ebc4a6da75a18dc4b0c3f8c9ea912d207965eb / 3a3be99744b9e6b81c8b83586cdec2a75ef54372 |
| Brain image | sha256:1c0ef2d17cd02f4af9d4347ebe39592b940699e0308c3c9e84f00c6c3ccae07a |
| Server / brain-eval / build | — / — / — |

### 316-conv-42/run.gdOGbZ9T

| Field | Value |
|---|---|
| Status | failed — ingest started but space settlement could not confirm ingest (settlement wait exceeded 300s); no report written |
| Benchmark / mode | locomo / — |
| Scope | conv-42 (260 q) |
| Start (UTC) | 2026-12-15T22:21:15Z (input.json mtime) |
| End (UTC) | 2026-12-15T22:54:24Z (newest file mtime) |
| Duration | 33m08s |
| Heads (eval / brain / sdk) | cbda2d1e45871c475e3ef71cf54894eec15809e1 / 28ebc4a6da75a18dc4b0c3f8c9ea912d207965eb / 3a3be99744b9e6b81c8b83586cdec2a75ef54372 |
| Brain image | sha256:b08000eed6dfe984270eb88b2d583c69a0dfadb12df77b9f77c11d28fadb301e |
| Server / brain-eval / build | — / — / — |
| Harness config | ingest concurrency 2, read concurrency 1, synth gpt-6.2-sol, judge gpt-6.2-sol, top_k 10, write_trace true, stage_subscribe true |

## Appendix — run directories, sizes and files

Sizes are allocated bytes on disk (`st_blocks*512`, what `du` counts) and apparent bytes. Total: **2.4 GiB** allocated (2561204224 bytes), 2.4 GiB apparent (2560305217 bytes), 346 files.

| Directory | Files | Allocated | Apparent |
|---|---:|---:|---:|
| `216-eval-sdk-update` | 2 | 128.0 KiB | 124.4 KiB |
| `216-eval-sdk-update-ack-probe` | 6 | 84.0 KiB | 65.4 KiB |
| `265-locomo-conv26` | 2 | 60.0 KiB | 58.5 KiB |
| `265-longmemeval-01493427` | 2 | 4.0 KiB | 681 B |
| `265-round10-locomo-conv26` | 6 | 192.4 MiB | 192.4 MiB |
| `265-round11-locomo-full` | 2 | 696.0 KiB | 694.2 KiB |
| `265-round4-longmemeval-01493427-smoke` | 6 | 13.0 MiB | 13.0 MiB |
| `265-round5-locomo-conv26` | 6 | 150.2 MiB | 150.2 MiB |
| `265-round5-longmemeval-01493427` | 6 | 13.5 MiB | 13.5 MiB |
| `265-round5-longmemeval-01493427-smoke` | 6 | 13.5 MiB | 13.5 MiB |
| `265-round5-longmemeval-031748ae` | 6 | 13.6 MiB | 13.6 MiB |
| `265-round5-longmemeval-031748ae_abs` | 6 | 14.3 MiB | 14.3 MiB |
| `265-round5-longmemeval-06db6396` | 6 | 13.4 MiB | 13.4 MiB |
| `265-round5-longmemeval-07741c44` | 6 | 14.1 MiB | 14.1 MiB |
| `265-round5-longmemeval-07741c45` | 6 | 14.5 MiB | 14.5 MiB |
| `265-round5-longmemeval-08e075c7` | 6 | 13.4 MiB | 13.4 MiB |
| `265-round6-locomo-conv26` | 6 | 163.8 MiB | 163.8 MiB |
| `265-round6-longmemeval-01493427` | 6 | 17.5 MiB | 17.5 MiB |
| `265-round6-longmemeval-031748ae` | 2 | 4.0 KiB | 961 B |
| `265-round7-locomo-conv26` | 6 | 162.4 MiB | 162.4 MiB |
| `265-round7-longmemeval-01493427` | 6 | 18.1 MiB | 18.1 MiB |
| `265-round7-longmemeval-031748ae` | 6 | 17.7 MiB | 17.7 MiB |
| `265-round7-longmemeval-031748ae_abs` | 6 | 804.0 KiB | 788.9 KiB |
| `265-round8-locomo-conv26` | 6 | 186.3 MiB | 186.3 MiB |
| `265-round8-longmemeval-01493427` | 2 | 4.0 KiB | 681 B |
| `265-round9-locomo-conv26` | 6 | 192.6 MiB | 192.6 MiB |
| `316-conv-42` | 184 | 279.9 MiB | 279.3 MiB |
| `317-read-conv-26` | 6 | 151.7 MiB | 151.7 MiB |
| `317-read-conv-30` | 6 | 74.1 MiB | 74.0 MiB |
| `317-read-conv-41` | 6 | 200.3 MiB | 200.3 MiB |
| `317-read-conv-42` | 6 | 257.4 MiB | 257.3 MiB |
| `317-read-conv-43` | 6 | 253.1 MiB | 253.1 MiB |

### `216-eval-sdk-update/` — 128.0 KiB

| File | Bytes |
|---|---:|
| `locomo-1797018827648746000-01a266ab-3ba1-7b60-b6c0-e31b898bd066.progress.jsonl` | 124051 |
| `locomo-1797018827648746000.partial.jsonl` | 3350 |

### `216-eval-sdk-update-ack-probe/` — 84.0 KiB

| File | Bytes |
|---|---:|
| `locomo-1797018873184254000-01a266ab-ed78-79f1-b5aa-bf756cfb7ad0.progress.jsonl` | 2242 |
| `locomo-1797018873184254000.html` | 37335 |
| `locomo-1797018873184254000.json` | 12539 |
| `locomo-1797018873184254000.partial.jsonl` | 658 |
| `locomo-1797018873184254000.run.json` | 8751 |
| `locomo-1797018873184254000.txt` | 5481 |

### `265-locomo-conv26/` — 60.0 KiB

| File | Bytes |
|---|---:|
| `locomo-1797131375345781000-01a26d60-930f-72e0-8fed-c68d1c3c628d.progress.jsonl` | 59854 |
| `locomo-1797131375345781000.partial.jsonl` | 0 |

### `265-longmemeval-01493427/` — 4.0 KiB

| File | Bytes |
|---|---:|
| `longmemeval-s-1797131783801080000-01a26d66-ce98-77b1-9e03-14aac9887079.progress.jsonl` | 681 |
| `longmemeval-s-1797131783801080000.partial.jsonl` | 0 |

### `265-round10-locomo-conv26/` — 192.4 MiB

| File | Bytes |
|---|---:|
| `locomo-1797173400152084000-01a26fe1-d279-74f3-90cd-19f66717b5bd.progress.jsonl` | 27360608 |
| `locomo-1797173400152084000.html` | 92521260 |
| `locomo-1797173400152084000.json` | 691959 |
| `locomo-1797173400152084000.partial.jsonl` | 612392 |
| `locomo-1797173400152084000.run.json` | 80534417 |
| `locomo-1797173400152084000.txt` | 7078 |

### `265-round11-locomo-full/` — 696.0 KiB

| File | Bytes |
|---|---:|
| `locomo-1797178675505013000-01a27032-514c-7303-8cbf-12b63b9ecbe9.progress.jsonl` | 710867 |
| `locomo-1797178675505013000.partial.jsonl` | 0 |

### `265-round4-longmemeval-01493427-smoke/` — 13.0 MiB

| File | Bytes |
|---|---:|
| `longmemeval-s-1797132720397455000-01a26d75-1925-7232-8fe6-d66cdfcbf212.progress.jsonl` | 2305 |
| `longmemeval-s-1797132720397455000.html` | 7282496 |
| `longmemeval-s-1797132720397455000.json` | 12983 |
| `longmemeval-s-1797132720397455000.partial.jsonl` | 718 |
| `longmemeval-s-1797132720397455000.run.json` | 6321210 |
| `longmemeval-s-1797132720397455000.txt` | 5834 |

### `265-round5-locomo-conv26/` — 150.2 MiB

| File | Bytes |
|---|---:|
| `locomo-1797134848761859000-01a26d95-9313-7d82-aab9-6fe021cc1b5e.progress.jsonl` | 21793885 |
| `locomo-1797134848761859000.html` | 71998836 |
| `locomo-1797134848761859000.json` | 637456 |
| `locomo-1797134848761859000.partial.jsonl` | 557881 |
| `locomo-1797134848761859000.run.json` | 62504972 |
| `locomo-1797134848761859000.txt` | 7073 |

### `265-round5-longmemeval-01493427/` — 13.5 MiB

| File | Bytes |
|---|---:|
| `longmemeval-s-1797136479655256000-01a26dae-75d4-7041-a0c5-98587b72c8c7.progress.jsonl` | 89826 |
| `longmemeval-s-1797136479655256000.html` | 7503841 |
| `longmemeval-s-1797136479655256000.json` | 18615 |
| `longmemeval-s-1797136479655256000.partial.jsonl` | 4678 |
| `longmemeval-s-1797136479655256000.run.json` | 6510113 |
| `longmemeval-s-1797136479655256000.txt` | 6190 |

### `265-round5-longmemeval-01493427-smoke/` — 13.5 MiB

| File | Bytes |
|---|---:|
| `longmemeval-s-1797134194677444000-01a26d8b-9815-7e41-9652-e07d65e03cec.progress.jsonl` | 89816 |
| `longmemeval-s-1797134194677444000.html` | 7504308 |
| `longmemeval-s-1797134194677444000.json` | 18634 |
| `longmemeval-s-1797134194677444000.partial.jsonl` | 4700 |
| `longmemeval-s-1797134194677444000.run.json` | 6510554 |
| `longmemeval-s-1797134194677444000.txt` | 6189 |

### `265-round5-longmemeval-031748ae/` — 13.6 MiB

| File | Bytes |
|---|---:|
| `longmemeval-s-1797137128457804000-01a26db8-5c3c-73b1-b756-14b3bb90d824.progress.jsonl` | 87918 |
| `longmemeval-s-1797137128457804000.html` | 7594791 |
| `longmemeval-s-1797137128457804000.json` | 18022 |
| `longmemeval-s-1797137128457804000.partial.jsonl` | 4077 |
| `longmemeval-s-1797137128457804000.run.json` | 6586442 |
| `longmemeval-s-1797137128457804000.txt` | 6090 |

### `265-round5-longmemeval-031748ae_abs/` — 14.3 MiB

| File | Bytes |
|---|---:|
| `longmemeval-s-1797137758623866000-01a26dc1-f9ca-7243-8a55-98139d6b0548.progress.jsonl` | 87661 |
| `longmemeval-s-1797137758623866000.html` | 7965588 |
| `longmemeval-s-1797137758623866000.json` | 17758 |
| `longmemeval-s-1797137758623866000.partial.jsonl` | 3840 |
| `longmemeval-s-1797137758623866000.run.json` | 6911161 |
| `longmemeval-s-1797137758623866000.txt` | 6072 |

### `265-round5-longmemeval-06db6396/` — 13.4 MiB

| File | Bytes |
|---|---:|
| `longmemeval-s-1797138397954628000-01a26dcb-bb28-7d23-819e-16b940f38333.progress.jsonl` | 87509 |
| `longmemeval-s-1797138397954628000.html` | 7434213 |
| `longmemeval-s-1797138397954628000.json` | 17735 |
| `longmemeval-s-1797138397954628000.partial.jsonl` | 3678 |
| `longmemeval-s-1797138397954628000.run.json` | 6449236 |
| `longmemeval-s-1797138397954628000.txt` | 6190 |

### `265-round5-longmemeval-07741c44/` — 14.1 MiB

| File | Bytes |
|---|---:|
| `longmemeval-s-1797139109528631000-01a26dd6-96bf-7603-a353-a4ccec2da91b.progress.jsonl` | 87335 |
| `longmemeval-s-1797139109528631000.html` | 7856522 |
| `longmemeval-s-1797139109528631000.json` | 16888 |
| `longmemeval-s-1797139109528631000.partial.jsonl` | 2951 |
| `longmemeval-s-1797139109528631000.run.json` | 6817660 |
| `longmemeval-s-1797139109528631000.txt` | 6190 |

### `265-round5-longmemeval-07741c45/` — 14.5 MiB

| File | Bytes |
|---|---:|
| `longmemeval-s-1797139867177374000-01a26de2-2662-7140-9e6e-a297b792fbde.progress.jsonl` | 87014 |
| `longmemeval-s-1797139867177374000.html` | 8065970 |
| `longmemeval-s-1797139867177374000.json` | 16733 |
| `longmemeval-s-1797139867177374000.partial.jsonl` | 2789 |
| `longmemeval-s-1797139867177374000.run.json` | 7000340 |
| `longmemeval-s-1797139867177374000.txt` | 6089 |

### `265-round5-longmemeval-08e075c7/` — 13.4 MiB

| File | Bytes |
|---|---:|
| `longmemeval-s-1797140566575874000-01a26dec-d25a-7c62-9caf-227bab593824.progress.jsonl` | 87360 |
| `longmemeval-s-1797140566575874000.html` | 7451399 |
| `longmemeval-s-1797140566575874000.json` | 17885 |
| `longmemeval-s-1797140566575874000.partial.jsonl` | 3948 |
| `longmemeval-s-1797140566575874000.run.json` | 6462313 |
| `longmemeval-s-1797140566575874000.txt` | 6190 |

### `265-round6-locomo-conv26/` — 163.8 MiB

| File | Bytes |
|---|---:|
| `locomo-1797142042911870000-01a26e03-5954-7433-b93c-3c47361433b7.progress.jsonl` | 22447350 |
| `locomo-1797142042911870000.html` | 79142514 |
| `locomo-1797142042911870000.json` | 654392 |
| `locomo-1797142042911870000.partial.jsonl` | 574796 |
| `locomo-1797142042911870000.run.json` | 68885008 |
| `locomo-1797142042911870000.txt` | 7072 |

### `265-round6-longmemeval-01493427/` — 17.5 MiB

| File | Bytes |
|---|---:|
| `longmemeval-s-1797143805946258000-01a26e1e-4025-7d81-adb4-368a575659ff.progress.jsonl` | 90320 |
| `longmemeval-s-1797143805946258000.html` | 9750109 |
| `longmemeval-s-1797143805946258000.json` | 17970 |
| `longmemeval-s-1797143805946258000.partial.jsonl` | 3977 |
| `longmemeval-s-1797143805946258000.run.json` | 8491351 |
| `longmemeval-s-1797143805946258000.txt` | 6188 |

### `265-round6-longmemeval-031748ae/` — 4.0 KiB

| File | Bytes |
|---|---:|
| `longmemeval-s-1797144545372403000-01a26e29-889f-7b51-99b5-86270961eb4b.progress.jsonl` | 961 |
| `longmemeval-s-1797144545372403000.partial.jsonl` | 0 |

### `265-round7-locomo-conv26/` — 162.4 MiB

| File | Bytes |
|---|---:|
| `locomo-1797148071338764000-01a26e5f-55e0-7c92-a955-bf66f03bee7a.progress.jsonl` | 22055902 |
| `locomo-1797148071338764000.html` | 78626086 |
| `locomo-1797148071338764000.json` | 662052 |
| `locomo-1797148071338764000.partial.jsonl` | 582487 |
| `locomo-1797148071338764000.run.json` | 68381798 |
| `locomo-1797148071338764000.txt` | 7072 |

### `265-round7-longmemeval-01493427/` — 18.1 MiB

| File | Bytes |
|---|---:|
| `longmemeval-s-1797149680872123000-01a26e77-e508-7003-ad33-7e76f9ac88ad.progress.jsonl` | 90875 |
| `longmemeval-s-1797149680872123000.html` | 10049397 |
| `longmemeval-s-1797149680872123000.json` | 18268 |
| `longmemeval-s-1797149680872123000.partial.jsonl` | 4203 |
| `longmemeval-s-1797149680872123000.run.json` | 8764375 |
| `longmemeval-s-1797149680872123000.txt` | 6188 |

### `265-round7-longmemeval-031748ae/` — 17.7 MiB

| File | Bytes |
|---|---:|
| `longmemeval-s-1797150381628295000-01a26e82-9658-7fb3-a062-708ea611c665.progress.jsonl` | 89178 |
| `longmemeval-s-1797150381628295000.html` | 9849825 |
| `longmemeval-s-1797150381628295000.json` | 18085 |
| `longmemeval-s-1797150381628295000.partial.jsonl` | 4144 |
| `longmemeval-s-1797150381628295000.run.json` | 8575241 |
| `longmemeval-s-1797150381628295000.txt` | 6088 |

### `265-round7-longmemeval-031748ae_abs/` — 804.0 KiB

| File | Bytes |
|---|---:|
| `longmemeval-s-1797151058948798000-01a26e8c-ec24-7a31-8463-617937e9e081.progress.jsonl` | 2369 |
| `longmemeval-s-1797151058948798000.html` | 434205 |
| `longmemeval-s-1797151058948798000.json` | 9192 |
| `longmemeval-s-1797151058948798000.partial.jsonl` | 795 |
| `longmemeval-s-1797151058948798000.run.json` | 355175 |
| `longmemeval-s-1797151058948798000.txt` | 6086 |

### `265-round8-locomo-conv26/` — 186.3 MiB

| File | Bytes |
|---|---:|
| `locomo-1797163877688244000-01a26f50-855b-7d70-afa9-a92c71cc6425.progress.jsonl` | 25942897 |
| `locomo-1797163877688244000.html` | 89824734 |
| `locomo-1797163877688244000.json` | 690372 |
| `locomo-1797163877688244000.partial.jsonl` | 610707 |
| `locomo-1797163877688244000.run.json` | 78243230 |
| `locomo-1797163877688244000.txt` | 7074 |

### `265-round8-longmemeval-01493427/` — 4.0 KiB

| File | Bytes |
|---|---:|
| `longmemeval-s-1797165612699830000-01a26f6a-feb8-7961-8642-c13232afd98a.progress.jsonl` | 681 |
| `longmemeval-s-1797165612699830000.partial.jsonl` | 0 |

### `265-round9-locomo-conv26/` — 192.6 MiB

| File | Bytes |
|---|---:|
| `locomo-1797166464717031000-01a26f77-fee7-7750-8eeb-881757fa1252.progress.jsonl` | 27544364 |
| `locomo-1797166464717031000.html` | 92535784 |
| `locomo-1797166464717031000.json` | 686407 |
| `locomo-1797166464717031000.partial.jsonl` | 606814 |
| `locomo-1797166464717031000.run.json` | 80605972 |
| `locomo-1797166464717031000.txt` | 7075 |

### `316-conv-42/` — 279.9 MiB

| File | Bytes |
|---|---:|
| `run.5pw9LAFz/baseline-check.log` | 806 |
| `run.5pw9LAFz/input.json` | 172 |
| `run.E7lqvP35/baseline-check.log` | 806 |
| `run.E7lqvP35/input.json` | 172 |
| `run.HoT6JVwU/baseline-check.log` | 806 |
| `run.HoT6JVwU/compose-config.log` | 61 |
| `run.HoT6JVwU/input.json` | 172 |
| `run.Oi1tU0kr/baseline-check.log` | 806 |
| `run.Oi1tU0kr/input.json` | 172 |
| `run.PY15hrKN/baseline-check.log` | 806 |
| `run.PY15hrKN/brain-boot.log` | 14556 |
| `run.PY15hrKN/brain-ready.txt` | 273 |
| `run.PY15hrKN/brain-remove.log` | 263 |
| `run.PY15hrKN/brain-shutdown.log` | 7957 |
| `run.PY15hrKN/brain-source.sha256` | 65 |
| `run.PY15hrKN/brain-stop.log` | 215 |
| `run.PY15hrKN/brain-volume.log` | 140 |
| `run.PY15hrKN/brain.head` | 41 |
| `run.PY15hrKN/compose-config.log` | 61 |
| `run.PY15hrKN/eval-build.log` | 5967 |
| `run.PY15hrKN/eval-source.sha256` | 65 |
| `run.PY15hrKN/eval.head` | 41 |
| `run.PY15hrKN/eval.path` | 130 |
| `run.PY15hrKN/eval.sha256` | 196 |
| `run.PY15hrKN/image.id` | 72 |
| `run.PY15hrKN/input.json` | 172 |
| `run.PY15hrKN/native-stop.log` | 600 |
| `run.PY15hrKN/native-up.log` | 233 |
| `run.PY15hrKN/native-up.pid` | 6 |
| `run.PY15hrKN/sdk-source.sha256` | 65 |
| `run.PY15hrKN/sdk.head` | 41 |
| `run.UAjrgUcN/input.json` | 0 |
| `run.gdOGbZ9T/baseline-check.log` | 806 |
| `run.gdOGbZ9T/brain-boot.log` | 14313 |
| `run.gdOGbZ9T/brain-ready.txt` | 273 |
| `run.gdOGbZ9T/brain-remove.log` | 263 |
| `run.gdOGbZ9T/brain-shutdown.log` | 7221 |
| `run.gdOGbZ9T/brain-source.sha256` | 65 |
| `run.gdOGbZ9T/brain-stop.log` | 215 |
| `run.gdOGbZ9T/brain-volume.log` | 140 |
| `run.gdOGbZ9T/brain.head` | 41 |
| `run.gdOGbZ9T/compose-config.log` | 61 |
| `run.gdOGbZ9T/eval-build.log` | 5967 |
| `run.gdOGbZ9T/eval-source.sha256` | 65 |
| `run.gdOGbZ9T/eval.head` | 41 |
| `run.gdOGbZ9T/eval.path` | 130 |
| `run.gdOGbZ9T/eval.sha256` | 196 |
| `run.gdOGbZ9T/image.id` | 72 |
| `run.gdOGbZ9T/ingest.log` | 100343 |
| `run.gdOGbZ9T/ingest.toml` | 655 |
| `run.gdOGbZ9T/input.json` | 172 |
| `run.gdOGbZ9T/native-stop.log` | 600 |
| `run.gdOGbZ9T/native-up.log` | 233 |
| `run.gdOGbZ9T/native-up.pid` | 6 |
| `run.gdOGbZ9T/read.toml` | 630 |
| `run.gdOGbZ9T/sdk-source.sha256` | 65 |
| `run.gdOGbZ9T/sdk.head` | 41 |
| `run.gdOGbZ9T/validate-ingest.log` | 1711 |
| `run.gdOGbZ9T/validate-read.log` | 1689 |
| `run.gdOGbZ9T/ingest/locomo-1797373413072952000-01a27bcd-c740-7da3-9e7d-8752dda6d21b.progress.jsonl` | 78214 |
| `run.gdOGbZ9T/ingest/locomo-1797373413072952000.partial.jsonl` | 0 |
| `run.hD1iX2w9/.brn0-pub-lock-spaces.json` | 0 |
| `run.hD1iX2w9/baseline-check.log` | 806 |
| `run.hD1iX2w9/brain-boot.log` | 14039 |
| `run.hD1iX2w9/brain-ready.txt` | 273 |
| `run.hD1iX2w9/brain-remove.log` | 263 |
| `run.hD1iX2w9/brain-shutdown.log` | 6450 |
| `run.hD1iX2w9/brain-source.sha256` | 65 |
| `run.hD1iX2w9/brain-stop.log` | 215 |
| `run.hD1iX2w9/brain-volume.log` | 140 |
| `run.hD1iX2w9/brain.head` | 41 |
| `run.hD1iX2w9/compose-config.log` | 61 |
| `run.hD1iX2w9/eval-build.log` | 5967 |
| `run.hD1iX2w9/eval-source.sha256` | 65 |
| `run.hD1iX2w9/eval.head` | 41 |
| `run.hD1iX2w9/eval.path` | 130 |
| `run.hD1iX2w9/eval.sha256` | 196 |
| `run.hD1iX2w9/image.id` | 72 |
| `run.hD1iX2w9/ingest.log` | 245400 |
| `run.hD1iX2w9/ingest.toml` | 655 |
| `run.hD1iX2w9/input.json` | 172 |
| `run.hD1iX2w9/native-stop.log` | 602 |
| `run.hD1iX2w9/native-up.log` | 233 |
| `run.hD1iX2w9/native-up.pid` | 6 |
| `run.hD1iX2w9/read.toml` | 630 |
| `run.hD1iX2w9/sdk-source.sha256` | 65 |
| `run.hD1iX2w9/sdk.head` | 41 |
| `run.hD1iX2w9/spaces.json` | 1020 |
| `run.hD1iX2w9/validate-ingest.log` | 1711 |
| `run.hD1iX2w9/validate-read.log` | 1689 |
| `run.hD1iX2w9/ingest/locomo-1797220367467264000-01a272ae-7cc0-7bd3-a4dd-d57dcd78df47.progress.jsonl` | 153286 |
| `run.hD1iX2w9/ingest/locomo-1797220367467264000.html` | 21498060 |
| `run.hD1iX2w9/ingest/locomo-1797220367467264000.json` | 8490 |
| `run.hD1iX2w9/ingest/locomo-1797220367467264000.partial.jsonl` | 0 |
| `run.hD1iX2w9/ingest/locomo-1797220367467264000.run.json` | 18778152 |
| `run.hD1iX2w9/ingest/locomo-1797220367467264000.txt` | 5095 |
| `run.puyTpdZo/.brn0-pub-lock-spaces.json` | 0 |
| `run.puyTpdZo/baseline-check.log` | 806 |
| `run.puyTpdZo/brain-boot.log` | 14039 |
| `run.puyTpdZo/brain-ready.txt` | 273 |
| `run.puyTpdZo/brain-remove.log` | 263 |
| `run.puyTpdZo/brain-shutdown.log` | 7256 |
| `run.puyTpdZo/brain-source.sha256` | 65 |
| `run.puyTpdZo/brain-stop.log` | 215 |
| `run.puyTpdZo/brain-volume.log` | 140 |
| `run.puyTpdZo/brain.head` | 41 |
| `run.puyTpdZo/comparison.md` | 6771 |
| `run.puyTpdZo/compose-config.log` | 61 |
| `run.puyTpdZo/eval-build.log` | 5967 |
| `run.puyTpdZo/eval-source.sha256` | 65 |
| `run.puyTpdZo/eval.head` | 41 |
| `run.puyTpdZo/eval.path` | 130 |
| `run.puyTpdZo/eval.sha256` | 196 |
| `run.puyTpdZo/image.id` | 72 |
| `run.puyTpdZo/ingest.log` | 245378 |
| `run.puyTpdZo/ingest.toml` | 655 |
| `run.puyTpdZo/input.json` | 172 |
| `run.puyTpdZo/native-stop.log` | 600 |
| `run.puyTpdZo/native-up.log` | 233 |
| `run.puyTpdZo/native-up.pid` | 6 |
| `run.puyTpdZo/read.log` | 333189 |
| `run.puyTpdZo/read.toml` | 630 |
| `run.puyTpdZo/sdk-source.sha256` | 65 |
| `run.puyTpdZo/sdk.head` | 41 |
| `run.puyTpdZo/settlement.jsonl` | 564 |
| `run.puyTpdZo/spaces.json` | 1020 |
| `run.puyTpdZo/validate-ingest.log` | 1711 |
| `run.puyTpdZo/validate-read.log` | 1689 |
| `run.puyTpdZo/ingest/locomo-1797232755365014000-01a2736b-82e5-7451-adad-758059c3efd3.progress.jsonl` | 153286 |
| `run.puyTpdZo/ingest/locomo-1797232755365014000.html` | 21511213 |
| `run.puyTpdZo/ingest/locomo-1797232755365014000.json` | 8490 |
| `run.puyTpdZo/ingest/locomo-1797232755365014000.partial.jsonl` | 0 |
| `run.puyTpdZo/ingest/locomo-1797232755365014000.run.json` | 18790458 |
| `run.puyTpdZo/ingest/locomo-1797232755365014000.txt` | 5095 |
| `run.puyTpdZo/read/locomo-1797233592535220000-01a27378-4914-7d00-9a57-b6da3cee9304.progress.jsonl` | 18959219 |
| `run.puyTpdZo/read/locomo-1797233592535220000.html` | 37756531 |
| `run.puyTpdZo/read/locomo-1797233592535220000.json` | 842818 |
| `run.puyTpdZo/read/locomo-1797233592535220000.partial.jsonl` | 745442 |
| `run.puyTpdZo/read/locomo-1797233592535220000.run.json` | 30129364 |
| `run.puyTpdZo/read/locomo-1797233592535220000.txt` | 6812 |
| `run.qLlJ2hkM/.brn0-pub-lock-spaces.json` | 0 |
| `run.qLlJ2hkM/baseline-check.log` | 806 |
| `run.qLlJ2hkM/brain-boot.log` | 14039 |
| `run.qLlJ2hkM/brain-ready.txt` | 273 |
| `run.qLlJ2hkM/brain-remove.log` | 263 |
| `run.qLlJ2hkM/brain-shutdown.log` | 7254 |
| `run.qLlJ2hkM/brain-source.sha256` | 65 |
| `run.qLlJ2hkM/brain-stop.log` | 215 |
| `run.qLlJ2hkM/brain-volume.log` | 140 |
| `run.qLlJ2hkM/brain.head` | 41 |
| `run.qLlJ2hkM/comparison.md` | 6775 |
| `run.qLlJ2hkM/compose-config.log` | 61 |
| `run.qLlJ2hkM/eval-build.log` | 5967 |
| `run.qLlJ2hkM/eval-source.sha256` | 65 |
| `run.qLlJ2hkM/eval.head` | 41 |
| `run.qLlJ2hkM/eval.path` | 130 |
| `run.qLlJ2hkM/eval.sha256` | 196 |
| `run.qLlJ2hkM/image.id` | 72 |
| `run.qLlJ2hkM/ingest.log` | 245344 |
| `run.qLlJ2hkM/ingest.toml` | 655 |
| `run.qLlJ2hkM/input.json` | 172 |
| `run.qLlJ2hkM/native-stop.log` | 592 |
| `run.qLlJ2hkM/native-up.log` | 233 |
| `run.qLlJ2hkM/native-up.pid` | 6 |
| `run.qLlJ2hkM/read.log` | 333142 |
| `run.qLlJ2hkM/read.toml` | 630 |
| `run.qLlJ2hkM/sdk-source.sha256` | 65 |
| `run.qLlJ2hkM/sdk.head` | 41 |
| `run.qLlJ2hkM/settlement.jsonl` | 564 |
| `run.qLlJ2hkM/spaces.json` | 1020 |
| `run.qLlJ2hkM/validate-ingest.log` | 1711 |
| `run.qLlJ2hkM/validate-read.log` | 1689 |
| `run.qLlJ2hkM/ingest/locomo-1797221888550995000-01a272c5-b27e-71d0-9ecb-79f613a58266.progress.jsonl` | 153286 |
| `run.qLlJ2hkM/ingest/locomo-1797221888550995000.html` | 21401840 |
| `run.qLlJ2hkM/ingest/locomo-1797221888550995000.json` | 8490 |
| `run.qLlJ2hkM/ingest/locomo-1797221888550995000.partial.jsonl` | 0 |
| `run.qLlJ2hkM/ingest/locomo-1797221888550995000.run.json` | 18684826 |
| `run.qLlJ2hkM/ingest/locomo-1797221888550995000.txt` | 5095 |
| `run.qLlJ2hkM/read/locomo-1797222844045408000-01a272d4-46e3-7362-9900-33fe87a8e64b.progress.jsonl` | 17973642 |
| `run.qLlJ2hkM/read/locomo-1797222844045408000.html` | 34469145 |
| `run.qLlJ2hkM/read/locomo-1797222844045408000.json` | 824938 |
| `run.qLlJ2hkM/read/locomo-1797222844045408000.partial.jsonl` | 727562 |
| `run.qLlJ2hkM/read/locomo-1797222844045408000.run.json` | 27513486 |
| `run.qLlJ2hkM/read/locomo-1797222844045408000.txt` | 6811 |

### `317-read-conv-26/` — 151.7 MiB

| File | Bytes |
|---|---:|
| `locomo-1797183573654095000-01a2707d-0eb6-7f60-8d27-780e0ad32d39.progress.jsonl` | 27257161 |
| `locomo-1797183573654095000.html` | 69985458 |
| `locomo-1797183573654095000.json` | 687833 |
| `locomo-1797183573654095000.partial.jsonl` | 608362 |
| `locomo-1797183573654095000.run.json` | 60550777 |
| `locomo-1797183573654095000.txt` | 7134 |

### `317-read-conv-30/` — 74.1 MiB

| File | Bytes |
|---|---:|
| `locomo-1797183707732296000-01a2707f-1af2-7c60-97b4-d16bd31eae57.progress.jsonl` | 13447135 |
| `locomo-1797183707732296000.html` | 34130446 |
| `locomo-1797183707732296000.json` | 362375 |
| `locomo-1797183707732296000.partial.jsonl` | 311504 |
| `locomo-1797183707732296000.run.json` | 29383796 |
| `locomo-1797183707732296000.txt` | 6985 |

### `317-read-conv-41/` — 200.3 MiB

| File | Bytes |
|---|---:|
| `locomo-1797183707745555000-01a2707f-1b00-7db2-94bc-0eb40fbb5d97.progress.jsonl` | 33851857 |
| `locomo-1797183707745555000.html` | 93230571 |
| `locomo-1797183707745555000.json` | 642758 |
| `locomo-1797183707745555000.partial.jsonl` | 564951 |
| `locomo-1797183707745555000.run.json` | 81748478 |
| `locomo-1797183707745555000.txt` | 7132 |

### `317-read-conv-42/` — 257.4 MiB

| File | Bytes |
|---|---:|
| `locomo-1797184888259576000-01a27091-1df8-7023-9387-fafd7dd29a13.progress.jsonl` | 43659467 |
| `locomo-1797184888259576000.html` | 119808834 |
| `locomo-1797184888259576000.json` | 833128 |
| `locomo-1797184888259576000.partial.jsonl` | 735438 |
| `locomo-1797184888259576000.run.json` | 104803905 |
| `locomo-1797184888259576000.txt` | 7142 |

### `317-read-conv-43/` — 253.1 MiB

| File | Bytes |
|---|---:|
| `locomo-1797184888259537000-01a27091-1df8-7451-8fff-0880b1abd77d.progress.jsonl` | 42939006 |
| `locomo-1797184888259537000.html` | 117779048 |
| `locomo-1797184888259537000.json` | 835657 |
| `locomo-1797184888259537000.partial.jsonl` | 743203 |
| `locomo-1797184888259537000.run.json` | 103124367 |
| `locomo-1797184888259537000.txt` | 7144 |
