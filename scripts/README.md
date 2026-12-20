# scripts

Helpers for getting benchmark data onto disk in the shape the loaders read.
None of them talk to a Brain server.

## Which script do I need?

| You want to | Run |
|---|---|
| Put LoCoMo and LongMemEval-S under the datasets directory, and see what DMR and BEAM still need | `scripts/fetch-datasets.sh` |
| Turn a BEAM-100K parquet release into `beam/beam-100K.jsonl` | `python3 -I scripts/convert-beam.py` |
| Check the BEAM converter after changing it | `python3 -I scripts/test_convert_beam.py` |

## Quick start: LoCoMo data

```bash
export BRAIN_EVAL_DATA_DIR="$HOME/brain-eval-datasets"
./scripts/fetch-datasets.sh
```

This writes `$BRAIN_EVAL_DATA_DIR/locomo/locomo10.json` and prints its
size and SHA-256. The script has no per-dataset option. It also tries to
download LongMemEval-S, a file of several hundred MB, and prints manual-step
notices for DMR and BEAM. Those notices do not stop the LoCoMo run. Then run
the benchmark as in the main README's
[Run LoCoMo or LongMemEval-S](../README.md#run-locomo-or-longmemeval-s).

## `fetch-datasets.sh`

Creates the dataset directory layout and fetches the datasets it can reach
without interaction.

### Usage

```bash
BRAIN_EVAL_DATA_DIR=/path/to/datasets scripts/fetch-datasets.sh
```

The script reads no arguments or flags. It reads one environment variable.

The datasets directory resolves the way every `brain-eval` entry point
resolves it:

1. `BRAIN_EVAL_DATA_DIR` (the `data.dir` setting), when set. An empty value is
   refused, as `brain-eval` refuses it.
2. Otherwise `$HOME/brain-eval-datasets`, provided `HOME` is an absolute path.
3. Otherwise the script exits 1. A `brain-eval` run in the same situation
   reports `data.dir is required when HOME is unavailable`.

The first line of output names the directory it chose and why, either
`(from BRAIN_EVAL_DATA_DIR)` or `(default; BRAIN_EVAL_DATA_DIR unset)`.
Compare it with the line a run prints.

### Layout produced

The script always creates all four subdirectories:

```
$DIR/locomo/locomo10.json        fetched
$DIR/longmemeval/longmemeval_s.json  fetched (falls back to manual)
$DIR/dmr/dmr.jsonl               manual, one-time conversion
$DIR/beam/beam-100K.jsonl        manual, via convert-beam.py
```

| Dataset | Source | What the script does |
|---|---|---|
| LoCoMo | `snap-research/locomo`, raw `data/locomo10.json` on `main` | Downloads it with `curl` |
| LongMemEval-S | HuggingFace `xiaowu0162/longmemeval-cleaned`, file `longmemeval_s_cleaned.json` | Downloads it and saves it as `longmemeval_s.json`. If the download fails, it prints the source and target path |
| DMR | MemGPT augmented MSC data (`letta-ai/letta`) | Never downloads. Prints the source and target path |
| BEAM-100K | parquet release | Never downloads. Prints the `convert-beam.py` command to run |

The script leaves a non-empty file at a target path alone: it reports
`kept existing` and does not download it again. A zero-byte file is
downloaded again. Downloads use `curl -fsSL`, which follows redirects and
fails on HTTP errors. Each one goes to `<dest>.tmp`, which is renamed into
place on success and deleted on failure. Re-running the script is safe.

**DMR needs a one-time manual step.** It is not published in the loader's
shape. Get the raw MemGPT MSC/DMR data and convert each conversation and
question into one JSON object per line:

```
{id, question, answer, conversation_id,
 sessions: [{session_id, turns: [{role, content}]}]}
```

No script in this repo does that conversion. The full format is in the main
README's [DMR section](../README.md#dmr--dmrdmrjsonl).

**BEAM cannot be fetched.** It ships as parquet, and the script does not say
where to obtain it. Download it yourself and run `convert-beam.py` (below).

### Integrity checks

There is no checksum verification. No upstream publishes a checksum, and the
LoCoMo URL tracks `main`, so its bytes can change between fetches. For each
file it keeps or writes, the script prints:

```
      size_bytes <n>
      sha256     <lowercase hex>
```

These are the same values a run report publishes as
`meta.dataset_bundles[].{size_bytes,sha256}`, so you can check that a run read
the bytes you fetched. The crate does the enforcing. It hashes every dataset
file it loads, and it refuses a read-only run over a space whose corpus hash
changed. `BRAIN_EVAL_ALLOW_UNVERIFIED_SPACES` does not waive that refusal.
SHA-256 uses `shasum -a 256` or `sha256sum`. If neither is on `PATH`, the
script prints `unavailable` and carries on.

### Exit status

- `0` when the script finishes, **even if datasets are still missing**. The
  final lines say either `all datasets present under <dir>` or
  `some datasets need a manual download`. Check that message, not the exit
  code.
- `1` when no datasets directory can be resolved (see above).
- Non-zero from `set -euo pipefail` when a command outside the download
  fallback fails, such as `mkdir -p` or the rename into place. A failed `curl`
  is not an error. The script falls back to the manual notice.

### Requirements

bash (the shebang is `#!/usr/bin/env bash`; it runs on macOS bash 3.2),
`curl`, `awk`, `wc`, and `shasum` or `sha256sum`.

## `convert-beam.py`

Converts a BEAM-100K parquet release into the JSONL that
`BeamBenchmark` loads (`src/bench/datasets/beam.rs`). The Rust loader reads
only this JSONL and never reads parquet.

### Usage

```bash
python3 -I scripts/convert-beam.py SOURCE.parquet \
  "$BRAIN_EVAL_DATA_DIR/beam/beam-100K.jsonl"
```

There are two positional arguments: `input`, the parquet file, and `output`,
the JSONL destination. There are no other options. The file is not
executable, so invoke it through `python3`. The output's parent directory must
already exist. `fetch-datasets.sh` creates `beam/`.

### What it does

For each parquet row (one conversation), the script:

- validates the row and refuses it with a `ValueError` naming the
  conversation, session, turn, category or question index. The checks are
  that `conversation_id` is present, `chat` is a list of sessions, each turn
  has string `role` and `content`, any `time_anchor` is a string or null, and
  `probing_questions` (a Python repr in the release, parsed with
  `ast.literal_eval`) is a dict of category to a list of entries, each with a
  string `question`. Error messages never contain turn or question text.
- writes `conversation_id` as a string and refuses a duplicate after that
  conversion, so `7` and `"7"` collide.
- strips the trailing `->-> session,turn` index marker from each turn's
  `content` and drops the turn's `index` field. It keeps every other turn
  field.
- takes each question's gold from the first non-blank of `answer`,
  `ideal_answer`, `ideal_summary` or `ideal_response`, and writes it as
  `ideal_response`.
- **drops** `instruction_following` and `preference_following` questions that
  have no gold. They ship a rubric, and this harness has no rubric grader.
  An empty gold would be graded as an abstention test.
- allows an empty gold only for `abstention`. Any other category without gold
  fails with `missing factual gold`.
- keeps the evidence keys `source_chat_ids`, `conversation_references`,
  `conversation_reference` and `conversation_sessions` when present, along
  with `difficulty`.

Each output line is
`{conversation_id, title, sessions: [[turn, ...], ...], questions: [{category, question, ideal_response, difficulty, <evidence keys>}]}`.

On stderr it prints a per-ability `kept` / `dropped` table, then the count of
index markers stripped, split into canonical (`N,N`) and non-canonical, and
then each non-canonical marker body.

### Failure behaviour and exit status

The output is published atomically. The script writes a temporary file beside
the destination, `fsync`s it and `os.replace`s it into place. Any failure
removes the temporary file and leaves an existing destination unchanged.
Failures include a malformed row, a duplicate id, a NaN or infinite value
anywhere (`allow_nan=False`), a read error, or a write or fsync error.

- `0` when the conversion succeeds.
- `1` on any refusal or I/O error, raised as an uncaught `ValueError` or
  `OSError` with a traceback.
- `2` for argument errors, from `argparse`.

### Requirements

- Python 3. The code uses `Path.unlink(missing_ok=True)`, which needs 3.8 or
  newer. The repo pins no version.
- `pyarrow`, imported only when reading parquet. Under `python3 -I` the user
  site-packages directory is ignored, so a `pip install --user pyarrow` is not
  found. Install it in a virtualenv and run that interpreter, for example
  `.venv/bin/python -I scripts/convert-beam.py ...`.

`-I` (isolated mode) ignores `PYTHON*` environment variables and leaves the
script's directory and the working directory off `sys.path`. Use it whenever
the parquet file is untrusted downloaded data.

### Caveat

The mapping from BEAM's eight loaded abilities to report categories is
unverified against per-category evidence counts. See the main README's
`BeamBenchmark` row and `src/bench/datasets/beam.rs` before publishing a
per-dimension BEAM figure.

## `test_convert_beam.py`

`unittest` regressions for `convert-beam.py`. The suite checks:

- publication and normalization, including marker stripping, `index` removal
  and Unicode.
- that the destination is preserved, or left absent, on every failure path:
  reader, write, flush, fsync and replace failures, schema errors, duplicate
  ids, missing gold and non-finite numbers.
- that error messages and tracebacks contain no question or turn text.
- the rubric drop and abstention handling, gold-key precedence and evidence
  key preservation.

### Usage

```bash
python3 -I scripts/test_convert_beam.py --scratch path/to/scratch-dir -v
```

- `--scratch DIR` is required. Each test creates its temporary directory
  under it, and the script creates it if missing.
- Other arguments go to `unittest`, for example `-v`, `-k <pattern>`, or a
  test name such as `ConverterTests.test_complete_publication_and_normalization`.

It loads `convert-beam.py` from its own directory by file path, so it works
under `-I` from any working directory. Bytecode writing is disabled. It needs
only the standard library: rows are injected in place of the parquet reader,
so `pyarrow` is not required. Dict merges with `|` require Python 3.9 or
newer. Exit status is `unittest`'s: `0` when every test passes, `1`
otherwise, and `2` when `--scratch` is missing.

### In CI

The `check` job in `.github/workflows/ci.yml` runs it before the Rust build:

```yaml
- name: Test BEAM converter (stdlib)
  working-directory: brain-eval
  run: python3 -I scripts/test_convert_beam.py --scratch "$RUNNER_TEMP/beam-converter-tests" -v
```

It uses the runner image's `python3`, with no setup step and no pip install.
