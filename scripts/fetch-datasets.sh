#!/usr/bin/env bash
#
# Fetch the eval datasets into $BRAIN_EVAL_DATA_DIR, laid out exactly
# where the loaders expect them:
#
#   $DIR/locomo/locomo10.json
#   $DIR/longmemeval/longmemeval_s.json
#   $DIR/dmr/dmr.jsonl
#   $DIR/beam/beam-100K.jsonl
#
# The directory resolves the way every `brain-eval` entry point resolves it:
# $BRAIN_EVAL_DATA_DIR (the data.dir setting) when set, else
# $HOME/brain-eval-datasets. An empty value is refused, and the resolution is
# printed so it can be matched against the line a run prints.
#
# LoCoMo is fetched automatically from its raw GitHub URL. LongMemEval and DMR
# are released through gated / large hosts (HuggingFace, Google Drive), so this
# script can't always pull them non-interactively — when it can't, it prints the
# canonical source and the exact target path and moves on, rather than failing
# the whole run. Re-run any time; existing files are left alone.
#
# INTEGRITY IS NOT THIS SCRIPT'S JOB, AND IT IS NOT MISSING. No upstream
# publishes a checksum for these corpora, and the LoCoMo URL tracks `main`, so
# a re-release changes the bytes under an existing checkout. What catches that
# is the crate: every run hashes each loaded dataset file and publishes
# `meta.dataset_bundles[].{size_bytes,sha256}` in its report, and folds the same
# values into the space manifest's `CorpusFingerprint.dataset_sha256` — a
# read-only run over a corpus whose bytes changed is refused outright, and
# BRAIN_EVAL_ALLOW_UNVERIFIED_SPACES does not waive it. So this script's duty is
# only to stop being silent: it prints the byte count and SHA-256 of every file
# it keeps and every file it writes, in the same lowercase hex the report
# publishes, so an operator can see that today's run read yesterday's bytes.
#
# Usage:
#   BRAIN_EVAL_DATA_DIR=~/brain-datasets scripts/fetch-datasets.sh
set -euo pipefail

if [[ -n "${BRAIN_EVAL_DATA_DIR+set}" ]]; then
  if [[ -z "$BRAIN_EVAL_DATA_DIR" ]]; then
    # brain-eval refuses an empty data.dir too.
    echo "BRAIN_EVAL_DATA_DIR is set but empty; set it to the datasets directory or unset it." >&2
    exit 1
  fi
  DIR="$BRAIN_EVAL_DATA_DIR"
  echo "datasets dir: $DIR (from BRAIN_EVAL_DATA_DIR)"
elif [[ "${HOME:-}" == /* ]]; then
  DIR="$HOME/brain-eval-datasets"
  echo "datasets dir: $DIR (default; BRAIN_EVAL_DATA_DIR unset)"
else
  # The case brain-eval refuses too: unset variable, no absolute home to
  # default from ("data.dir is required when HOME is unavailable").
  echo "BRAIN_EVAL_DATA_DIR is not set and HOME is not an absolute path;" >&2
  echo "set BRAIN_EVAL_DATA_DIR to the directory the benchmarks will read." >&2
  exit 1
fi
mkdir -p "$DIR/locomo" "$DIR/longmemeval" "$DIR/dmr" "$DIR/beam"

missing=0

# sha256_of <file> — lowercase hex, matching the report's `sha256`.
sha256_of() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    echo "unavailable (no shasum or sha256sum on PATH)"
  fi
}

# fingerprint <file> — the two values a run publishes for this file.
fingerprint() {
  local bytes
  bytes="$(wc -c <"$1" | tr -d ' ')"
  echo "      size_bytes $bytes"
  echo "      sha256     $(sha256_of "$1")"
}

# fetch <url> <dest>  — skip if present; curl with fail-on-error + redirects.
fetch() {
  local url="$1" dest="$2"
  if [[ -s "$dest" ]]; then
    echo "  ✓ kept existing: $dest"
    fingerprint "$dest"
    return 0
  fi
  echo "  ↓ $url"
  if curl -fsSL "$url" -o "$dest.tmp"; then
    mv "$dest.tmp" "$dest"
    echo "  ✓ wrote $dest"
    fingerprint "$dest"
  else
    rm -f "$dest.tmp"
    return 1
  fi
}

# manual <name> <source> <dest> — an already-placed file is reported and
# counts as present; only a genuinely absent one asks for a download.
manual() {
  local name="$1" source="$2" dest="$3"
  if [[ -s "$dest" ]]; then
    echo "  ✓ kept existing: $dest"
    fingerprint "$dest"
    return 0
  fi
  echo "  ⚠ $name needs a manual download (gated/large host)."
  echo "      source: $source"
  echo "      save to: $dest"
  missing=1
}

echo "== LoCoMo =="
# The URL tracks `main`: upstream publishes no tag or checksum, so the fetched
# bytes are whatever `main` holds today. The fingerprint printed below is the
# record of which bytes a number was measured on.
fetch \
  "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json" \
  "$DIR/locomo/locomo10.json" \
  || manual "LoCoMo" "https://github.com/snap-research/locomo" "$DIR/locomo/locomo10.json"

echo "== LongMemEval-S =="
# Official release is the `longmemeval-cleaned` HF dataset; its
# `longmemeval_s_cleaned.json` already matches our loader's schema
# (question_id / question_type / question / answer / haystack_sessions).
# Large file (~hundreds of MB) — the download takes a moment.
fetch \
  "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json" \
  "$DIR/longmemeval/longmemeval_s.json" \
  || manual "LongMemEval-S" \
            "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned (file: longmemeval_s_cleaned.json)" \
            "$DIR/longmemeval/longmemeval_s.json"

echo "== DMR =="
# DMR is the MemGPT "augmented MSC" set (memgpt.ai / the Letta repo). It is
# NOT published in our normalized shape, so it needs a one-time conversion to
# dmr.jsonl: one JSON object per line with fields
#   {id, question, answer, conversation_id,
#    sessions:[{session_id, turns:[{role, content}]}]}
# Obtain the raw MemGPT MSC/DMR data, then map each conversation+question
# onto that shape. (LoCoMo + LongMemEval-S are the stronger benchmarks to
# start with; DMR is single-hop fact retrieval.)
manual "DMR" "https://github.com/letta-ai/letta (MemGPT MSC/DMR data) — convert to the normalized dmr.jsonl shape above" \
       "$DIR/dmr/dmr.jsonl"

echo "== BEAM-100K =="
# Download the parquet source separately, then convert it offline. The Rust
# loader intentionally reads only the committed JSONL shape.
manual "BEAM-100K" "the BEAM-100K parquet source — run scripts/convert-beam.py SOURCE.parquet $DIR/beam/beam-100K.jsonl" \
       "$DIR/beam/beam-100K.jsonl"

echo
if [[ "$missing" -eq 0 ]]; then
  echo "all datasets present under $DIR"
else
  echo "some datasets need a manual download (see ⚠ above). Set"
  echo "BRAIN_EVAL_DATA_DIR=$DIR and re-run a benchmark once they're in place."
fi
echo "compare the fingerprints above against meta.dataset_bundles in the run report."
