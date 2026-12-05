#!/usr/bin/env bash
# Download the selfteach2 shard results from rahulsingh22/sensorbench-runs (each shard log has the
# "[upload_run] uploaded to dataset ... at train/<ts>-Qwen3-4B-Instruct-2507" line) into
# $RUNS_DIR/results/shard<i>/, and write shard_paths.txt ("<i> <local dir>") for collect.sh.
#   bash runs/selfteach2/fetch_results.sh
set -euo pipefail
REPO=/home/zeek/Project/slop/white/halo-private
RUNS_DIR="${RUNS_DIR:-/home/zeek/Project/slop/white/runs/selfteach2}"
cd "$REPO"
set -a; . ./.env; set +a
: "${HF_TOKEN:?HF_TOKEN missing in .env}"
RUNS_REPO=rahulsingh22/sensorbench-runs
OUT="$RUNS_DIR/results"
mkdir -p "$OUT"
: > "$RUNS_DIR/shard_paths.txt"
for f in "$RUNS_DIR"/shard*.log; do
  i="$(basename "$f" .log)"; i="${i#shard}"
  p="$(grep -oE 'train/[0-9]{8}T[0-9]{6}Z-Qwen3-4B-Instruct-2507' "$f" | head -1 || true)"
  [ -n "$p" ] || { echo "no upload path in $f (shard $i failed early?)" >&2; continue; }
  echo "shard $i <- $RUNS_REPO:$p"
  uvx -q --offline --from huggingface_hub==2.6.0 python - "$RUNS_REPO" "$p" "$OUT/shard$i" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, prefix, dest = sys.argv[1], sys.argv[2], sys.argv[3]
snapshot_download(repo, repo_type="dataset", allow_patterns=[prefix + "/**"], local_dir=dest)
PY
  echo "$i $OUT/shard$i/$p/final075__t16libs" >> "$RUNS_DIR/shard_paths.txt"
done
wc -l "$RUNS_DIR/shard_paths.txt"
