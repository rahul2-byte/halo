#!/usr/bin/env bash
# Post-process the selfteach2 shards: pass rates, grounded shortest-correct SFT rows (t16libs form), RL pilot set.
#   bash runs/selfteach2/collect.sh            # uses $RUNS_DIR/shard_paths.txt from fetch_results.sh
set -euo pipefail
REPO=/home/zeek/Project/slop/white/halo-private
RUNS_DIR="${RUNS_DIR:-/home/zeek/Project/slop/white/runs/selfteach2}"
cd "$REPO"
mapfile -t TRAJ < <(awk '{print $2}' "$RUNS_DIR/shard_paths.txt")
[ ${#TRAJ[@]} -gt 0 ] || { echo "no shard paths; run fetch_results.sh first" >&2; exit 1; }
exec uv run --offline --no-project --python 3.12 --with numpy --with pandas==2.3.3 \
  python -m sensorbench.scripts.selfteach_collect \
  --traj "${TRAJ[@]}" --items data/selfteach2/items.jsonl --out data/selfteach2
