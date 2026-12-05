#!/usr/bin/env bash
# (Re)build data/selfteach2/items.jsonl + the 8 shard tars (data/selfteach2/shards/shard<i>.tar). Local only.
# Extra args go to sensorbench.scripts.select_selfteach2 (e.g. --n-total 2000 --real-share 0.30 --shards 8).
set -euo pipefail
REPO=/home/zeek/Project/slop/white/halo-private
cd "$REPO"
exec uv run --offline --no-project --python 3.12 --with numpy --with pandas==2.3.3 \
  python -m sensorbench.scripts.select_selfteach2 "$@"
