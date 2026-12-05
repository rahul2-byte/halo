#!/usr/bin/env bash
# Upload the shard tars to the private dataset repo as selfteach2/shard<i>.tar (DATA_REPO, default
# rahulsingh22/sensorbench) — this is the ITEMS_TAR each Modal shard downloads. Needs HF_TOKEN from .env.
#   bash runs/selfteach2/upload_shards.sh
set -euo pipefail
REPO=/home/zeek/Project/slop/white/halo-private
cd "$REPO"
set -a; . ./.env; set +a
: "${HF_TOKEN:?HF_TOKEN missing in .env}"
DATA_REPO="${DATA_REPO:-rahulsingh22/sensorbench}"
shopt -s nullglob
tars=(data/selfteach2/shards/shard*.tar)
[ ${#tars[@]} -gt 0 ] || { echo "no shard tars; run package_shards.sh first" >&2; exit 1; }
for tar in "${tars[@]}"; do
  name="$(basename "$tar" .tar)"
  echo "uploading $tar -> $DATA_REPO:selfteach2/$name.tar"
  uvx -q --offline --from huggingface_hub==2.6.0 hf upload "$DATA_REPO" "$tar" "selfteach2/$name.tar" --repo-type dataset
done
echo "uploaded ${#tars[@]} shard tars to $DATA_REPO (selfteach2/)"
