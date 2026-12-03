#!/usr/bin/env bash
# Runs INSIDE the trainer job (network group, 1 GPU) after job_bootstrap.sh.
# Usage: env_grpo_ng_trainer.sh <config.yaml> [halo args...]
set -euo pipefail
CFG="${1:?config}"; shift || true
DATA=/workspace/data/sensorbench
VLLM_HOST="${HF_NETWORK_GROUP_PREFIX:?not in a network group}vllm"
WAIT_MAX_S="${VLLM_WAIT_MAX_S:-900}"   # 15 min

mkdir -p "$DATA"
hf download "${DATA_REPO:?}" --repo-type dataset --local-dir "$DATA" >/dev/null
tar -xf "$DATA/files.tar" -C "$DATA"
chown -R root:root "$DATA"; chmod -R go-rwx "$DATA"   # the uidjail user must not read answers/CSVs

echo "waiting for http://${VLLM_HOST}:8000/health (max ${WAIT_MAX_S}s)"
start=$SECONDS
until curl -sf "http://${VLLM_HOST}:8000/health" >/dev/null; do
  if [ $((SECONDS - start)) -ge "$WAIT_MAX_S" ]; then
    echo "vLLM not healthy after ${WAIT_MAX_S}s; giving up (exit 1)"; exit 1
  fi
  sleep 5
done
echo "vLLM up after $((SECONDS - start))s"

cd /workspace
DIST_NCCL_TIMEOUT_MINUTES=60 \
  torchrun --nproc_per_node=1 sensorbench/scripts/train_env_grpo.py "$CFG" \
    --vllm_server_host="$VLLM_HOST" --vllm_server_port=8000 "$@"
