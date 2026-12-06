#!/usr/bin/env bash
# 2xH200 env GRPO: GPU 0 trainer, GPU 1 vLLM rollout server (built in-job by vllm_env.sh).
# Usage: env_grpo.sh [config relative to repo root] [halo args...]   (default: the G1 smoke config)
set -euo pipefail
. "$(dirname "$0")/common.sh"
check_image "$IMAGE"   # IMAGE must be digest-pinned and listed in images.lock
CFG="${1:-examples/grpo/environmental/sensorbench/qwen3-4b-sensorbench-smoke.yaml}"; shift || true
T="${TIMEOUT:-60m}"; spend_guard_check "$(python3 -c "print(round(${T%m}/60*10,2))")"  # h200x2 at \$10/h
hf jobs run --detach --name "${NAME:-sb-env-grpo}" --flavor h200x2 --timeout "${TIMEOUT:-60m}" \
  --secrets HF_TOKEN -e CODE_REPO="$CODE_REPO" -e DATA_REPO="${DATA_REPO:-$SB_NS/sensorbench}" \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$HERE:/jobs:ro" "$IMAGE" -- \
  bash /jobs/job_bootstrap.sh bash /jobs/env_grpo_inner.sh "$CFG" "$@"
