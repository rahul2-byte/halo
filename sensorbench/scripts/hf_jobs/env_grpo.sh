#!/usr/bin/env bash
# STUB (not run yet): 2xH200 env GRPO via our wrapper. Usage: env_grpo.sh <config.yaml> [halo args...]
set -euo pipefail
. "$(dirname "$0")/common.sh"
CFG="${1:?config path relative to repo root}"; shift || true
hf jobs run --detach --name sb-env-grpo --flavor h200x2 --timeout "${TIMEOUT:-6h}" \
  --secrets HF_TOKEN -e CODE_REPO="$CODE_REPO" -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$HERE:/jobs:ro" "$IMAGE" -- \
  bash /jobs/job_bootstrap.sh torchrun --nproc_per_node=1 sensorbench/scripts/train_env_grpo.py "$CFG" "$@"
# TODO: confirm GPU split (1 trainer + 1 vLLM) and vLLM launch against halo grpo/environmental docs.
