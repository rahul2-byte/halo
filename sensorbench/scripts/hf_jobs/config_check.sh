#!/usr/bin/env bash
# CPU job: validate a GRPO config against Halo's env-arm arg dataclasses.
# IMAGE=<img> runs it in another image (e.g. public.ecr.aws/whitecircle/halo:blackwell-1.3.0); the parse part works on cpu-basic in any of them.
# Usage: [NG=1] config_check.sh [config] [extra halo args...]   (extra args are parsed exactly as the trainer parses them)
# NG=1 simulates the network-group trainer: adds --rollout_server_url=http://ng-vllm:8000, SB_NETWORK_GROUP=1, and the vLLM
# facts (SERVED_MODEL / VLLM_MAX_MODEL_LEN, from env_grpo_ng.sh defaults) so a localhost URL or a window mismatch fails here.
set -euo pipefail
. "$(dirname "$0")/common.sh"
check_image "$IMAGE"   # IMAGE must be digest-pinned and listed in images.lock
CFG="${1:-examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-smoke.yaml}"; shift || true
MODEL="$(grep -m1 "^model_name_or_path:" "$REPO_ROOT/$CFG" | sed "s/^model_name_or_path: *//; s/ *#.*//")"  # the config is the only source
NG_ENV=(); if [ "${NG:-0}" = 1 ]; then
  NG_ENV=(-e SB_NETWORK_GROUP=1 -e SERVED_MODEL="$MODEL" -e VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-32768}")
  set -- --rollout_server_url=http://ng-vllm:8000 "$@"
fi
if [ "${DRY_RUN:-0}" = 1 ]; then echo "cfg=$CFG extra args: $* env: ${NG_ENV[*]:-}"; exit 0; fi
hf jobs run --detach --name sb-config-check --flavor cpu-basic --timeout 15m \
  --secrets HF_TOKEN -e CODE_REPO="$CODE_REPO" -e DATA_REPO="${DATA_REPO:-$SB_NS/sensorbench}" "${NG_ENV[@]}" -v "$HERE:/jobs:ro" "$IMAGE" -- \
  bash /jobs/job_bootstrap.sh python /jobs/config_check.py "$CFG" "$@"
