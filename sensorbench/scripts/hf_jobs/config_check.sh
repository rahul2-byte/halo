#!/usr/bin/env bash
# CPU job: validate a GRPO config against Halo's env-arm arg dataclasses. Usage: config_check.sh [config]
set -euo pipefail
. "$(dirname "$0")/common.sh"
CFG="${1:-examples/grpo/environmental/sensorbench/qwen3-4b-sensorbench-smoke.yaml}"
hf jobs run --detach --name sb-config-check --flavor cpu-basic --timeout 15m \
  --secrets HF_TOKEN -e CODE_REPO="$CODE_REPO" -e DATA_REPO="${DATA_REPO:-$SB_NS/sensorbench}" -v "$HERE:/jobs:ro" "$IMAGE" -- \
  bash /jobs/job_bootstrap.sh python /jobs/config_check.py "$CFG"
