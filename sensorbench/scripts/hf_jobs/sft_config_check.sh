#!/usr/bin/env bash
# CPU job (~$0.01): parse the SFT yaml through Halo's parser and template/tokenize the teacher traces.
# IMAGE=<img> runs it in another image (e.g. the blackwell one).
# Usage: [DRY_RUN=1] [TRACES_LOCAL=path] sft_config_check.sh [config] [extra halo args...]
# Uploads the traces to the private dataset repo (sft/) first so the job reads exactly what sft_job.sh will train on.
set -euo pipefail
. "$(dirname "$0")/common.sh"
check_image "$IMAGE"   # IMAGE must be digest-pinned and listed in images.lock
CFG="${1:-examples/sft/sensorbench/qwen3-4b-sensorbench-sft.yaml}"; shift || true
DATA_REPO="${DATA_REPO:-$SB_NS/sensorbench}"
TRACES_LOCAL="${TRACES_LOCAL:-$REPO_ROOT/data/sensorbench/sft_traces.jsonl}"
JOB_CMD=(hf jobs run --detach --name sb-sft-config-check --flavor cpu-basic --timeout 15m
  --secrets HF_TOKEN -e CODE_REPO="$CODE_REPO" -e DATA_REPO="$DATA_REPO" -v "$HERE:/jobs:ro" "$IMAGE" --
  bash /jobs/job_bootstrap.sh python /jobs/sft_config_check.py "$CFG" "$@")
if [ "${DRY_RUN:-0}" = 1 ]; then echo "cfg=$CFG traces=$TRACES_LOCAL ($(wc -l < "$TRACES_LOCAL") rows)"; printf '%q ' "${JOB_CMD[@]}"; echo; exit 0; fi
hf upload "$DATA_REPO" "$TRACES_LOCAL" sft/sft_traces.jsonl --repo-type dataset --commit-message "SFT traces for config check" >/dev/null
"${JOB_CMD[@]}"
