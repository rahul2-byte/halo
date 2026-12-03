#!/usr/bin/env bash
# SFT warm start on HF Jobs: 1xh200, Halo Qwen3-4B LoRA on the teacher traces, pushed to a private Hub model.
# Usage: [DRY_RUN=1] [TIMEOUT_MIN=60] [TRACES=path] sft_job.sh [config relative to repo root] [halo args...]
# Uploads TRACES (default data/sensorbench/sft_traces.jsonl) to the private dataset repo under sft/, then launches.
# Run only after the teacher run has finished (the file is still being appended to while it runs).
set -euo pipefail
. "$(dirname "$0")/common.sh"
CFG="${1:-examples/sft/sensorbench/qwen3-4b-sensorbench-sft.yaml}"; shift || true
TIMEOUT_MIN="${TIMEOUT_MIN:-60}"; RATE="${RATE_USD_H:-5}"; FLAVOR="${FLAVOR:-h200}"
DATA_REPO="${DATA_REPO:-$SB_NS/sensorbench}"
TRACES="${TRACES:-$REPO_ROOT/data/sensorbench/sft_traces.jsonl}"
MAXCOST=$(python3 -c "print(round($TIMEOUT_MIN/60*$RATE,2))")

JOB_CMD=(hf jobs run --detach --name sb-sft --flavor "$FLAVOR" --timeout "${TIMEOUT_MIN}m"
  --secrets HF_TOKEN -e CODE_REPO="$CODE_REPO" -e DATA_REPO="$DATA_REPO" -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -v "$HERE:/jobs:ro" "$IMAGE" --
  bash /jobs/job_bootstrap.sh bash /jobs/sft_job_inner.sh "$CFG" "$@")

echo "MAX COST: ${TIMEOUT_MIN} min / 60 x \$${RATE}/h = ~\$${MAXCOST} (one ${FLAVOR}; expected run ~35 min = ~\$3)"
echo "traces: $TRACES ($(wc -l < "$TRACES") rows) -> $DATA_REPO:sft/sft_traces.jsonl (private)"
if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "DRY RUN, nothing uploaded or launched. Command (token passed by name only, never printed):"
  printf '%q ' "${JOB_CMD[@]}"; echo
  exit 0
fi
hf upload "$DATA_REPO" "$TRACES" sft/sft_traces.jsonl --repo-type dataset --commit-message "SFT teacher traces $(date -u +%FT%TZ)" >/dev/null
echo "uploaded traces"
"${JOB_CMD[@]}"
echo "launched. Log in runs/jobs.json; cancel with: hf jobs cancel <id>"
