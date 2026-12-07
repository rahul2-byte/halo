#!/usr/bin/env bash
# SFT warm start on HF Jobs: Halo LoRA on the teacher traces, pushed to a private Hub model. Data parallel over the flavor's GPUs.
# Usage: [DRY_RUN=1] [TIMEOUT_MIN=n] [TRACES=path] [FLAVOR=h200x4] sft_job.sh [config relative to repo root] [halo args...]
# Knobs: FLAVOR (default rtx-pro-6000; an x<N> suffix gives N GPUs, see common.sh flavor_gpus), RATE_USD_H (default per flavor),
#   IMAGE (default per flavor), ATTN (default per flavor), MAX_STEPS (passes --max_steps, e.g. 5 for a test),
#   EPOCHS (default 3; used only by the timeout), SEC_PER_ROW_EPOCH (default 0.214, one H200 on Qwen3-4B, measured),
#   DP_EFF (default 0.9, data-parallel efficiency, not measured yet).
# TIMEOUT_MIN unset: ceil(1.3 x (rows x EPOCHS x SEC_PER_ROW_EPOCH / (GPUs x DP_EFF) / 60 + 10)), the job's cap, not its
# expected time. Set TIMEOUT_MIN for a test.
# Uploads TRACES (default data/sensorbench/sft_traces.jsonl) to the private dataset repo under sft/, then launches.
# Run only after the teacher run has finished (the file is still being appended to while it runs).
set -euo pipefail
. "$(dirname "$0")/common.sh"
CFG="${1:-examples/sft/sensorbench/qwen3.5-4b-sensorbench-sft.yaml}"; shift || true
FLAVOR="${FLAVOR:-rtx-pro-6000}"; RATE="${RATE_USD_H:-$(flavor_rate "$FLAVOR")}"; NGPU="$(flavor_gpus "$FLAVOR")"
SFT_IMAGE="${IMAGE_OVERRIDE:-$(flavor_image "$FLAVOR")}"
check_image "$SFT_IMAGE"
EXTRA=(); ATTN_VAL="$(flavor_attn "$FLAVOR")"
[ -z "$ATTN_VAL" ] || EXTRA+=(--attn_implementation="$ATTN_VAL")
[ -z "${MAX_STEPS:-}" ] || EXTRA+=(--max_steps="$MAX_STEPS")
DATA_REPO="${DATA_REPO:-$SB_NS/sensorbench}"
TRACES="${TRACES:-$REPO_ROOT/data/sensorbench/sft_traces.jsonl}"
ROWS="$(wc -l < "$TRACES")"
# Held-out guard on the exact file that is uploaded and trained (refuses a held-out template; sensorbench/scripts/check_train_dataset.py).
PYTHONPATH="$REPO_ROOT" uv run --offline --no-project --python 3.12 --with pandas==2.3.3,numpy==2.4.6 python -m sensorbench.scripts.check_train_dataset "$TRACES"
if [ -z "${TIMEOUT_MIN:-}" ]; then
  TIMEOUT_MIN="$(python3 - "$ROWS" "${EPOCHS:-3}" "$NGPU" "${SEC_PER_ROW_EPOCH:-0.214}" "${DP_EFF:-0.9}" <<'PY'
import math, sys
rows, epochs, gpus, sec, eff = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
est = rows * epochs * sec / (gpus * eff) / 60 + 10
print(math.ceil(est * 1.3))
PY
)"
fi
MAXCOST=$(python3 -c "print(round($TIMEOUT_MIN/60*$RATE,2))")

JOB_CMD=(hf jobs run --detach --name sb-sft --flavor "$FLAVOR" --timeout "${TIMEOUT_MIN}m"
  --secrets HF_TOKEN -e CODE_REPO="$CODE_REPO" -e DATA_REPO="$DATA_REPO" -e NPROC="$NGPU" -e EXTRA_PIP="${EXTRA_PIP:-}" -e HALO_OVERLAY="${HALO_OVERLAY:-0}" -e HALO_TORCH_GATED_BACKWARD="${HALO_TORCH_GATED_BACKWARD:-0}" -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -v "$HERE:/jobs:ro" "$SFT_IMAGE" --
  bash /jobs/job_bootstrap.sh bash /jobs/sft_job_inner.sh "$CFG" "${EXTRA[@]}" "$@")

echo "MAX COST: ${TIMEOUT_MIN} min / 60 x \$${RATE}/h = ~\$${MAXCOST} (${NGPU} x ${FLAVOR}, image ${SFT_IMAGE##*:}, attn ${ATTN_VAL:-yaml/auto}, max_steps ${MAX_STEPS:-yaml})"
echo "traces: $TRACES ($ROWS rows) -> $DATA_REPO:sft/sft_traces.jsonl (private)"
spend_guard_check "$MAXCOST"
if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "DRY RUN, nothing uploaded or launched. Command (token passed by name only, never printed):"
  printf '%q ' "${JOB_CMD[@]}"; echo
  exit 0
fi
hf upload "$DATA_REPO" "$TRACES" sft/sft_traces.jsonl --repo-type dataset --commit-message "SFT teacher traces $(date -u +%FT%TZ)" >/dev/null
echo "uploaded traces"
"${JOB_CMD[@]}"
echo "launched. Log in runs/jobs.json; cancel with: hf jobs cancel <id>"
