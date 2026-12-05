#!/usr/bin/env bash
# One-GPU benchmark on HF Jobs (no vLLM): GDN kernel check + trainer phase timings. Cost: TIMEOUT x $2.75/h (rtx-pro-6000).
# Usage: [TIMEOUT=25m] bench_job.sh
set -euo pipefail
. "$(dirname "$0")/common.sh"
T="${TIMEOUT:-25m}"; RATE=2.75
MAXCOST=$(python3 -c "print(round(${T%m}/60*$RATE,2))")
echo "MAX COST: ${T} x \$${RATE}/h = ~\$${MAXCOST} (rtx-pro-6000, bench)"
spend_guard_check "$MAXCOST"
hf jobs run --detach --name "${NAME:-sb-bench}" --flavor rtx-pro-6000 --timeout "$T" \
  --secrets HF_TOKEN -e CODE_REPO="$CODE_REPO" -e HALO_TORCH_GATED_BACKWARD=0 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$HERE:/jobs:ro" "$(flavor_image rtx-pro-6000)" -- \
  bash /jobs/job_bootstrap.sh bash /jobs/${INNER:-bench_inner.sh}
