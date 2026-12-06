#!/usr/bin/env bash
# CPU job on the pinned image: Halo import, tests, bubblewrap probe.
set -euo pipefail
. "$(dirname "$0")/common.sh"
check_image "$IMAGE"   # IMAGE must be digest-pinned and listed in images.lock
hf jobs run --detach --name sb-cpu-check --flavor "${FLAVOR:-cpu-basic}" --timeout 20m \
  --secrets HF_TOKEN -e CODE_REPO="$CODE_REPO" \
  -v "$HERE:/jobs:ro" \
  "$IMAGE" -- bash /jobs/job_bootstrap.sh bash /jobs/cpu_check_inner.sh
