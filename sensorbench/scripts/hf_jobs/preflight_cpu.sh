#!/usr/bin/env bash
# CPU preflight for the GPU trainer: the trainer's pre-GPU path (pre_gpu.sh) on the trainer image, on a CPU job, before any
# GPU is booked. On a PASS it writes runs/preflight_pass.json for the snapshot it checked; env_grpo_ng.sh refuses to
# launch the GPU pair without a pass for the snapshot now on CODE_REPO and the same config.
# Usage: [DRY_RUN=1] [PREFLIGHT_MIN=30] preflight_cpu.sh [config relative to the repo root]
# Cost: cpu-basic ($0.01/h) x PREFLIGHT_MIN, capped at PREFLIGHT_CAP_USD (default 0.20) before anything launches.
set -euo pipefail
. "$(dirname "$0")/common.sh"
CFG="${1:-${CONFIG:-examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-smoke.yaml}}"
CFG_PATH="$REPO_ROOT/$CFG"; [ -f "$CFG_PATH" ] || { echo "config not found: $CFG" >&2; exit 1; }
RUNS="${RUNS:-$REPO_ROOT/../runs}"
TASK_ID="${TASK_ID:-7.3}"
FLAVOR="${PREFLIGHT_FLAVOR:-cpu-basic}"
PREFLIGHT_MIN="${PREFLIGHT_MIN:-30}"
RATE="$(flavor_rate "$FLAVOR")"
CAP_USD="${PREFLIGHT_CAP_USD:-0.20}"
# The GPU run's image (its default flavor is rtx-pro-6000), so the preflight checks the code under the image the run uses.
IMAGE_PF="${IMAGE_OVERRIDE:-$(flavor_image rtx-pro-6000)}"
check_image "$IMAGE_PF"
COST=$(python3 -c "print(round($PREFLIGHT_MIN/60*$RATE,4))")
python3 -c "import sys; sys.exit(0 if $COST <= $CAP_USD else 1)" || { echo "REFUSED: worst case \$$COST is above the preflight cap \$$CAP_USD. Nothing launched." >&2; exit 1; }
spend_guard_check "$COST"

PF_CMD=(hf jobs run --detach --name "sb-preflight-cpu" --flavor "$FLAVOR" --timeout "${PREFLIGHT_MIN}m"
  --secrets HF_TOKEN -e CODE_REPO="$CODE_REPO" -e DATA_REPO="${DATA_REPO:-$SB_NS/sensorbench}"
  -v "$HERE:/jobs:ro" "$IMAGE_PF" --
  bash /jobs/job_bootstrap.sh bash /jobs/preflight_cpu_inner.sh "$CFG")

echo "PREFLIGHT: ${FLAVOR} \$${RATE}/h x ${PREFLIGHT_MIN} min = worst case \$${COST} (cap \$${CAP_USD}); image ${IMAGE_PF##*:}; config ${CFG}"
if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "DRY RUN, nothing launched. Command (token passed by name only, never printed):"
  printf '%q ' "${PF_CMD[@]}"; echo; exit 0
fi

PASS_FILE="$RUNS/preflight_pass.json"
rm -f "$PASS_FILE"   # a failed or interrupted preflight must not leave an old pass behind
LAUNCH_LOG="$RUNS/preflight_cpu_launch.log"
out="$("${PF_CMD[@]}" 2>&1)" || true
{ echo "=== $(date -u +%FT%TZ) preflight launch"; printf '%s\n' "$out"; } >> "$LAUNCH_LOG"
JID="$(printf '%s\n' "$out" | grep -Eio '(^|[^[:alnum:]_])id[=:][[:space:]]*[0-9a-f]{24}\b' | grep -Eo '[0-9a-f]{24}' | head -1)"
if [ -z "$JID" ]; then echo "preflight launch failed, no id= line (see $LAUNCH_LOG)" >&2; exit 1; fi
echo "preflight job: $JID"
register_job "$JID" "CPU preflight: trainer pre-GPU path on the trainer image (no GPU)" "$FLAVOR" "$RATE" "$PREFLIGHT_MIN" "runs/preflight_cpu.log"

# Wait for the job to end (it is short; the cap above bounds it). Cancel it if it outlives its timeout plus a margin.
deadline=$((SECONDS + PREFLIGHT_MIN * 60 + 300))
stage=""
while :; do
  stage="$(job_stage "$JID")"
  job_terminal "$stage" && break
  if [ "$SECONDS" -ge "$deadline" ]; then echo "preflight still $stage past its deadline; cancelling $JID" >&2; hf jobs cancel "$JID" >/dev/null 2>&1 || true; break; fi
  sleep 20
done
sleep 5
hf jobs logs "$JID" > "$RUNS/preflight_cpu.log" 2>&1 || true
echo "preflight stage: $stage"

LINE="$(grep -E '^PREFLIGHT (PASS|FAIL)' "$RUNS/preflight_cpu.log" | tail -1 || true)"
case "$LINE" in
  "PREFLIGHT PASS snapshot_sha="*)
    if [ "$stage" != COMPLETED ]; then echo "PASS line but the job is $stage: not a pass" >&2; exit 1; fi
    SHA="$(printf '%s\n' "$LINE" | sed -n 's/.*snapshot_sha=\([0-9a-f]\{64\}\).*/\1/p')"
    JSHA="$(printf '%s\n' "$LINE" | sed -n 's/.* jobs_sha=\([0-9a-f]\{64\}\).*/\1/p')"
    [ -n "$JSHA" ] || { echo "PREFLIGHT PASS line has no jobs_sha: refusing to write a pass" >&2; exit 1; }
    CSHA="$(printf '%s\n' "$LINE" | sed -n 's/.* commit=\([0-9a-f]\{40\}\).*/\1/p')"
    [ -n "$CSHA" ] || { echo "PREFLIGHT PASS line has no commit: refusing to write a pass" >&2; exit 1; }
    python3 - "$PASS_FILE" "$SHA" "$JSHA" "$CFG" "$JID" "$IMAGE_PF" "$CSHA" <<'PYEOF'
import datetime, json, sys
path, sha, jsha, cfg, jid, image, csha = sys.argv[1:]
record = {"passed": True, "snapshot_sha": sha, "commit": csha, "jobs_sha": jsha, "config": cfg, "job_id": jid, "image": image,
          "finished_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
json.dump(record, open(path, "w"), indent=1)
PYEOF
    echo "PREFLIGHT PASS for snapshot ${SHA:0:12} (jobs ${JSHA:0:12}): wrote $PASS_FILE"
    ;;
  *)
    echo "PREFLIGHT did not pass (last line: ${LINE:-none}). See $RUNS/preflight_cpu.log" >&2
    exit 1
    ;;
esac
