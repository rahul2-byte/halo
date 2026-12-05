#!/usr/bin/env bash
# Self-teaching round 2 (rejection sampling) — PARALLEL MODAL LAUNCHER. PREPARED, NOT LAUNCHED: the reviewer
# approves first. Run from anywhere:  bash runs/selfteach2/run_all.sh
#
# What it does: 8 Modal L40S containers at the same time, one per shard tar (uploaded as selfteach2/shard<i>.tar in
# rahulsingh22/sensorbench, see upload_shards.sh), each evaluating its 250 items x 4 samples (seeds 0,1,2,3) with the
# final075 adapter under t16libs, through sensorbench/scripts/modal/eval_modal.sh + eval_app.py + eval.sh
# (--split train --items_tar). Each shard runs ONE adapter (SKIP_BASE=1), so eval.sh gives the whole EVAL_DEADLINE_S
# to that single run. Each shard is its own systemd user unit (selfteach2-shard-<i>), started with a 60 s stagger.
#
# Sizing: 250 items x 4 seeds = 1000 episodes/shard at 0.25-0.4 episodes/s per container = 2500-4000 s (42-67 min)
# of eval + ~5 min start-up -> 47-72 min per shard. EVAL_DEADLINE_S=6600 (110 min) so no shard is cut off
# (worst case 4000 s episodes + ~600 s start-up < 6600 s); TIMEOUT_MIN=120 is the Modal hard cap.
# Wall time (8 parallel): ~50-75 min, capped at 120 min.
# Cost (L40S $1.95/h): expected 8 x ~60 min x $1.95/h ~= $15.60; worst case 8 x 120 min x $1.95/h = $31.20.
# TOTAL_CAP_USD (default 40) is checked against the Modal spend guard (80% of credit) before anything is launched.
#
# Results: each container uploads trajectories to rahulsingh22/sensorbench-runs under
# train/<ts>-Qwen3-4B-Instruct-2507/final075__t16libs/ (path printed in the shard log); fetch_results.sh downloads
# them, collect.sh runs sensorbench/scripts/selfteach_collect.py over the shards.
set -euo pipefail

REPO=/home/zeek/Project/slop/white/halo-private
RUNS_DIR="${RUNS_DIR:-/home/zeek/Project/slop/white/runs/selfteach2}"
PARALLEL=8                       # one L40S container per shard, all at the same time
STAGGER_S=60                     # start stagger between containers
GPU=L40S
RATE_USD_H=1.95
TIMEOUT_MIN=120                  # Modal hard cap (2 h): max $3.90 per container
EVAL_DEADLINE_S=6600             # per-container eval budget; one adapter per job, so one run gets it all
SEEDS=0,1,2,3
TOTAL_CAP_USD="${TOTAL_CAP_USD:-40}"   # total-cost guard: 8 x $3.90 = $31.20 max + margin
MODEL=Qwen/Qwen3-4B-Instruct-2507
ADAPTER_NAME=final075
ADAPTER_REPO=rahulsingh22/sensorbench-final-final1p-s075
DATA_REPO=rahulsingh22/sensorbench

mkdir -p "$RUNS_DIR"
LOG="$RUNS_DIR/run_all.log"; : > "$LOG"
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$LOG"; }

# ---- total-cost guard (fails closed: refuse to launch if spent + cap would pass 80% of the Modal credit)
say "cost guard: spend_guard check modal \$$TOTAL_CAP_USD"
(cd "$REPO" && PYTHONPATH="$REPO" python3 -m sensorbench.spend_guard check modal "$TOTAL_CAP_USD") >> "$LOG" 2>&1

# ---- cost estimate
read -r WALL_LO WALL_HI COST_LO COST_HI < <(python3 - "$PARALLEL" "$TIMEOUT_MIN" "$RATE_USD_H" <<'PY'
import sys
par, tmin, rate = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
lo, hi = 47, 72                      # min per shard: eval 2500 s + 5 min start-up, and eval 4000 s + 5 min
print(lo, hi, round(par * lo / 60 * rate, 2), round(par * tmin / 60 * rate, 2))
PY
)
say "plan: $PARALLEL shards x 250 items x 4 seeds = $((PARALLEL * 250 * 4)) episodes; wall ~${WALL_LO}-${WALL_HI} min (cap ${TIMEOUT_MIN} min); cost ~\$$COST_LO expected, \$$COST_HI worst case; guard \$$TOTAL_CAP_USD"

# ---- launch one shard per systemd user unit, staggered
for i in $(seq 0 $((PARALLEL - 1))); do
  say "launching shard $i (unit selfteach2-shard-$i, ITEMS_TAR=selfteach2/shard$i.tar)"
  systemd-run --user --collect --setenv=PATH=/home/zeek/.local/bin:/usr/local/bin:/usr/bin \
    --unit="selfteach2-shard-$i" bash "$REPO/runs/selfteach2/run_shard.sh" "$i" >> "$LOG" 2>&1
  [ "$i" -lt $((PARALLEL - 1)) ] && { say "stagger: sleeping ${STAGGER_S}s"; sleep "$STAGGER_S"; }
done

# ---- wait for all shard units to finish (poll the logs; each shard log ends with MODAL_RC or MODAL_FAILED)
say "waiting for the $PARALLEL shard units"
deadline=$(( $(date +%s) + (TIMEOUT_MIN + 20) * 60 ))
while :; do
  done_n=0
  for i in $(seq 0 $((PARALLEL - 1))); do
    grep -qE "MODAL_RC|MODAL_FAILED" "$RUNS_DIR/shard$i.log" 2>/dev/null && done_n=$((done_n + 1))
  done
  [ "$done_n" -eq "$PARALLEL" ] && break
  [ "$(date +%s)" -gt "$deadline" ] && { say "TIMEOUT waiting for shards ($done_n/$PARALLEL done); stopping apps"; break; }
  sleep 60
done
for i in $(seq 0 $((PARALLEL - 1))); do
  say "shard $i: $(grep -E 'MODAL_RC|MODAL_FAILED|SWEEP_RESULT_JSON|RESULT_JSON' "$RUNS_DIR/shard$i.log" 2>/dev/null | tail -2 | tr '\n' ' ' | cut -c1-400)"
done

# ---- stop any Modal app still running (eval_modal.sh runs --detach, so the app outlives its client)
for f in "$RUNS_DIR"/shard*.log.appid; do
  [ -f "$f" ] || continue
  appid="$(cat "$f")"
  case "$appid" in ""|unknown) continue;; esac
  say "modal app stop -y $appid"
  (cd "$REPO" && set -a && . ./.env && set +a && uvx --offline --from modal==1.7.0 modal app stop -y "$appid") >> "$LOG" 2>&1 || true
done
say "done. Fetch results with runs/selfteach2/fetch_results.sh, then collect with runs/selfteach2/collect.sh"
