#!/usr/bin/env bash
# One selfteach2 shard on Modal: GPU=L40S, one container, ITEMS_TAR=selfteach2/shard<i>.tar (uploaded by
# upload_shards.sh), 250 items x 4 seeds (0,1,2,3), adapter final075 only (SKIP_BASE=1 -> one run, so eval.sh gives
# the whole EVAL_DEADLINE_S to it), t16libs settings. Launched by run_all.sh via systemd-run; can also be run alone:
#   bash runs/selfteach2/run_shard.sh 3
set -euo pipefail
i="${1:?usage: run_shard.sh <shard index 0-7>}"
REPO=/home/zeek/Project/slop/white/halo-private
RUNS_DIR="${RUNS_DIR:-/home/zeek/Project/slop/white/runs/selfteach2}"
cd "$REPO"
export PATH=/home/zeek/.local/bin:/usr/local/bin:/usr/bin

export GPU="${GPU:-L40S}"
export TIMEOUT_MIN="${TIMEOUT_MIN:-120}"          # Modal hard cap 2 h -> max $3.90 at $1.95/h
export EVAL_DEADLINE_S="${EVAL_DEADLINE_S:-6600}" # 1000 episodes at 0.25-0.4 eps/s = 2500-4000 s + start-up
export SKIP_BASE=1                                # base + adapter would split the deadline; one adapter per job
export LORA_ADAPTERS="final075=rahulsingh22/sensorbench-final-final1p-s075"
export EVAL_VARIANTS="t16libs=--max_turns 16 --stateful_sandbox --sci_libs --prompt_variant efficient_libs --turn_reminder --final_answer_on_limit"
export ITEMS_TAR="selfteach2/shard$i.tar"
export DATA_REPO="${DATA_REPO:-rahulsingh22/sensorbench}"
export LOG="$RUNS_DIR/shard$i.log"
mkdir -p "$RUNS_DIR"

echo "[shard $i] ITEMS_TAR=$ITEMS_TAR seeds=0,1,2,3 adapter=final075 GPU=$GPU TIMEOUT_MIN=$TIMEOUT_MIN EVAL_DEADLINE_S=$EVAL_DEADLINE_S log=$LOG"
bash sensorbench/scripts/modal/eval_modal.sh Qwen/Qwen3-4B-Instruct-2507 --split train --seeds 0,1,2,3

# the app was started with --detach; make sure it is gone when this shard's client is done
appid="$(cat "$LOG.appid" 2>/dev/null || true)"
if [ -n "$appid" ] && [ "$appid" != unknown ]; then
  set -a; . ./.env; set +a
  uvx --offline --from modal==1.7.0 modal app stop -y "$appid" 2>&1 | tail -1 || true
fi
echo "[shard $i] done"
