#!/usr/bin/env bash
# Env GRPO as an HF Jobs network group: 1 vLLM server job (alias "vllm") + 1 trainer job (alias "trainer"), default rtx-pro-6000 each; flavors are separate knobs.
# Trainer gets --rollout_server_url=http://<prefix>vllm:8000 (built inside the job) and VLLM_GROUP_HOST = its own IP for NCCL.
# Knobs: TRAINER_FLAVOR / VLLM_FLAVOR (h200, rtx-pro-6000, l40sx1 for vLLM), TRAINER_RATE / VLLM_RATE ($/h, default per flavor),
#   IMAGE (trainer), VLLM_IMAGE, ATTN (trainer attention; default sdpa on rtx-pro-6000), VLLM_UTIL (--gpu-memory-utilization),
#   MAX_STEPS (passes --max_steps, e.g. 2 for a compatibility test), CONFIG (config path; the first argument wins over it).
# Usage: [DRY_RUN=1] env_grpo_ng.sh [config relative to repo root] [halo args...]
# SCHED_MAX_MIN (default 8): cancel both jobs if either is still SCHEDULING after that long. Launch output: LAUNCH_LOG.
# Cost control: cancels the vLLM job as soon as the trainer is terminal, or on Ctrl-C/TERM, or if vLLM dies first.
set -euo pipefail
. "$(dirname "$0")/common.sh"
CFG="${1:-${CONFIG:-examples/grpo/environmental/sensorbench/qwen3-4b-sensorbench-smoke.yaml}}"; shift || true
GROUP="${GROUP:-sb-grpo}"
TRAINER_MIN="${TRAINER_MIN:-60}"; VLLM_MIN="${VLLM_MIN:-65}"
TRAINER_FLAVOR="${TRAINER_FLAVOR:-rtx-pro-6000}"; VLLM_FLAVOR="${VLLM_FLAVOR:-rtx-pro-6000}"
TRAINER_RATE="${TRAINER_RATE:-$(flavor_rate "$TRAINER_FLAVOR")}"; VLLM_RATE="${VLLM_RATE:-$(flavor_rate "$VLLM_FLAVOR")}"
TRAINER_IMAGE="${IMAGE_OVERRIDE:-$(flavor_image "$TRAINER_FLAVOR")}"
case "$VLLM_FLAVOR" in l40sx1|a10g-large) _U=0.80;; *) _U=0.85;; esac   # 48/24 GB cards: leave room for NCCL weight-sync buffers
VLLM_UTIL="${VLLM_UTIL:-$_U}"
EXTRA=(); ATTN_VAL="$(flavor_attn "$TRAINER_FLAVOR")"
[ -z "$ATTN_VAL" ] || EXTRA+=(--attn_implementation="$ATTN_VAL")
[ -z "${MAX_STEPS:-}" ] || EXTRA+=(--max_steps="$MAX_STEPS")
VLLM_IMAGE="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"
MODEL="${MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
RUNS=/home/zeek/Project/slop/white/runs
TAG="${TAG:-g1_env_grpo_smoke}"
MAXCOST=$(python3 -c "print(round($TRAINER_MIN/60*$TRAINER_RATE+$VLLM_MIN/60*$VLLM_RATE,2))")

VLLM_CMD=(hf jobs run --detach --name "${TAG}-vllm" --flavor "$VLLM_FLAVOR" --timeout "${VLLM_MIN}m"
  --network-group "$GROUP" --network-alias vllm -e VLLM_SERVER_DEV_MODE=1 --secrets HF_TOKEN
  "$VLLM_IMAGE" -- vllm serve "$MODEL" --port 8000 --dtype auto
  --weight-transfer-config '{"backend":"nccl"}' --moe-backend triton --return-tokens-as-token-ids
  --logprobs-mode processed_logprobs --enable-prefix-caching
  --enable-auto-tool-choice --tool-call-parser hermes
  --max-model-len 16384 --gpu-memory-utilization "$VLLM_UTIL")
TRAIN_CMD=(hf jobs run --detach --name "${TAG}-trainer" --flavor "$TRAINER_FLAVOR" --timeout "${TRAINER_MIN}m"
  --network-group "$GROUP" --network-alias trainer --secrets HF_TOKEN --secrets WHITECIRCLE_API_KEY
  -e CODE_REPO="$CODE_REPO" -e DATA_REPO="${DATA_REPO:-$SB_NS/sensorbench}"
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -v "$HERE:/jobs:ro" "$TRAINER_IMAGE" --
  bash /jobs/job_bootstrap.sh bash /jobs/env_grpo_ng_trainer.sh "$CFG" "${EXTRA[@]}" "$@")

echo "MAX COST: ${TRAINER_MIN}/60 x \$${TRAINER_RATE}/h (trainer ${TRAINER_FLAVOR}) + ${VLLM_MIN}/60 x \$${VLLM_RATE}/h (vLLM ${VLLM_FLAVOR}) = ~\$${MAXCOST} (group ${GROUP}; trainer image ${TRAINER_IMAGE##*:}, attn ${ATTN_VAL:-yaml/auto}, max_steps ${MAX_STEPS:-yaml}, vllm util ${VLLM_UTIL})"
if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "DRY RUN, nothing launched. Commands (token passed by name only, never printed):"
  echo "# vLLM:";    printf '%q ' "${VLLM_CMD[@]}"; echo
  echo "# trainer:"; printf '%q ' "${TRAIN_CMD[@]}"; echo
  exit 0
fi

VID=""; TID=""
stage() { # job id -> stage string, or ERR
  hf jobs inspect "$1" --json 2>/dev/null | python3 -c '
import sys,json
d=json.load(sys.stdin); d=d[0] if isinstance(d,list) else d
s=d.get("status",{}); print((s.get("stage") if isinstance(s,dict) else s) or "UNKNOWN")' 2>/dev/null || echo ERR
}
terminal() { case "$1" in COMPLETED|ERROR|CANCELED|CANCELLED|DELETED|TIMEOUT|FAILED) return 0;; *) return 1;; esac; }
cancel_all() {
  for j in "$TID" "$VID"; do
    if [ -n "$j" ]; then
      if hf jobs cancel "$j" >/dev/null 2>&1; then echo "cancel sent: $j"; else echo "cancel (already ended?): $j"; fi
    fi
  done
}
trap 'echo "interrupted"; cancel_all; exit 130' INT TERM

LAUNCH_LOG="${LAUNCH_LOG:-$RUNS/${TAG}_launch.log}"
# Full `hf jobs run` output goes to LAUNCH_LOG. Only an `id=<24 hex>` / `id: <24 hex>` line is accepted as a job id (never any
# other hex string in an error message); otherwise print the output and fail (caller cancels whatever already launched).
launch() { # name cmd...
  local name="$1" out id; shift
  out="$("$@" 2>&1)" || true
  { echo "=== $(date -u +%FT%TZ) launch $name"; printf '%s\n' "$out"; } >> "$LAUNCH_LOG"
  id="$(printf '%s\n' "$out" | grep -Eio '(^|[^[:alnum:]_])id[=:][[:space:]]*[0-9a-f]{24}\b' | grep -Eo '[0-9a-f]{24}' | head -1)"
  if [ -z "$id" ]; then echo "launch of $name failed, no id= line in output (full output in $LAUNCH_LOG):" >&2; printf '%s\n' "$out" | sed 's/^/  | /' >&2; return 1; fi
  echo "$id"
}
register() { # id what flavor rate timeout_min log
  python3 - "$RUNS/jobs.json" "$1" "$2" "$3" "$5" "$4" "$6" <<'PY'
import sys,json,datetime
p,jid,what,flv,tmo,rate,log=sys.argv[1:]
try: d=json.load(open(p))
except Exception: d=[]
d.append(dict(job_id=jid,what=what,task="G1",flavor=flv,timeout_min=int(tmo),cost_cap_usd=round(int(tmo)/60*float(rate),2),
  started_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),log=log))
json.dump(d,open(p,"w"),indent=1)
PY
}

VID=$(launch vllm "${VLLM_CMD[@]}") || true
[ -n "$VID" ] || { echo "vLLM launch failed"; exit 1; }
register "$VID" "G1 env-GRPO smoke: vLLM rollout server (network group)" "$VLLM_FLAVOR" "$VLLM_RATE" "$VLLM_MIN" "runs/${TAG}_vllm.log"
echo "vLLM job:    $VID"
TID=$(launch trainer "${TRAIN_CMD[@]}") || true
[ -n "$TID" ] || { echo "trainer launch failed; cancelling vLLM"; cancel_all; exit 1; }
register "$TID" "G1 env-GRPO smoke: trainer (network group)" "$TRAINER_FLAVOR" "$TRAINER_RATE" "$TRAINER_MIN" "runs/${TAG}_trainer.log"
echo "trainer job: $TID"

SCHED_MAX_MIN="${SCHED_MAX_MIN:-8}"; T0=$SECONDS
RC=0; bad=0
while :; do
  sleep 30
  ts=$(stage "$TID"); vs=$(stage "$VID")
  echo "$(date -u +%H:%M:%S) trainer=$ts vllm=$vs"
  if [ "$ts" = ERR ] || [ "$vs" = ERR ]; then
    bad=$((bad+1)); if [ $bad -ge 10 ]; then echo "cannot inspect jobs; cancelling"; RC=2; break; fi
  else bad=0; fi
  if { [ "$ts" = SCHEDULING ] || [ "$vs" = SCHEDULING ]; } && [ $((SECONDS - T0)) -ge $((SCHED_MAX_MIN * 60)) ]; then
    echo "SCHEDULING GUARD: still waiting after ${SCHED_MAX_MIN} min (trainer=$ts vllm=$vs); cancelling both so one job is not paid for while the other waits"; RC=3; break
  fi
  if terminal "$ts"; then [ "$ts" = COMPLETED ] || RC=1; break; fi
  if terminal "$vs"; then echo "vLLM ended first; cancelling trainer"; RC=1; break; fi
done
cancel_all
sleep 5
hf jobs logs "$VID" > "$RUNS/${TAG}_vllm.log" 2>&1 || true
hf jobs logs "$TID" > "$RUNS/${TAG}_trainer.log" 2>&1 || true
echo "logs: $RUNS/${TAG}_{vllm,trainer}.log  (rc=$RC). Now run: hf jobs ps (must be empty); record real cost in runs/spend.json"
exit $RC
