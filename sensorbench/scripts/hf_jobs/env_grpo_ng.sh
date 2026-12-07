#!/usr/bin/env bash
# Env GRPO as an HF Jobs network group: 1 vLLM server job (alias "vllm") + 1 trainer job (alias "trainer"), default rtx-pro-6000 each; flavors are separate knobs.
# Trainer gets --rollout_server_url=http://<prefix>vllm:8000 (built inside the job) and VLLM_GROUP_HOST = its own IP for NCCL.
# Knobs: TRAINER_FLAVOR / VLLM_FLAVOR (h200, rtx-pro-6000, l40sx1 for vLLM), TRAINER_RATE / VLLM_RATE ($/h, default per flavor),
#   IMAGE (trainer), VLLM_IMAGE, ATTN (trainer attention; default sdpa on rtx-pro-6000), VLLM_UTIL (--gpu-memory-utilization),
#   MAX_STEPS (passes --max_steps, e.g. 2 for a compatibility test), STEP_S_EST (required, no default: measured seconds per RL step, sizes TRAINER_MIN), CAP_USD (required: worst-case ceiling),
#   CONFIG (config path; the first argument wins over it), VLLM_TOOL_PARSER / VLLM_REASONING_PARSER / VLLM_SERVE_EXTRA (serve flags).
# Usage: [DRY_RUN=1] env_grpo_ng.sh [config relative to repo root] [halo args...]
# Run it under systemd, so a stop or a suspend cannot orphan paid jobs: systemd-run gives TimeoutStopSec=300, which
# leaves the launcher time to send and verify both cancels after SIGTERM (a SIGKILL cannot be trapped; the in-job
# dead-man switches end the jobs then):
#   systemd-run --user --collect --property=TimeoutStopSec=300 --setenv=PATH=$PATH --unit=sb-<tag> bash -c \
#     'cd <repo> && set -a && . ./.env && set +a && TAG=<tag> <knobs> bash sensorbench/scripts/hf_jobs/env_grpo_ng.sh <config>'
# Without systemd the launcher warns at start. Timeouts: TRAINER_MIN = ceil(MAX_STEPS x STEP_S_EST / 60) + 12 min start-up
# + 10 min; VLLM_MIN = TRAINER_MIN + 5. CAP_USD and STEP_S_EST are required (no defaults). Both timeouts print when computed.
# Rule 19: the config must set use_peft true and LoRA r64 / alpha 128 on every linear module; refused before any hf call.
# SCHED_MAX_MIN (default 8): cancel both jobs if either is still SCHEDULING after that long. Launch output: LAUNCH_LOG.
# LAUNCH_ORDER (default trainer-first when flavors differ) and VLLM_FALLBACK_FLAVORS (default empty: no fallback unless set).
# Cost control: any exit before both jobs are terminal (error, signal, Ctrl-C) cancels the jobs still running.
# RUNS (default: the white/runs folder) holds jobs.json and the logs.
set -euo pipefail
. "$(dirname "$0")/common.sh"
[ -n "${INVOCATION_ID:-}" ] || echo "WARNING: not under systemd-run: if this launcher is killed or the laptop suspends, its paid jobs run to their timeout (see the header for the systemd-run line)." >&2
. "$(dirname "$0")/job_watch.sh"
CFG="${1:-${CONFIG:-examples/grpo/environmental/sensorbench/qwen35-4b-sensorbench-smoke.yaml}}"; shift || true
HALO_ARGS=("$@")   # the trainer's extra halo args (the build_train_cmd function below reads them)
CFG_PATH="$REPO_ROOT/$CFG"; [ -f "$CFG_PATH" ] || CFG_PATH="$CFG"   # repo-relative, or an absolute path
[ -f "$CFG_PATH" ] || { echo "config not found: $CFG" >&2; exit 1; }

# Rule 19 gate (LoRA r64, alpha 128, all linear modules incl. GDN; never full weights). Stdlib only: the laptop has no PyYAML,
# and the four keys are top-level scalars or one list, so anything it cannot read exactly is refused.
# Prints max_steps (empty if the config has none) on success; exits 1 with the reason otherwise.
lora_guard() {
  python3 - "$1" <<'PY'
import re, sys
path = sys.argv[1]
KEYS = {"use_peft", "lora_r", "lora_alpha", "lora_target_modules", "max_steps"}
REQUIRED = "q_proj k_proj v_proj o_proj in_proj_qkv in_proj_z in_proj_a in_proj_b out_proj gate_proj up_proj down_proj".split()

def refuse(msg):
    print(f"REFUSED: {path}: {msg}. Rule 19: use_peft true, lora_r 64, lora_alpha 128, and lora_target_modules "
          f"with every linear module (incl. the GDN in_proj_*/out_proj).", file=sys.stderr)
    sys.exit(1)

seen, modules, list_open = {}, [], False
for raw in open(path, encoding="utf-8").read().splitlines():
    line = re.sub(r"\s+#.*$", "", raw).rstrip()
    if not line.strip() or line.lstrip().startswith("#"):
        continue
    top = re.match(r"^([A-Za-z_]\w*):\s*(.*)$", line)
    if top:
        list_open = False
        key, val = top.group(1), top.group(2).strip()
        if key in KEYS:
            if key in seen:
                refuse(f"duplicate key {key}")
            seen[key] = val
            if key == "lora_target_modules":
                if val == "":
                    list_open = True
                elif val.startswith("[") and val.endswith("]"):
                    modules.extend(x.strip().strip("'\"") for x in val[1:-1].split(",") if x.strip())
                else:
                    refuse(f"lora_target_modules must be a list, got {val!r}")
        continue
    item = re.match(r"^\s*-\s+(.+?)\s*$", line)
    if item and list_open:
        modules.append(item.group(1).strip("'\""))
for key in ("use_peft", "lora_r", "lora_alpha", "lora_target_modules"):
    if key not in seen:
        refuse(f"{key} is missing")
if seen["use_peft"] not in ("true", "True"):
    refuse(f"use_peft is {seen['use_peft']!r}, must be true")
for key, want in (("lora_r", 64), ("lora_alpha", 128)):
    if not re.fullmatch(r"\d+", seen[key]) or int(seen[key]) != want:
        refuse(f"{key} is {seen[key]!r}, must be {want}")
missing = [m for m in REQUIRED if m not in modules]
if missing:
    refuse(f"lora_target_modules lacks {' '.join(missing)}")
steps = seen.get("max_steps", "")
print(steps if re.fullmatch(r"\d+", steps) else "")
PY
}
CFG_MAX_STEPS="$(lora_guard "$CFG_PATH")"
# Stability gate (stability_rules.py): a GRPO config the stability watch cannot protect is refused before any hf call.
python3 "$HERE/../stability_rules.py" config "$CFG_PATH" >&2 || { echo "REFUSED: stability_rules.py refused $CFG (reasons above). Nothing launched." >&2; exit 1; }
# The same keys on the command line would bypass the config the guard just read.
for a in "$@"; do
  case "$a" in
    --use_peft|--use_peft=*|--lora_r|--lora_r=*|--lora_alpha|--lora_alpha=*|--lora_target_modules|--lora_target_modules=*)
      echo "REFUSED: $a on the command line overrides rule 19's LoRA setting; set it in the config instead." >&2; exit 1;;
  esac
done
# The trainer reads the config under /workspace, so it must be a repo-relative path.
case "$CFG_PATH" in "$REPO_ROOT"/*) CFG="${CFG_PATH#"$REPO_ROOT"/}";; *) echo "config must live under $REPO_ROOT: $CFG_PATH" >&2; exit 1;; esac

GROUP="${GROUP:-sb-grpo-$(date -u +%m%d%H%M%S)}"   # unique per run: a stale group must not pin the location
TRAINER_MIN="${TRAINER_MIN:-}"; VLLM_MIN="${VLLM_MIN:-}"   # defaults below, once MAX_STEPS and STEP_S_EST are known
SCHED_MAX_MIN="${SCHED_MAX_MIN:-8}"   # the SCHEDULING guard in the watch loop (header line 17)
TRAINER_FLAVOR="${TRAINER_FLAVOR:-rtx-pro-6000}"; VLLM_FLAVOR="${VLLM_FLAVOR:-rtx-pro-6000}"
TRAINER_RATE="${TRAINER_RATE:-$(flavor_rate "$TRAINER_FLAVOR")}"
VLLM_RATE_SET="${VLLM_RATE:-}"; VLLM_UTIL_SET="${VLLM_UTIL:-}"
TRAINER_IMAGE="${IMAGE_OVERRIDE:-$(flavor_image "$TRAINER_FLAVOR")}"
check_image "$TRAINER_IMAGE"   # an IMAGE= override must be digest-pinned and listed in images.lock
EXTRA=(); ATTN_VAL="$(flavor_attn "$TRAINER_FLAVOR")"
[ -z "$ATTN_VAL" ] || EXTRA+=(--attn_implementation="$ATTN_VAL")
[ -z "${MAX_STEPS:-}" ] || EXTRA+=(--max_steps="$MAX_STEPS")
# Cost caps (X2): nothing defaults. Every launch needs CAP_USD (the hard ceiling on the worst case), STEP_S_EST (the measured
# seconds per RL step) and max_steps. TRAINER_MIN = ceil(max_steps x STEP_S_EST / 60) + 12 min start-up (measured ~6)
# + 10 min margin; VLLM_MIN = TRAINER_MIN + 5. The cap check after the cost estimate refuses a worst case above CAP_USD.
[ -n "${CAP_USD:-}" ] || { echo "REFUSED: CAP_USD is required for every GPU launch (the hard ceiling on the worst case). Nothing launched." >&2; exit 1; }
[ -n "${STEP_S_EST:-}" ] || { echo "REFUSED: STEP_S_EST (measured seconds per RL step) is required; it has no default. Nothing launched." >&2; exit 1; }
MAX_STEPS_EFF="${MAX_STEPS:-$CFG_MAX_STEPS}"
[ -n "$MAX_STEPS_EFF" ] || { echo "REFUSED: max_steps is required (MAX_STEPS or the config) to size the timeouts. Nothing launched." >&2; exit 1; }
if [ -z "$TRAINER_MIN" ]; then
  TRAINER_MIN=$(( (MAX_STEPS_EFF * STEP_S_EST + 59) / 60 + 12 + 10 ))
  echo "TIMEOUT: trainer ${TRAINER_MIN} min = ceil(max_steps ${MAX_STEPS_EFF} x STEP_S_EST ${STEP_S_EST}s / 60) + 12 min start-up + 10 min margin (set TRAINER_MIN to override)." >&2
fi
VLLM_MIN="${VLLM_MIN:-$(( TRAINER_MIN + 5 ))}"
echo "TIMEOUT: vLLM ${VLLM_MIN} min (trainer + 5 min)." >&2
VLLM_IMAGE_USER="${VLLM_IMAGE:-}"   # optional override; set_vllm resolves the locked image per flavor unless it is given
# Compile caches (compile_cache.sh): the key is image digest + flavor + architecture, never the weights. The architecture
# is the model family's name; a different model size needs its own MODEL_ARCH.
MODEL_ARCH="${MODEL_ARCH:-qwen3_5_4b}"
CACHE_REPO="${CACHE_REPO:-${SB_NS:-rahulsingh22}/sb-compile-cache}"
# One source for the start model: the config's model_name_or_path (vLLM serves it, the trainer loads it).
MODEL="$(grep -m1 "^model_name_or_path:" "$CFG_PATH" | sed "s/^model_name_or_path: *//; s/ *#.*//" || true)"
[ -n "$MODEL" ] || { echo "no model_name_or_path in $CFG" >&2; exit 1; }
# Serve flags: the Qwen3.5 set eval.sh uses (the config above is Qwen3.5). An empty VLLM_REASONING_PARSER or VLLM_SERVE_EXTRA turns it off.
VLLM_TOOL_PARSER="${VLLM_TOOL_PARSER:-qwen3_coder}"
REASONING=(); [ -n "${VLLM_REASONING_PARSER-qwen3}" ] && REASONING=(--reasoning-parser "${VLLM_REASONING_PARSER-qwen3}")
SERVE_EXTRA_STR=${VLLM_SERVE_EXTRA-"--language-model-only"}; SERVE_EXTRA=(); read -r -a SERVE_EXTRA <<<"$SERVE_EXTRA_STR"
WHAT_PREFIX="${WHAT_PREFIX:-G1 env-GRPO smoke}"; TASK_ID="${TASK_ID:-G1}"
RUNS="${RUNS:-$REPO_ROOT/../runs}"
TAG="${TAG:-g1_env_grpo_smoke}"
# Everything that depends on the vLLM flavor lives here, so a fallback flavor gets its own rate, util and command.
set_vllm() { # flavor
  VLLM_FLAVOR="$1"
  VLLM_RATE="${VLLM_RATE_SET:-$(flavor_rate "$VLLM_FLAVOR")}"
  VLLM_IMAGE="${VLLM_IMAGE_USER:-$(python3 "$HERE/images.py" resolve vllm "$VLLM_FLAVOR")}"
  check_image "$VLLM_IMAGE"
  case "$VLLM_FLAVOR" in l40sx1|a10g-large) _U=0.80;; *) _U=0.85;; esac   # 48/24 GB cards: leave room for NCCL weight-sync buffers
  VLLM_UTIL="${VLLM_UTIL_SET:-$_U}"
  MAXCOST=$(python3 -c "print(round($TRAINER_MIN/60*$TRAINER_RATE+$VLLM_MIN/60*$VLLM_RATE,2))")
  VLLM_CMD=(hf jobs run --detach --name "${TAG}-vllm" --flavor "$VLLM_FLAVOR" --timeout "${VLLM_MIN}m"
    --network-group "$GROUP" --network-alias vllm -e VLLM_SERVER_DEV_MODE=1 --secrets HF_TOKEN
    -e COMPILE_ROLE=vllm -e IMAGE="$VLLM_IMAGE" -e GPU_FLAVOR="$VLLM_FLAVOR" -e MODEL_ARCH="$MODEL_ARCH"
    -e CACHE_REPO="$CACHE_REPO" -e COMPILE_CACHE_BASE=/tmp/sb_cache
    -v "$HERE:/jobs:ro" "$VLLM_IMAGE" -- bash /jobs/vllm_serve_job.sh "$MODEL" --port 8000 --dtype auto
    --weight-transfer-config '{"backend":"nccl"}' --moe-backend triton --return-tokens-as-token-ids
    --logprobs-mode processed_logprobs --enable-prefix-caching
    --enable-auto-tool-choice --tool-call-parser "$VLLM_TOOL_PARSER" "${REASONING[@]}" "${SERVE_EXTRA[@]}"
    --max-model-len "${VLLM_MAX_MODEL_LEN:-32768}" --gpu-memory-utilization "$VLLM_UTIL")
}
set_vllm "$VLLM_FLAVOR"
# Launch order: the scarcer/pricier flavor first (the group is pinned to where its first job lands). Default trainer-first when
# the flavors differ, vllm-first when equal. Override with LAUNCH_ORDER=trainer-first|vllm-first.
if [ "$TRAINER_FLAVOR" != "$VLLM_FLAVOR" ]; then LAUNCH_ORDER="${LAUNCH_ORDER:-trainer-first}"; else LAUNCH_ORDER="${LAUNCH_ORDER:-vllm-first}"; fi
# No fallback unless the caller names flavors here (only tried after a group-location refusal, trainer-first).
VLLM_FALLBACK_FLAVORS="${VLLM_FALLBACK_FLAVORS:-}"
# The code the trainer will run: the snapshot now on CODE_REPO, and the /jobs files this laptop mounts. The trainer checks
# both against the preflight's pass before any GPU work (pre_gpu.sh); the gate below checks the pass against them too.
SNAP_SHA="$(current_snapshot_sha || true)"
COMMIT_SHA="$(current_snapshot_commit || true)"
JOBS_SHA="$(python3 "$HERE/snapshot_hash.py" --jobs-only "$HERE")"
build_train_cmd() { # the trainer's run command; VLLM_JOB_ID is set when the vLLM job is already up (vllm-first order)
TRAIN_CMD=(hf jobs run --detach --name "${TAG}-trainer" --flavor "$TRAINER_FLAVOR" --timeout "${TRAINER_MIN}m"
  --network-group "$GROUP" --network-alias trainer --secrets HF_TOKEN --secrets WHITECIRCLE_API_KEY
  -e CODE_REPO="$CODE_REPO" -e DATA_REPO="${DATA_REPO:-$SB_NS/sensorbench}"
  -e SERVED_MODEL="$MODEL" -e VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-32768}"
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -e HALO_TORCH_GATED_BACKWARD="${HALO_TORCH_GATED_BACKWARD:-0}" -e HALO_WEIGHT_SYNC_PARITY_PROBE="${PARITY_PROBE:-warn}"
  -e EXPECT_SNAPSHOT_SHA="$SNAP_SHA"
  -e COMPILE_ROLE=trainer -e IMAGE="$TRAINER_IMAGE" -e GPU_FLAVOR="$TRAINER_FLAVOR" -e MODEL_ARCH="$MODEL_ARCH"
  -e CACHE_REPO="$CACHE_REPO" -e COMPILE_CACHE_BASE=/workspace/cache -e VLLM_JOB_ID="${VID:-}"
  -v "$HERE:/jobs:ro" "$TRAINER_IMAGE" --
  bash /jobs/job_bootstrap.sh bash /jobs/env_grpo_ng_trainer.sh "$CFG" "${EXTRA[@]}" "${HALO_ARGS[@]}")
}
build_train_cmd

echo "MAX COST: ${TRAINER_MIN}/60 x \$${TRAINER_RATE}/h (trainer ${TRAINER_FLAVOR}) + ${VLLM_MIN}/60 x \$${VLLM_RATE}/h (vLLM ${VLLM_FLAVOR}) = ~\$${MAXCOST} (group ${GROUP}, order ${LAUNCH_ORDER}; trainer image ${TRAINER_IMAGE##*:}, attn ${ATTN_VAL:-yaml/auto}, max_steps ${MAX_STEPS:-yaml}, vllm util ${VLLM_UTIL})"
GUARD_VLLM_RATE="$VLLM_RATE"; for f in $VLLM_FALLBACK_FLAVORS; do r="${VLLM_RATE_SET:-$(flavor_rate "$f")}"; GUARD_VLLM_RATE=$(python3 -c "print(max($GUARD_VLLM_RATE,$r))"); done
GUARD_COST=$(python3 -c "print(round($TRAINER_MIN/60*$TRAINER_RATE+$VLLM_MIN/60*$GUARD_VLLM_RATE,2))")
# CAP_USD: hard ceiling on the worst case (including every vLLM fallback flavor) before anything launches.
if python3 -c "import sys; sys.exit(0 if $GUARD_COST > $CAP_USD else 1)"; then
  echo "REFUSED: worst-case \$$GUARD_COST (with fallbacks: ${VLLM_FALLBACK_FLAVORS:-none}) is above CAP_USD=$CAP_USD. Nothing launched." >&2; exit 1
fi
spend_guard_check "$GUARD_COST"
# CPU preflight gate (preflight_cpu.sh): a GPU launch needs a pass for the code snapshot now on CODE_REPO and for this config.
# SB_SKIP_PREFLIGHT=1 turns the gate off for one launch; the launch log records the override.
if [ "${SB_SKIP_PREFLIGHT:-0}" = 1 ]; then
  echo "WARNING: SB_SKIP_PREFLIGHT=1: launching without a CPU preflight pass for the current snapshot ($(date -u +%FT%TZ))." | tee -a "$RUNS/${TAG}_launch.log" >&2
else
  python3 "$HERE/preflight_gate.py" "$RUNS/preflight_pass.json" "$SNAP_SHA" "$CFG" "$JOBS_SHA" "$COMMIT_SHA" || {
    echo "REFUSED: nothing launched. Run preflight_cpu.sh for this snapshot and config first (SB_SKIP_PREFLIGHT=1 overrides, documented)." >&2; exit 1; }
fi
if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "DRY RUN, nothing launched. Commands (token passed by name only, never printed):"
  echo "# launch order: ${LAUNCH_ORDER}; vLLM fallbacks if refused (trainer-first only): ${VLLM_FALLBACK_FLAVORS:-none}"
  if [ "$LAUNCH_ORDER" = trainer-first ]; then
    echo "# 1. trainer:"; printf '%q ' "${TRAIN_CMD[@]}"; echo; echo "# 2. vLLM:"; printf '%q ' "${VLLM_CMD[@]}"; echo
  else
    echo "# 1. vLLM:"; printf '%q ' "${VLLM_CMD[@]}"; echo; echo "# 2. trainer:"; printf '%q ' "${TRAIN_CMD[@]}"; echo
  fi
  exit 0
fi

VID=""; TID=""; CANCEL_FAILED=0; CANCEL_TRIED=""
# live_stage <job id>: the job's stage, re-read when it cannot be read (a stage that stays unreadable is returned as ERR).
live_stage() {
  local s n
  for n in 1 2 3; do
    s="$(job_stage "$1")"
    [ "$s" = ERR ] || { echo "$s"; return 0; }
    sleep 5
  done
  echo ERR
}
# cancel_all: cancels only the jobs still live. A job that has ended (a COMPLETED trainer) is never cancelled, since a
# cancel would overwrite its final state. Each stage is read right before its cancel, not from the watch's last poll.
# Every cancel is verified (job_watch.sh): all cancels are sent first, then all jobs are polled together (W2a).
cancel_all() {
  local j s ids=()
  for j in "$TID" "$VID"; do
    [ -n "$j" ] || continue
    CANCEL_TRIED="$CANCEL_TRIED $j"
    s="$(live_stage "$j")"
    if job_terminal "$s"; then echo "not cancelled: $j already $s"; continue; fi
    ids+=("$j")
  done
  [ "${#ids[@]}" -eq 0 ] || cancel_jobs_verified "${ids[@]}" || CANCEL_FAILED=1
}
# EXIT trap (any exit: error, signal, interrupt before cancel_all ran): verify-cancel the jobs not yet terminal and not
# already tried by cancel_all, so a job never gets a second round of cancels.
cancel_unfinished() {
  local j s ids=()
  for j in "$TID" "$VID"; do
    [ -n "$j" ] || continue
    case " $CANCEL_TRIED " in *" $j "*) continue;; esac
    s="$(job_stage "$j")"
    job_terminal "$s" && continue
    ids+=("$j")
  done
  [ "${#ids[@]}" -eq 0 ] || cancel_jobs_verified "${ids[@]}" || { echo "UNVERIFIED CANCEL on exit; exiting 4" >&2; exit 4; }
}
trap cancel_unfinished EXIT
trap 'echo "interrupted"; exit 130' INT TERM

LAUNCH_LOG="${LAUNCH_LOG:-$RUNS/${TAG}_launch.log}"; LAUNCH_LAST="$LAUNCH_LOG.last"
# Full `hf jobs run` output goes to LAUNCH_LOG. Only an `id=<24 hex>` / `id: <24 hex>` line is accepted as a job id (never any
# other hex string in an error message); otherwise print the output and fail (caller cancels whatever already launched).
launch() { # name cmd...   (prints the job id on stdout; on failure, anything it cancelled goes to stderr)
  local name="$1" out id listed oids; shift
  out="$(HF_TIMEOUT=120 "$@" 2>&1)" || true
  printf '%s\n' "$out" > "$LAUNCH_LAST"
  { echo "=== $(date -u +%FT%TZ) launch $name"; printf '%s\n' "$out"; } >> "$LAUNCH_LOG"
  id="$(printf '%s\n' "$out" | grep -Eio '(^|[^[:alnum:]_])id[=:][[:space:]]*[0-9a-f]{24}\b' | grep -Eo '[0-9a-f]{24}' | head -1)"
  if [ -z "$id" ]; then
    # Never continue with an unknown id: the job may exist. Find it by its unique name and cancel it.
    echo "launch of $name: no job id in the output (full output in $LAUNCH_LOG). Looking for a job named ${TAG}-${name}:" >&2
    listed="$(script -qc "timeout -k 5 60 uvx --from 'huggingface_hub>=1.8.0' hf jobs ps" /dev/null 2>/dev/null | strip_ansi | tr -d '\r' | grep -F "${TAG}-${name}" || true)"
    oids="$(printf '%s\n' "$listed" | grep -Eo '[0-9a-f]{24}' | sort -u || true)"
    if [ -n "$oids" ]; then
      echo "POSSIBLE ORPHAN: cancelling $oids (named ${TAG}-${name})" >&2
      cancel_jobs_verified $oids >&2 || echo "POSSIBLE ORPHAN NOT CANCELLED: check hf jobs ps for ${TAG}-${name}" >&2
    else
      echo "no job named ${TAG}-${name} is listed; nothing to cancel" >&2
    fi
    printf '%s\n' "$out" | sed 's/^/  | /' >&2
    return 1
  fi
  echo "$id"
}

launch_vllm() { # sets VID; returns 1 on failure
  VID=$(launch vllm "${VLLM_CMD[@]}") || VID=""
  [ -n "$VID" ] || return 1
  register_job "$VID" "${WHAT_PREFIX}: vLLM rollout server (network group)" "$VLLM_FLAVOR" "$VLLM_RATE" "$VLLM_MIN" "runs/${TAG}_vllm.log"
  echo "vLLM job:    $VID (${VLLM_FLAVOR} \$${VLLM_RATE}/h)"
}
launch_trainer() {
  build_train_cmd   # VID is known now when the vLLM job went first
  TID=$(launch trainer "${TRAIN_CMD[@]}") || TID=""
  [ -n "$TID" ] || return 1
  register_job "$TID" "${WHAT_PREFIX}: trainer (network group)" "$TRAINER_FLAVOR" "$TRAINER_RATE" "$TRAINER_MIN" "runs/${TAG}_trainer.log"
  echo "trainer job: $TID (${TRAINER_FLAVOR} \$${TRAINER_RATE}/h)"
}
pinned() { grep -q "not available where network group" "$LAUNCH_LAST" 2>/dev/null; }
if [ "$LAUNCH_ORDER" = trainer-first ]; then
  launch_trainer || { echo "trainer launch failed (group ${GROUP})"; exit 1; }
  tried=""
  for f in "$VLLM_FLAVOR" $VLLM_FALLBACK_FLAVORS; do
    case " $tried " in *" $f "*) continue;; esac; tried="$tried $f"
    set_vllm "$f"
    if launch_vllm; then echo "vLLM flavor used: $VLLM_FLAVOR"; break; fi
    if ! pinned; then echo "vLLM launch failed (not a group-location refusal); cancelling trainer"; cancel_all; exit 1; fi
    echo "vLLM flavor ${f} refused: not available where group ${GROUP} runs"
  done
  [ -n "$VID" ] || { echo "no vLLM flavor fits where the trainer landed (tried:$tried); cancelling trainer"; cancel_all; exit 1; }
  echo "MAX COST (actual): ${TRAINER_MIN}/60 x \$${TRAINER_RATE}/h (${TRAINER_FLAVOR}) + ${VLLM_MIN}/60 x \$${VLLM_RATE}/h (${VLLM_FLAVOR}) = ~\$${MAXCOST}"
else
  launch_vllm || { echo "vLLM launch failed"; exit 1; }
  launch_trainer || { echo "trainer launch failed; cancelling vLLM"; cancel_all; exit 1; }
fi

# Built-in watch (rule: no hand-rolled regex watchers). Every POLL_S it reads both stages and the trainer's log. It stops, and
# cancels both jobs, only for: a failed inspect that lasts 5 min; a trainer stage ERROR/FAILED; a trainer fault line
# (trainer_fatal_line: never EnvironmentActor or sandbox output); no new PHASE line for STALL_MIN min after the first one;
# or no new log line for NOLINE_MIN min before it. Each stop prints "WATCH STOP: <reason>".
RC=0; bad=0; STOP=""
T0=$SECONDS   # start of the watch; the SCHEDULING guard measures from here
POLL_S="${POLL_S:-30}"; STALL_MIN="${STALL_MIN:-12}"; NOLINE_MIN="${NOLINE_MIN:-8}"
ERR_MAX_POLLS=$(( 300 / POLL_S ))
PHASE_MAX_POLLS=$(( STALL_MIN * 60 / POLL_S ))
NOLINE_MAX_POLLS=$(( NOLINE_MIN * 60 / POLL_S ))
LOG_FETCH="$RUNS/${TAG}_trainer.watch.log"
LAST_LINES=-1; LINE_STALE=0; LAST_PHASE=-1; PHASE_STALE=0
while :; do
  sleep "$POLL_S"
  ts=$(job_stage "$TID"); vs=$(job_stage "$VID")
  echo "$(date -u +%H:%M:%S) trainer=$ts vllm=$vs"
  if [ "$ts" = ERR ] || [ "$vs" = ERR ]; then
    bad=$((bad+1)); if [ $bad -ge $ERR_MAX_POLLS ]; then STOP="cannot inspect jobs for $((bad * POLL_S / 60)) min (trainer=$ts vllm=$vs)"; RC=2; break; fi
  else bad=0; fi
  if { [ "$ts" = SCHEDULING ] || [ "$vs" = SCHEDULING ]; } && [ $((SECONDS - T0)) -ge $((SCHED_MAX_MIN * 60)) ]; then
    echo "SCHEDULING GUARD: still waiting after ${SCHED_MAX_MIN} min (trainer=$ts vllm=$vs); cancelling both so one job is not paid for while the other waits"; RC=3; break
  fi
  if [ "$ts" = ERROR ] || [ "$ts" = FAILED ]; then STOP="trainer stage $ts"; RC=1; break; fi
  # Captured with $(...), not redirected on the hf call (see cancel_verified in job_watch.sh). A failed or timed-out fetch
  # is unknown: it neither adds to nor resets the stale counters (W3).
  FETCH_OK=0
  if [ -n "$TID" ] && logs_now="$(hf jobs logs "$TID" 2>/dev/null)"; then printf '%s\n' "$logs_now" | strip_ansi > "$LOG_FETCH"; FETCH_OK=1; fi
  if [ -f "$LOG_FETCH" ]; then
    fault="$(trainer_fatal_line "$LOG_FETCH")"
    if [ -n "$fault" ]; then STOP="trainer fault line: ${fault:0:240}"; RC=1; break; fi
    if [ "$FETCH_OK" = 1 ]; then
      nl=$(wc -l < "$LOG_FETCH"); np=$(count_phase "$LOG_FETCH")
      if [ "$nl" != "$LAST_LINES" ]; then LINE_STALE=0; LAST_LINES=$nl; else LINE_STALE=$((LINE_STALE+1)); fi
      if [ "$np" != "$LAST_PHASE" ]; then PHASE_STALE=0; LAST_PHASE=$np; else PHASE_STALE=$((PHASE_STALE+1)); fi
      if [ "$np" -gt 0 ]; then
        [ "$PHASE_STALE" -lt "$PHASE_MAX_POLLS" ] || { STOP="no new PHASE line for ${STALL_MIN} min (last PHASE count $np)"; RC=1; break; }
      else
        [ "$LINE_STALE" -lt "$NOLINE_MAX_POLLS" ] || { STOP="no new log line for ${NOLINE_MIN} min before the first PHASE"; RC=1; break; }
      fi
    fi
  fi
  # Stability watch (stability_rules.py): every 3 completed steps the last 3 are checked against the baseline. A violation
  # stops the run (RC 5) and both jobs are cancelled below; a failed check also stops it (fail closed). Reasons go to
  # runs/<TAG>.stability.json, which names the last checkpoint, so the run restarts from there.
  if [ "$FETCH_OK" = 1 ] && [ -f "$LOG_FETCH" ]; then
    stab_rc=0
    stab_out="$(python3 "$HERE/../stability_rules.py" watch --log "$LOG_FETCH" --state "$RUNS/${TAG}.stability_state.json" --out "$RUNS/${TAG}.stability.json" 2>&1)" || stab_rc=$?
    printf '%s\n' "$stab_out" | grep -v '^stability ok' || true
    if [ "$stab_rc" = 3 ]; then STOP="stability check failed at a checkpoint (STABILITY STOP above; see $RUNS/${TAG}.stability.json)"; RC=5; break; fi
    if [ "$stab_rc" != 0 ]; then STOP="stability watch failed (rc $stab_rc)"; RC=5; break; fi
  else
    # A failed log fetch is a blind check: two in a row stop the run (stability_rules.py blind, "watch blind").
    stab_rc=0
    stab_out="$(python3 "$HERE/../stability_rules.py" blind --state "$RUNS/${TAG}.stability_state.json" --out "$RUNS/${TAG}.stability.json" --why "log fetch failed" 2>&1)" || stab_rc=$?
    printf '%s\n' "$stab_out"
    if [ "$stab_rc" = 3 ]; then STOP="watch blind (STABILITY STOP above; see $RUNS/${TAG}.stability.json)"; RC=5; break; fi
    if [ "$stab_rc" != 0 ]; then STOP="stability blind check failed (rc $stab_rc)"; RC=5; break; fi
  fi
  if job_terminal "$ts"; then [ "$ts" = COMPLETED ] || { STOP="trainer ended $ts"; RC=1; }; break; fi
  if job_terminal "$vs"; then STOP="vLLM ended $vs first"; RC=1; break; fi
done
[ -z "$STOP" ] || echo "WATCH STOP: $STOP"
cancel_all
[ "$CANCEL_FAILED" = 0 ] || { echo "UNVERIFIED CANCEL: at least one job may still be running (see above); check hf jobs ps"; RC=4; }
sleep 5
final_trainer_stage="$([ -n "$TID" ] && job_stage "$TID" || echo none)"
final_vllm_stage="$([ -n "$VID" ] && job_stage "$VID" || echo none)"
echo "final stages: trainer=$final_trainer_stage vllm=$final_vllm_stage"
[ -z "$VID" ] || { final_vllm="$(hf jobs logs "$VID" 2>&1)" || true; printf '%s\n' "$final_vllm" > "$RUNS/${TAG}_vllm.log"; }
[ -z "$TID" ] || { final_trainer="$(hf jobs logs "$TID" 2>&1)" || true; printf '%s\n' "$final_trainer" > "$RUNS/${TAG}_trainer.log"; }
echo "logs: $RUNS/${TAG}_{vllm,trainer}.log  (rc=$RC). Now run: hf jobs ps (must be empty); record real cost in runs/spend.json"
exit $RC
