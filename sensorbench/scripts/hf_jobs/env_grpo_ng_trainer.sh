#!/usr/bin/env bash
# Runs INSIDE the trainer job (network group, 1 GPU) after job_bootstrap.sh.
# Usage: env_grpo_ng_trainer.sh <config.yaml> [halo args...]
# Order: the pre-GPU path (pre_gpu.sh, shared with the CPU preflight: data, sci libs, Halo overlay, in-image guard,
# config check, data lock-down), then wait for vLLM, then train.
set -euo pipefail
# Dead-man switch (W2c): however this job ends, a known vLLM job is cancelled, so a dead launcher cannot leave the server
# running. VLLM_JOB_ID is set by the launcher when the vLLM job went first; otherwise the vLLM job's own alias watchdog
# (vllm_serve_job.sh) ends it. `hf` is in this image (pre_gpu.sh downloads with it).
cancel_vllm_on_exit() {
  [ -n "${VLLM_JOB_ID:-}" ] || return 0
  echo "trainer exit: cancelling the vLLM job $VLLM_JOB_ID" >&2
  timeout -k 5 30 hf jobs cancel "$VLLM_JOB_ID" >/dev/null 2>&1 \
    || echo "trainer exit: cancel of $VLLM_JOB_ID failed; the vLLM job's own watchdog ends it" >&2
}
trap cancel_vllm_on_exit EXIT
CFG="${1:?config}"; shift || true
VLLM_HOST="${HF_NETWORK_GROUP_PREFIX:?not in a network group}vllm"
WAIT_MAX_S="${VLLM_WAIT_MAX_S:-900}"   # 15 min

# Environmental GRPO reads rollout_server_url (NOT the online-arm vllm_server_host/port, which it ignores).
SERVER_URL="http://${VLLM_HOST}:8000"
# Weight-transfer rendezvous: the vLLM job dials back to THIS job at group_host:group_port (rollout_group_port, 51216).
# Halo resolves a name once to IPv4 and refuses loopback, so use our own IP on the route to the vllm alias (what Halo
# would pick by default), set explicitly, logged, and failing fast if it resolves to loopback. Jobs in a group reach
# each other on any port. Override with VLLM_GROUP_HOST to force an address.
if [ -z "${VLLM_GROUP_HOST:-}" ]; then
  VLLM_GROUP_HOST="$(python3 - "$VLLM_HOST" <<'PY'
import socket, sys
ip = socket.gethostbyname(sys.argv[1])
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect((ip, 8000)); print(s.getsockname()[0])
PY
)" || VLLM_GROUP_HOST="$(hostname -i | awk '{print $1}')"
fi
case "$VLLM_GROUP_HOST" in ""|127.*|0.0.0.0) echo "bad weight-sync address '$VLLM_GROUP_HOST'"; exit 1;; esac
export VLLM_GROUP_HOST
echo "rollout_server_url=$SERVER_URL  weight-sync group_host=$VLLM_GROUP_HOST (this job; alias ${HF_NETWORK_GROUP_PREFIX}trainer) port=51216"

. /workspace/sensorbench/scripts/hf_jobs/pre_gpu.sh "$CFG" "$SERVER_URL" "$@"

echo "waiting for http://${VLLM_HOST}:8000/health (max ${WAIT_MAX_S}s)"
start=$SECONDS; beat=$SECONDS
until curl -sf "http://${VLLM_HOST}:8000/health" >/dev/null; do
  if [ $((SECONDS - start)) -ge "$WAIT_MAX_S" ]; then
    echo "vLLM not healthy after ${WAIT_MAX_S}s; giving up (exit 1)"; exit 1
  fi
  # A line every minute: the launcher's watch stops a run that prints nothing for 8 min before its first PHASE line.
  if [ $((SECONDS - beat)) -ge 60 ]; then echo "still waiting for vLLM health ($((SECONDS - start))s)"; beat=$SECONDS; fi
  sleep 5
done
echo "vLLM up after $((SECONDS - start))s"

# Compile caches (compile_cache.sh). Restore before the first compile; a miss or a failure only means a cold start.
# Triton and Inductor caches are the trainer's (no vLLM cache dirs here). The save waits until step 2 has started,
# i.e. step 1 has compiled everything, and runs in the background: it never blocks or fails the training.
COMPILE_ROLE=trainer
eval "$(bash /jobs/compile_cache.sh env)"
bash /jobs/compile_cache.sh restore || echo "compile cache: restore failed, cold start" >&2
(
  for _ in $(seq 1 540); do
    grep -q 'PHASE step=2 ' /workspace/train.log 2>/dev/null && break
    sleep 10
  done
  COMPILE_ROLE=trainer bash /jobs/compile_cache.sh save
) >/workspace/cache_save.log 2>&1 &

# Collective watchdog: the rollout straggler bound (episode_timeout 420 s) must stay under 80% of it (grpo_environmental.py).
DIST_NCCL_TIMEOUT_MINUTES=60 \
  torchrun --nproc_per_node=1 sensorbench/scripts/train_env_grpo.py "$CFG" \
    --rollout_server_url="$SERVER_URL" --rollout_group_port=51216 "$@" 2>&1 | tee /workspace/train.log
