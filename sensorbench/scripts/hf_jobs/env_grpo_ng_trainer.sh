#!/usr/bin/env bash
# Runs INSIDE the trainer job (network group, 1 GPU) after job_bootstrap.sh.
# Usage: env_grpo_ng_trainer.sh <config.yaml> [halo args...]
# Order: fetch data, sci libs, config check (aborts before any GPU time is spent on a bad config), lock the data
# down, wait for vLLM, train.
set -euo pipefail
CFG="${1:?config}"; shift || true
DATA=/workspace/data/sensorbench
VLLM_HOST="${HF_NETWORK_GROUP_PREFIX:?not in a network group}vllm"
WAIT_MAX_S="${VLLM_WAIT_MAX_S:-900}"   # 15 min

mkdir -p "$DATA"
hf download "${DATA_REPO:?}" --repo-type dataset --local-dir "$DATA" >/dev/null
tar -xf "$DATA/files.tar" -C "$DATA"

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

bash /workspace/sensorbench/scripts/hf_jobs/install_sci_libs.sh "$(command -v python3)"   # sandbox libs in the trainer env
cd /workspace
# Our Halo files over the image's v1.3.0, sha-checked: aborts (nothing copied) if the image's Halo is any other version.
# Runs before the config check, so the check and the trainer both import our code.
# Manifest paths are repo-relative (halo/...): the image root is /workspace, the snapshot root is /workspace/sb.
python3 /jobs/halo_overlay.py --manifest /workspace/sb/halo_overlay.tsv --image-root /workspace --source-root /workspace/sb
# In-image guard, before any GPU work: the CPU tests of every overlaid Halo module, run on the overlaid code. Any failure
# stops the job here (set -e). The shipped tests/ tree overlays the image's, so the tests and their conftest are ours.
mkdir -p /workspace/tests && cp -r /workspace/sb/tests/. /workspace/tests/
mapfile -t GUARD_TESTS < <(grep -v '^#' /jobs/halo_guard_tests.txt | grep -v '^$')
echo "in-image guard: ${#GUARD_TESTS[@]} test files"
timeout 300 python3 -m pytest -q -p no:cacheprovider "${GUARD_TESTS[@]}"
echo "in-image guard passed"
# The same parse and refusals the trainer applies, against the live job env (set -e: a failure stops here, before vLLM wait and training).
# It re-downloads the data, so the lock-down below comes after it.
python3 /jobs/config_check.py "$CFG" --rollout_server_url="$SERVER_URL" "$@"
echo "config check passed"

# The uidjail sandbox user must not read answers or CSVs: lock the data after the check has re-fetched it.
chown -R root:root "$DATA"; chmod -R go-rwx "$DATA"

echo "waiting for http://${VLLM_HOST}:8000/health (max ${WAIT_MAX_S}s)"
start=$SECONDS
until curl -sf "http://${VLLM_HOST}:8000/health" >/dev/null; do
  if [ $((SECONDS - start)) -ge "$WAIT_MAX_S" ]; then
    echo "vLLM not healthy after ${WAIT_MAX_S}s; giving up (exit 1)"; exit 1
  fi
  sleep 5
done
echo "vLLM up after $((SECONDS - start))s"

# Collective watchdog: the rollout straggler bound (episode_timeout 420 s) must stay under 80% of it (grpo_environmental.py).
DIST_NCCL_TIMEOUT_MINUTES=60 \
  torchrun --nproc_per_node=1 sensorbench/scripts/train_env_grpo.py "$CFG" \
    --rollout_server_url="$SERVER_URL" --rollout_group_port=51216 "$@"
