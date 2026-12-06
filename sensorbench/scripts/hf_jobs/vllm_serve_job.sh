#!/usr/bin/env bash
# The vLLM job's command (env_grpo_ng.sh VLLM_CMD). The image's entrypoint is `vllm serve`; this wrapper restores the
# compile caches, then execs `vllm serve` with exactly the arguments it was given. Once the server answers /health, the
# caches are saved in the background. A cache failure never stops the server (no -e here).
# Usage: vllm_serve_job.sh <model> [vllm serve flags...]
# Env (set by the launcher): IMAGE, GPU_FLAVOR, MODEL_ARCH, CACHE_REPO, COMPILE_CACHE_BASE, HF_TOKEN.
# HEALTH_CMD (default: a urllib probe of :8000/health) exists so the test can stand in for the server.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export COMPILE_ROLE=vllm
eval "$(bash "$HERE/compile_cache.sh" env)"
bash "$HERE/compile_cache.sh" restore || echo "compile cache: restore failed, cold start" >&2

HEALTH_CMD="${HEALTH_CMD:-python3 -c 'import urllib.request; urllib.request.urlopen(\"http://127.0.0.1:8000/health\", timeout=5)'}"
(
  start=$SECONDS
  until eval "$HEALTH_CMD" >/dev/null 2>&1; do
    if [ $((SECONDS - start)) -ge 1800 ]; then echo "compile cache: server not healthy after 30 min, not saved" >&2; exit 0; fi
    sleep 10
  done
  COMPILE_ROLE=vllm bash "$HERE/compile_cache.sh" save || true
) >"${COMPILE_SAVE_LOG:-/tmp/sb_cache_save.log}" 2>&1 &

# Partner watchdog (X1): ends this server only when the trainer is gone, never on a guess. It arms after a self-test:
# python3 is present, HF_NETWORK_GROUP_PREFIX is set, and this job's own alias (vllm) resolves. A failed self-test
# DISABLES it with a log line and it never kills. Once armed, the trainer alias must have resolved at least once; if it
# then stays unresolved for DEADMAN_DOWN_S (300 s), the server gets SIGTERM, then SIGKILL after 30 s. A trainer that never
# shows up is left to the job timeouts. ALIAS_CMD (a test hook) is a command that takes an alias name and exits 0 when it
# resolves; by default alias_up does a DNS lookup on the group network.
WRAPPER_PID=$$
WATCH_LOG="${DEADMAN_LOG:-/tmp/sb_deadman.log}"   # its own file: the cache save truncates its log
alias_up() { python3 -c 'import socket,sys; socket.gethostbyname(sys.argv[1])' "${HF_NETWORK_GROUP_PREFIX:-}$1"; }
(
  log() { echo "dead-man: $*" >&2; }
  if ! command -v python3 >/dev/null 2>&1 || [ -z "${HF_NETWORK_GROUP_PREFIX:-}" ] \
     || ! "${ALIAS_CMD:-alias_up}" vllm >/dev/null 2>&1; then
    log "DISABLED: the self-test failed (python3, HF_NETWORK_GROUP_PREFIX, or this job's own alias vllm). The watchdog never ends the server."
    exit 0
  fi
  seen=0; down_since=""
  while sleep "${DEADMAN_PERIOD_S:-60}"; do
    kill -0 "$WRAPPER_PID" 2>/dev/null || exit 0   # the server has exited: the watchdog ends with it
    if "${ALIAS_CMD:-alias_up}" trainer >/dev/null 2>&1; then
      seen=1; down_since=""
      continue
    fi
    [ "$seen" = 1 ] || continue
    [ -n "$down_since" ] || down_since=$SECONDS
    [ $((SECONDS - down_since)) -ge "${DEADMAN_DOWN_S:-300}" ] || continue
    log "the trainer alias was seen and has not resolved for ${DEADMAN_DOWN_S:-300} s: SIGTERM to the server"
    kill -TERM "$WRAPPER_PID" 2>/dev/null || true
    sleep 30
    log "SIGKILL to the server if it is still up"
    kill -KILL "$WRAPPER_PID" 2>/dev/null || true
    exit 0
  done
) >>"$WATCH_LOG" 2>&1 &

exec vllm serve "$@"
