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

exec vllm serve "$@"
