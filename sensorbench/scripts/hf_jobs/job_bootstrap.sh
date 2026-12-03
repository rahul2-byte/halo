#!/usr/bin/env bash
# Runs INSIDE the job (image cwd /workspace holds Halo 1.3.0). Downloads our code to /workspace/sb,
# overlays it onto /workspace (so Halo's scripts/ and our sensorbench/ share one root), then execs "$@".
set -euo pipefail
CODE_REPO="${CODE_REPO:?}"
hf download "$CODE_REPO" --repo-type dataset --local-dir /workspace/sb >/dev/null
cp -r /workspace/sb/sensorbench /workspace/
[ -d /workspace/sb/docker ] && cp -r /workspace/sb/docker /workspace/
[ -f /workspace/sb/uv.lock ] && [ ! -f /workspace/uv.lock ] && cp /workspace/sb/uv.lock /workspace/uv.lock  # vllm_env.sh fallback only
[ -d /workspace/sb/examples ] && cp -r /workspace/sb/examples/. /workspace/examples/
export PYTHONPATH="/workspace:${PYTHONPATH:-}"
cd /workspace
exec "$@"
