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
# HALO_OVERLAY=1: copy Halo's package from the code repo over the image's (the fla #640 torch backward lives there)
[ "${HALO_OVERLAY:-0}" = 1 ] && cp -r /workspace/sb/halo/. /workspace/halo/
# HALO_TORCH_GATED_BACKWARD=1: apply only Halo's torch gated chunk backward (commits b88c7fa6, 67a433bb) to the image's halo
[ "${HALO_TORCH_GATED_BACKWARD:-0}" = 1 ] && python /workspace/sb/sensorbench/scripts/hf_jobs/patch_torch_gated_backward.py /workspace/sb/halo /workspace/halo
# EXTRA_PIP: optional pinned leaf packages installed without deps (set by sft_job.sh callers), e.g. "tilelang==0.1.9"
[ -z "${EXTRA_PIP:-}" ] || uv pip install --system --no-deps $EXTRA_PIP
export PYTHONPATH="/workspace:${PYTHONPATH:-}"
cd /workspace
exec "$@"
