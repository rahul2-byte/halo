#!/usr/bin/env bash
# Snapshot our code into a PRIVATE HF dataset repo (no GitHub token needed in jobs).
set -euo pipefail
. "$(dirname "$0")/common.sh"
cd "$REPO_ROOT"
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
for d in sensorbench examples/grpo/environmental/sensorbench examples/sft/sensorbench; do
  [ -d "$d" ] && mkdir -p "$STAGE/$d" && cp -r "$d/." "$STAGE/$d/"
done
# Halo's torch gated backward module: the only Halo file a job takes (patch_torch_gated_backward.py applies it).
mkdir -p "$STAGE/halo/kernels" && cp halo/kernels/gated_delta_backward.py "$STAGE/halo/kernels/"
# Halo's vLLM-server build files (not in the trainer image): used by vllm_env.sh to build the rollout server in-job.
mkdir -p "$STAGE/docker" && cp -r docker/vllm "$STAGE/docker/" && cp docker/engine_source_patch.py docker/nccl_pin.py "$STAGE/docker/" && cp uv.lock "$STAGE/"
find "$STAGE" \( -name __pycache__ -o -name .pytest_cache -o -name data -o -name checkpoints -o -name .git -o -name '.env*' \) -prune -exec rm -rf {} +
hf repos create "$CODE_REPO" --repo-type dataset --private --exist-ok >/dev/null
hf upload "$CODE_REPO" "$STAGE" . --repo-type dataset --delete "*" --commit-message "code snapshot $(date -u +%FT%TZ)"
echo "pushed -> $CODE_REPO"
