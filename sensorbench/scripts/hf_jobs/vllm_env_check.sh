#!/usr/bin/env bash
# CPU job: can the in-job vLLM server build succeed, and does Halo's verify_image.py pass? (no GPU spend)
set -euo pipefail
. "$(dirname "$0")/common.sh"
check_image "$IMAGE"   # IMAGE must be digest-pinned and listed in images.lock
hf jobs run --detach --name sb-vllm-env --flavor cpu-upgrade --timeout 30m \
  --secrets HF_TOKEN -e CODE_REPO="$CODE_REPO" -v "$HERE:/jobs:ro" "$IMAGE" -- \
  bash /jobs/job_bootstrap.sh bash -c 'bash /jobs/vllm_env.sh && cd /workspace/docker/vllm && PYTHONPATH=/workspace/vllm_patches:/workspace/nccl_compat VLLM_NCCL_SO_PATH=$(/workspace/vllm-venv/bin/python -c "import nvidia.nccl,os;print(os.path.join(list(nvidia.nccl.__path__)[0],\"lib/libnccl.so.2\"))") /workspace/vllm-venv/bin/python verify_image.py release 0.32.0'
