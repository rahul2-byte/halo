#!/usr/bin/env bash
# Runs INSIDE a job on the hopper trainer image: build Halo's patched vLLM 0.32.0 rollout server in a venv.
# The trainer image has no vLLM (ABI-incompatible stack) and an HF Job has one image, so we reproduce
# Dockerfile.vllm's steps (install, source patches, nccl pin, sitecustomize patches, identity patch) here.
set -euo pipefail
V=/workspace/vllm-venv; P=/workspace/vllm_patches
cd /workspace
uv venv "$V" --python "$(command -v python3)" >/dev/null
VPY="$V/bin/python"
uv pip install -p "$VPY" "vllm==0.32.0"
uv pip install -p "$VPY" "nvidia-nccl-cu13==$(python3 docker/nccl_pin.py uv.lock)" --no-deps
PYTHONPATH=docker "$VPY" docker/vllm/patches/patch_vllm_source.py
mkdir -p "$P" /workspace/nccl_compat/halo/weight_sync/transport
cp docker/vllm/patches/vllm_{layerwise_reload,weight_transfer_reinit,reasoning_forced_end,thinking_budget_completion,image_identity,topp_split_guard}_patch.py docker/vllm/patches/sitecustomize.py "$P/"
for d in halo halo/weight_sync halo/weight_sync/transport; do touch "/workspace/nccl_compat/$d/__init__.py"; done
echo 'from vllm.distributed.device_communicators.pynccl_wrapper import *' > /workspace/nccl_compat/halo/weight_sync/transport/nccl_library.py
echo "vllm env ready: $V"
