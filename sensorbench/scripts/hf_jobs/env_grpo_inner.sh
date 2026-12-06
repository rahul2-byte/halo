#!/usr/bin/env bash
# REFUSED. This legacy path builds vLLM and installs packages at job runtime (vllm_env.sh, install_sci_libs.sh).
# Use env_grpo_ng.sh: its jobs run the digest-pinned images in images.lock, with nothing installed at start.
echo "env_grpo_inner.sh is refused: it installs packages at job runtime. Launch with env_grpo_ng.sh instead." >&2
exit 1
# Everything below is the retired path, kept only as history until it is deleted.
# Runs INSIDE a 2-GPU job after job_bootstrap: dataset -> vLLM server on GPU 1 -> trainer on GPU 0.
# Usage: env_grpo_inner.sh <config.yaml> [halo args...]
set -euo pipefail
CFG="${1:?config}"; shift || true
DATA=/workspace/data/sensorbench; V=/workspace/vllm-venv
bash /jobs/vllm_env.sh
mkdir -p "$DATA"
hf download "${DATA_REPO:?}" --repo-type dataset --local-dir "$DATA" >/dev/null
tar -xf "$DATA/files.tar" -C "$DATA" && rm "$DATA/files.tar"
chown -R root:root "$DATA"; chmod -R go-rwx "$DATA"   # the uidjail user must not read answers/CSVs

NCCL_SO=$("$V/bin/python" -c "import nvidia.nccl,os;print(os.path.join(list(nvidia.nccl.__path__)[0],'lib/libnccl.so.2'))")
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/workspace/vllm_patches:/workspace/nccl_compat VLLM_NCCL_SO_PATH="$NCCL_SO" \
VLLM_SERVER_DEV_MODE=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
nohup "$V/bin/vllm" serve "${MODEL:-Qwen/Qwen3-4B-Instruct-2507}" --port 8000 --gpu-memory-utilization 0.85 --max-model-len "${VLLM_MAX_MODEL_LEN:-32768}" --dtype auto \
  --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids \
  --logprobs-mode processed_logprobs --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser hermes > /workspace/vllm.log 2>&1 &
VPID=$!
trap 'tail -n 40 /workspace/vllm.log | sed "s/^/[vllm] /"; kill $VPID 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
  curl -sf localhost:8000/health >/dev/null && break
  kill -0 $VPID 2>/dev/null || { echo "vLLM died"; exit 1; }
  sleep 5
done
curl -sf localhost:8000/health >/dev/null || { echo "vLLM not healthy in 10 min"; exit 1; }
echo "vLLM up"

bash /workspace/sensorbench/scripts/hf_jobs/install_sci_libs.sh "$(command -v python3)"   # sandbox libs in the trainer env
cd /workspace
CUDA_VISIBLE_DEVICES=0 DIST_NCCL_TIMEOUT_MINUTES=60 \
  torchrun --nproc_per_node=1 sensorbench/scripts/train_env_grpo.py "$CFG" "$@"
