#!/usr/bin/env bash
# 1xH200 smoke: Halo's own Qwen3-4B LoRA SFT example, capped at MAX_STEPS, pushed to a private Hub model.
set -euo pipefail
. "$(dirname "$0")/common.sh"
check_image "$IMAGE"   # IMAGE must be digest-pinned and listed in images.lock
spend_guard_check "$(python3 -c "print(round(45/60*$(flavor_rate h200),2))")"
hf jobs run --detach --name sb-sft-smoke --flavor h200 --timeout 45m \
  --secrets HF_TOKEN -e CODE_REPO="$CODE_REPO" -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$HERE:/jobs:ro" "$IMAGE" -- \
  bash /jobs/job_bootstrap.sh halo launch sft examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml -- \
    --max_steps="${MAX_STEPS:-20}" --output_dir=/tmp/out --report_to=none --eval_strategy=no \
    --save_strategy=steps --save_steps="${MAX_STEPS:-20}" \
    --push_to_hub=true --hub_model_id="$SB_NS/halo-smoke-sft" --hub_private_repo=true
