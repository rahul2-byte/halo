#!/usr/bin/env bash
# Runs INSIDE the CPU preflight job (cpu-basic, the trainer image, after job_bootstrap.sh). The trainer's pre-GPU path
# (pre_gpu.sh, shared with env_grpo_ng_trainer.sh), then the snapshot hash check. The one PREFLIGHT PASS line is what
# preflight_cpu.sh records. Usage: preflight_cpu_inner.sh <config.yaml>
set -euo pipefail
CFG="${1:?config}"
# No vLLM in this job: config_check parses the rollout URL and never calls it, so a placeholder host stands in.
. /jobs/pre_gpu.sh "$CFG" "http://preflight-vllm:8000"

computed="$(python3 /jobs/snapshot_hash.py /workspace/sb)"
expected="$(cat /workspace/sb/snapshot.sha256)"
if [ "$computed" != "$expected" ]; then
  echo "PREFLIGHT FAIL: the download hashes to $computed, the snapshot says $expected"; exit 1
fi
echo "PREFLIGHT PASS snapshot_sha=$computed config=$CFG"
