#!/usr/bin/env bash
# Runs INSIDE the CPU preflight job (cpu-basic, the trainer image, after job_bootstrap.sh). The trainer's pre-GPU path
# (pre_gpu.sh, shared with env_grpo_ng_trainer.sh), which first checks the download and the /jobs files against the
# snapshot's own hash (snapshot.sha256). The one PREFLIGHT PASS line is what preflight_cpu.sh records: it names both the
# snapshot hash and the /jobs hash, and the launcher later binds the trainer to them.
# Usage: preflight_cpu_inner.sh <config.yaml>
set -euo pipefail
CFG="${1:?config}"
export EXPECT_SNAPSHOT_SHA="$(cat /workspace/sb/snapshot.sha256)"
# No vLLM in this job: config_check parses the rollout URL and never calls it, so a placeholder host stands in.
. /jobs/pre_gpu.sh "$CFG" "http://preflight-vllm:8000"

echo "PREFLIGHT PASS snapshot_sha=$EXPECT_SNAPSHOT_SHA jobs_sha=$(python3 /jobs/snapshot_hash.py --jobs-only /jobs) config=$CFG commit=$(cat /workspace/sb/snapshot.commit)"
