#!/usr/bin/env bash
# Runs INSIDE the bench job (2nd round): the GDN kernel check, then the trainer at micro-batch 4 with checkpointing.
set -uo pipefail
cd /workspace
mkdir -p /workspace/halo/kernels && cp /workspace/sb/halo/kernels/gated_delta_backward.py /workspace/halo/kernels/ 2>/dev/null || true
echo "== GDN backward correctness (fla Triton vs torch reference)"
python sensorbench/scripts/bench/gdn_backward_check.py; echo "GDN_CHECK_RC=$?"
echo "== trainer timings"
python sensorbench/scripts/bench/trainer_bench.py --micro 4 --ckpt 1 --name D_micro4_ckpt
echo BENCH_DONE
