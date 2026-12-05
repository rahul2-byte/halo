#!/usr/bin/env bash
# Runs INSIDE the bench job after job_bootstrap.sh (image cwd /workspace). Kernel check first, then trainer timings.
set -uo pipefail
cd /workspace
# The kernel check imports Halo's torch reference module, which the image does not carry: copy it in (not registered).
mkdir -p /workspace/halo/kernels && cp /workspace/sb/halo/kernels/gated_delta_backward.py /workspace/halo/kernels/ 2>/dev/null || true
echo "== GDN backward correctness (fla Triton vs torch reference)"
python sensorbench/scripts/bench/gdn_backward_check.py; echo "GDN_CHECK_RC=$?"
echo "== trainer timings"
python sensorbench/scripts/bench/trainer_bench.py --micro 1 --ckpt 1 --profile 1 --name A_micro1_ckpt
python sensorbench/scripts/bench/trainer_bench.py --micro 1 --ckpt 0 --name B_micro1_nockpt
python sensorbench/scripts/bench/trainer_bench.py --micro 4 --ckpt 0 --name C_micro4_nockpt
echo BENCH_DONE
