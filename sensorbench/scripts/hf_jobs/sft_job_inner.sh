#!/usr/bin/env bash
# Runs INSIDE the SFT job after job_bootstrap.sh: fetch the teacher traces, then Halo SFT.
# Usage: sft_job_inner.sh <config.yaml> [halo args...]   (NPROC = GPUs, set by sft_job.sh; torchrun data parallel above 1)
set -euo pipefail
CFG="${1:?config}"; shift || true
DATA=/workspace/data/sensorbench_sft
mkdir -p "$DATA"
hf download "${DATA_REPO:?}" --repo-type dataset --include "sft/*" --local-dir "$DATA" >/dev/null
wc -l "$DATA/sft/sft_traces.jsonl"
python -m sensorbench.scripts.check_train_dataset "$DATA/sft/sft_traces.jsonl"  # held-out guard, before any GPU step
exec halo launch sft "$CFG" -n "${NPROC:-1}" -- "$@"
