#!/usr/bin/env bash
# Optional cheap check (cpu-basic, a few cents): can a job in the group reach alias "vllm"?
# Run it only while a vLLM job in the same group is up. Usage: ng_reach_check.sh [group]
set -euo pipefail
. "$(dirname "$0")/common.sh"
GROUP="${1:-sb-grpo}"
hf jobs run --detach --name sb-ng-reach --flavor cpu-basic --timeout 5m --network-group "$GROUP" \
  python:3.12 -- python -c 'import os,urllib.request as u;p=os.environ["HF_NETWORK_GROUP_PREFIX"];print(u.urlopen(f"http://{p}vllm:8000/health",timeout=10).status)'
