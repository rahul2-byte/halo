#!/usr/bin/env bash
# General-skills check v2, one model per Modal container (run once per model; same settings for both):
#   GPU=L40S TIMEOUT_MIN=25 NAME=base OUT_DIR=../runs/general_check LOG=../runs/general_check/base.log \
#     ./general_check.sh Qwen/Qwen3.5-4B
# LIMIT=10 for a smoke test. Runs in the foreground (blocks until the container returns); launch it under systemd-run.
# Full per-item outputs (with reasoning) go to OUT_REPO (default rahulsingh22/sensorbench-runs) genbench_v2/<ts>_<name>.
# Rates (USD/h): L40S 1.95, A100-80GB 2.50, H100 3.95.  Stop: uvx --offline --from modal==1.7.0 modal app stop <app-id>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
set -a; . "$REPO_ROOT/.env"; set +a
[ -n "${HF_TOKEN:-}" ] && [ -n "${MODAL_TOKEN_ID:-}" ] && [ -n "${MODAL_TOKEN_SECRET:-}" ] || { echo "HF_TOKEN/MODAL_TOKEN_ID/MODAL_TOKEN_SECRET missing in .env" >&2; exit 1; }
export MODEL="${1:?model id}"; : "${NAME:?NAME required}" "${OUT_DIR:?OUT_DIR required}" "${TIMEOUT_MIN:?TIMEOUT_MIN required}"
OUT_DIR="$(mkdir -p "$OUT_DIR" && cd "$OUT_DIR" && pwd)"
export NAME OUT_DIR TIMEOUT_MIN ONLY_JSON="${ONLY_JSON:-}" GPU="${GPU:-L40S}" OUT_REPO="${OUT_REPO:-rahulsingh22/sensorbench-runs}"
case "$GPU" in L40S) RATE=1.95;; A100-80GB) RATE=2.50;; H100) RATE=3.95;; *) echo "GPU must be L40S, A100-80GB or H100" >&2; exit 1;; esac
echo "MAX COST: ${TIMEOUT_MIN}m x \$${RATE}/h (${GPU}) = \$$(python3 -c "print(round($TIMEOUT_MIN/60*$RATE,2))")"
cd "$HERE"
exec uvx --offline --from modal==1.7.0 modal run general_check.py
