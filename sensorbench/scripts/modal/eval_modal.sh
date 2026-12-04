#!/usr/bin/env bash
# Eval a model on Modal GPUs: GPU=L40S TIMEOUT_MIN=60 LOG=runs/x.log ./eval_modal.sh <model> [eval.sh args]
# Same env-var interface as hf_jobs/eval_job.sh (LORA_ADAPTERS, EVAL_VARIANTS, SKIP_BASE, RUN_MODELS, ITEMS_TAR, DATA_REPO, EVAL_DEADLINE_S).
# Runs with `modal run --detach`: the app keeps running if this client dies; the app id goes to $LOG.appid.
# The local client stays alive printing the log to $LOG and exits when the app finishes (RESULT_JSON is in $LOG).
# Cancel: uvx --offline --from modal==1.7.0 modal app stop <app-id>
# Rates (USD/h): L40S 1.95, A100-80GB 2.50, H100 3.95 (figures given by the user, not re-fetched from modal.com/pricing).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
set -a; . "$REPO_ROOT/.env"; set +a
[ -n "${HF_TOKEN:-}" ] && [ -n "${MODAL_TOKEN_ID:-}" ] && [ -n "${MODAL_TOKEN_SECRET:-}" ] || { echo "HF_TOKEN/MODAL_TOKEN_ID/MODAL_TOKEN_SECRET missing in .env" >&2; exit 1; }
export MODEL="${1:?model id}"; shift
export GPU="${GPU:-L40S}"; : "${TIMEOUT_MIN:?TIMEOUT_MIN required}"; export TIMEOUT_MIN
LOG="${LOG:-/tmp/sb_modal_$(date -u +%Y%m%dT%H%M%S).log}"
case "$GPU" in L40S) RATE=1.95;; A100-80GB) RATE=2.50;; H100) RATE=3.95;; *) echo "GPU must be L40S, A100-80GB or H100" >&2; exit 1;; esac
echo "MAX COST: ${TIMEOUT_MIN}m x \$${RATE}/h (${GPU}) = \$$(python3 -c "print(round($TIMEOUT_MIN/60*$RATE,2))")"
export EVAL_ARGS; EVAL_ARGS="$(printf '%q ' "$@")"
MODAL=(uvx --offline --from modal==1.7.0 modal)
"${MODAL[@]}" run --detach "$HERE/eval_app.py" >"$LOG" 2>&1 &
PID=$!
for _ in $(seq 1 90); do
  APP="$(grep -o 'ap-[A-Za-z0-9]*' "$LOG" | head -1 || true)"; [ -n "$APP" ] && break; kill -0 $PID 2>/dev/null || break; sleep 2
done
echo "${APP:-unknown}" > "$LOG.appid"
echo "app id: ${APP:-unknown}  log: $LOG  (client pid $PID)"
echo "cancel: ${MODAL[*]} app stop ${APP:-<id>}"
